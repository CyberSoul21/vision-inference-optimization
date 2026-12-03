"""P4: profiling CPU/CUDA por etapas y operadores de SAM 3.

Reutiliza sam3_pipeline.py, que debe estar en esta misma carpeta.
Ejecutar directamente con Python, SIN nsys/ncu alrededor.
Los tiempos bajo profiler son diagnosticos, no resultados del benchmark P5.
"""
import argparse
import os
import platform
from pathlib import Path

import torch
from torch.profiler import profile, ProfilerActivity, record_function

# Comparte la ejecucion completa con el benchmark, sin importar su CLI.
import sam3_pipeline as pipeline


STAGES = (
    "01_read_decode", "02_preprocess", "03_collate", "04_host_to_device",
    "05_model_inference", "06_postprocessing", "07_device_to_host",
)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, choices=pipeline.BATCH_SIZES, required=True)
    p.add_argument("--prompt", default="fish")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--warmup", type=int, default=2,
                   help="Batches iniciales fuera del profiler; no pasadas completas")
    p.add_argument("--batches", type=int, default=2,
                   help="Batches activos que se capturaran, ademas de uno de calentamiento del profiler")
    p.add_argument("--record-shapes", action="store_true",
                   help="Registrar dimensiones; aumenta el sobrecoste y puede retener tensores")
    a = p.parse_args()
    if a.warmup < 1 or a.batches < 1:
        p.error("warmup y batches deben ser >= 1")
    return a


def main():
    a = arguments()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Selecciona una sola GPU mediante CUDA_VISIBLE_DEVICES")
    if ProfilerActivity.CUDA not in torch.profiler.supported_activities():
        raise RuntimeError("Este entorno no anuncia profiling CUDA; revisa soporte CUPTI")
    manifest_path, manifest = pipeline.load_manifest(a.manifest, a.batch_size)
    samples = manifest["samples"]
    # El calentamiento reutiliza el primer batch; no necesita imagenes extra.
    needed = a.batches * a.batch_size
    if needed > len(samples):
        raise ValueError(f"Se necesitan {needed} imagenes; el manifest contiene {len(samples)}")
    if a.checkpoint and not a.checkpoint.is_file():
        raise FileNotFoundError(a.checkpoint)
    a.output.mkdir(parents=True, exist_ok=False)
    pipeline.save_json(a.output / "manifest.json", manifest)

    props = torch.cuda.get_device_properties(0)
    uuid = str(props.uuid)
    if not uuid.startswith("GPU-"):
        uuid = "GPU-" + uuid
    pipeline.nvml.nvmlInit()
    try:
        try:
            handle = pipeline.nvml.nvmlDeviceGetHandleByUUID(uuid)
        except TypeError:
            handle = pipeline.nvml.nvmlDeviceGetHandleByUUID(uuid.encode())
        pipeline.check_exclusive(handle)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.manual_seed(42)
        config = {
            "purpose": "P4_diagnostic_not_P5_benchmark", "gpu": props.name,
            "gpu_uuid": uuid, "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
            "python": platform.python_version(), "torch": str(torch.__version__),
            "cuda_runtime": torch.version.cuda, "batch_size": a.batch_size,
            "warmup_batches_outside_profiler": a.warmup,
            "profiler_warmup_batches": 1, "active_batches": a.batches,
            "active_sample_ids": [s["sample_id"] for s in samples[:needed]],
            "prompt": a.prompt, "record_shapes": a.record_shapes,
            "profile_memory": False, "with_stack": False,
            "autocast": "bfloat16", "tf32_allowed": True, "mlp": "original_unmodified",
            "resolution": pipeline.RESOLUTION, "threshold": pipeline.THRESHOLD,
            "sam3_git": pipeline.git_state(Path(pipeline.sam3.__file__).parent),
            "pipeline_script_sha256": pipeline.sha256_file(pipeline.__file__),
            "profiler_script_sha256": pipeline.sha256_file(__file__),
            "checkpoint": str(a.checkpoint) if a.checkpoint else "builder_default_unresolved",
            "checkpoint_sha256": pipeline.sha256_file(a.checkpoint) if a.checkpoint else None,
            "note": "Region CPU duration is not GPU completion latency; nested totals must not be summed",
        }
        pipeline.save_json(a.output / "configuration.json", config)
        print(f"GPU: {props.name}; cargando modelo original...", flush=True)
        model, _ = pipeline.load_model(a.checkpoint)
        transform, postprocessor = pipeline.build_pipeline()

        def one_batch(start):
            # record_function solo anade etiquetas; no cambia el pipeline
            # ni introduce sincronizaciones entre sus etapas.
            return pipeline.process_batch(
                samples, start, a.batch_size, manifest_path.parent,
                a.prompt, model, transform, postprocessor,
                stage_context=record_function,
            )

        captured_counts = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            # Inicializacion del modelo fuera de la captura.
            for i in range(a.warmup):
                one_batch(0)
                torch.cuda.synchronize()
                print(f"Warmup fuera del profiler: {i + 1}/{a.warmup}", flush=True)
            pipeline.check_exclusive(handle)

            def export_trace(prof):
                prof.export_chrome_trace(str(a.output / "trace.json"))

            # El primer batch inicializa el profiler; solo los siguientes
            # a.batches se exportan como actividad registrada.
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                schedule=torch.profiler.schedule(wait=0, warmup=1, active=a.batches, repeat=1),
                on_trace_ready=export_trace,
                record_shapes=a.record_shapes,
                profile_memory=False,
                with_stack=False,
            ) as prof:
                for step in range(a.batches + 1):
                    with record_function("batch_pipeline"):
                        # step 0: warmup; pasos 1..N: recorrer todas las imagenes desde cero.
                        counts = one_batch(max(0, step - 1) * a.batch_size)
                        # Igual que el benchmark: finalizar cada batch antes
                        # del siguiente. La espera queda etiquetada aparte.
                        with record_function("08_batch_completion_wait"):
                            torch.cuda.synchronize()
                    if step > 0:
                        captured_counts.append(counts)
                    prof.step()
            pipeline.check_exclusive(handle)

        # Tablas sin agrupar por formas: permite ver los bloques y operadores.
        averages = prof.key_averages()
        for name, sort in [("operators_gpu.txt", "self_cuda_time_total"),
                           ("operators_cpu.txt", "self_cpu_time_total")]:
            (a.output / name).write_text(averages.table(sort_by=sort, row_limit=40), encoding="utf-8")
        if a.record_shapes:
            (a.output / "operators_by_shape.txt").write_text(
                prof.key_averages(group_by_input_shape=True).table(
                    sort_by="self_cuda_time_total", row_limit=40), encoding="utf-8")
        # CSV de todos los operadores, no solo el top 40.
        records = []
        for event in averages:
            records.append({
                "name": event.key, "calls": event.count,
                "self_cpu_us": event.self_cpu_time_total, "total_cpu_us": event.cpu_time_total,
                "self_device_us": getattr(event, "self_device_time_total", 0),
                "total_device_us": getattr(event, "device_time_total", 0),
            })
        pipeline.write_csv(a.output / "operators.csv", records)
        pipeline.write_csv(a.output / "stages.csv", [r for r in records
                       if r["name"] in (*STAGES, "batch_pipeline", "08_batch_completion_wait")])
        pipeline.save_json(a.output / "detections.json", {"active_batches": captured_counts})
        print(f"\nPerfil guardado: {a.output.resolve()}", flush=True)
        print(averages.table(sort_by="self_cuda_time_total", row_limit=15))
    except Exception as exc:
        pipeline.save_json(a.output / "status.json", {"status": "error", "error": repr(exc)})
        raise
    finally:
        pipeline.nvml.nvmlShutdown()


if __name__ == "__main__":
    main()
