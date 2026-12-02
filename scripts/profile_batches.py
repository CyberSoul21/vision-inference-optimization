"""P4: captura Nsight del benchmark de batching oficial de SAM 3.

Ejecutar cada batch size en un proceso separado. Requiere una GPU exclusiva.
No modifica SAM 3 ni reemplaza su MLP. Sigue el notebook oficial con autocast BF16.
"""
import argparse
import json
import os
import platform
import socket
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pynvml as nvml
import torch
import sam3

import sam3_pipeline as pipeline
from sam3_pipeline import (
    BATCH_SIZES, RESOLUTION, THRESHOLD, save_json, write_csv, sha256_file,
    git_state, check_exclusive, load_manifest, load_model, build_pipeline,
)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, choices=BATCH_SIZES, required=True)
    p.add_argument("--prompt", default="fish")
    p.add_argument("--warmup", type=int, default=5, help="Pasadas completas no medidas")
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--checkpoint", type=Path, help="Checkpoint explicito, si se dispone de el")
    p.add_argument("--save-predictions", action="store_true",
                   help="Una pasada EXTRA sin cronometrar para inspeccionar predicciones")
    a = p.parse_args()
    if a.warmup < 0 or a.repeats < 1:
        p.error("Se requiere warmup >= 0 y repeats >= 1")
    return a


def build_configuration(args, samples, gpu_uuid):
    """Todo lo necesario para saber, a posteriori, con que se obtuvo cada resultado."""
    return {
        # Entorno
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(), "python": platform.python_version(),
        "torch": str(torch.__version__), "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0), "gpu_uuid": gpu_uuid,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "driver": str(nvml.nvmlSystemGetDriverVersion()),
        "torch_cpu_threads": torch.get_num_threads(),
        # Parametros del experimento
        "batch_size": args.batch_size, "num_images": len(samples),
        "warmup_passes": args.warmup, "measured_passes": args.repeats,
        "prompt": args.prompt, "resolution": [RESOLUTION, RESOLUTION], "threshold": THRESHOLD,
        "autocast_dtype": "bfloat16", "tf32_allowed": True, "mlp": "original_unmodified",
        # Version exacta del codigo y del modelo
        "sam3_git": git_state(Path(sam3.__file__).parent),
        "benchmark_git": git_state(Path(__file__).parent),
        "script_sha256": sha256_file(__file__),
        "pipeline_script_sha256": sha256_file(pipeline.__file__),
        "checkpoint": str(args.checkpoint.resolve()) if args.checkpoint else "builder_default_unresolved",
        "checkpoint_sha256": sha256_file(args.checkpoint) if args.checkpoint else None,
        # Que se mide exactamente (para interpretar los numeros)
        "measurement": "local_file_read_to_cpu_predictions",
        "profiling": True,
        "capture_scope": "measured_passes_only; excludes_setup_warmup_predictions",
        "performance_note": "Diagnostic run; profiler overhead affects time and energy",
        "execution": "serial_batches_no_explicit_prefetch_or_overlap",
        "energy_scope": "whole_GPU_gross_energy_including_idle_during_CPU_work",
        "disk_cache": "not_flushed; warmup_reads_same_files",
    }


def main():
    # Marcas usadas en los comentarios para localizar las mediciones:
    #   [MEDICION TIEMPO]   cronometro (time.perf_counter)
    #   [MEDICION ENERGIA]  contador de energia acumulada de la GPU (NVML, en mJ)
    #   [MEDICION VRAM]     pico de memoria GPU reservada/asignada por PyTorch
    #   >>> / <<<           inicio / fin de una ventana de medicion
    args = arguments()

    # ======================================================================
    # ETAPA 1. Validar entradas y preparar la carpeta de salida
    # Todo lo que pueda fallar se comprueba ANTES de cargar el modelo (~35 s).
    # ======================================================================
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Se requiere exactamente una GPU CUDA visible")
    manifest_path, manifest = load_manifest(args.manifest, args.batch_size)
    samples = manifest["samples"]
    if args.checkpoint and not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    # exist_ok=False: nunca se sobrescriben resultados de una ejecucion anterior.
    args.output.mkdir(parents=True, exist_ok=False)
    save_json(args.output / "manifest.json", manifest)

    # ======================================================================
    # ETAPA 2. Identificar la GPU y abrir NVML (la libreria que lee energia)
    # ======================================================================
    # CUDA renumera la GPU seleccionada como cuda:0. Su UUID real permite
    # encontrar el dispositivo NVML correcto sin interpretar indices fisicos.
    gpu_uuid = str(torch.cuda.get_device_properties(0).uuid)
    if not gpu_uuid.startswith("GPU-"):
        gpu_uuid = "GPU-" + gpu_uuid
    print(f"GPU seleccionada: {torch.cuda.get_device_name(0)} | {gpu_uuid}", flush=True)
    nvml.nvmlInit()
    try:
        try:
            handle = nvml.nvmlDeviceGetHandleByUUID(gpu_uuid)
        except TypeError:
            # Algunas versiones de pynvml exigen el UUID en bytes.
            handle = nvml.nvmlDeviceGetHandleByUUID(gpu_uuid.encode())
        check_exclusive(handle)
        nvml.nvmlDeviceGetTotalEnergyConsumption(handle)  # Fallar si no esta soportado.

        # ==================================================================
        # ETAPA 3. Fijar opciones numericas y guardar la configuracion
        # ==================================================================
        # TF32: las multiplicaciones FP32 que queden fuera de autocast usan
        # los Tensor Cores con precision reducida (mas rapido).
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.manual_seed(42)
        config = build_configuration(args, samples, gpu_uuid)
        save_json(args.output / "configuration.json", config)

        # ==================================================================
        # ETAPA 4. Cargar el modelo y el pre/postprocesado
        # [MEDICION TIEMPO] de la carga (setup_seconds). NO forma parte de las
        # metricas de inferencia: se paga una sola vez por proceso.
        # ==================================================================
        print("Cargando modelo original...", flush=True)
        model, config["setup_seconds"] = load_model(args.checkpoint)
        config["parameter_dtype"] = str(next(model.parameters()).dtype)
        save_json(args.output / "configuration.json", config)

        transform, postprocessor = build_pipeline()

        # ==================================================================
        # ETAPA 5. Definir como se procesa un batch y una pasada completa
        # (aqui solo se definen las funciones; se ejecutan en las etapas 6 y 7)
        # ==================================================================
        def one_batch(start, save=False):
            # Mismo pipeline que benchmark_batchesV2 y profile_pytorch.
            # Las regiones NVTX permiten ubicar las etapas en Nsight Systems.
            # No anaden sincronizaciones ni cambian la precision del modelo.
            with torch.cuda.nvtx.range("batch_pipeline"):
                return pipeline.process_batch(
                    samples, start, args.batch_size, manifest_path.parent,
                    args.prompt, model, transform, postprocessor,
                    save_dir=args.output / "predictions" if save else None,
                    stage_context=torch.cuda.nvtx.range,
                )

        def run_pass(save=False):
            """Procesa TODAS las imagenes del manifest, batch a batch.

            Devuelve las detecciones por imagen y la latencia de cada batch.
            """
            counts = []
            batch_times = []
            for start in range(0, len(samples), args.batch_size):
                # Baseline serial: cada batch termina en CPU antes del siguiente.
                # [MEDICION TIEMPO] >>> inicio de la latencia de UN batch
                begin = time.perf_counter()
                counts.extend(one_batch(start, save=save))
                torch.cuda.synchronize()  # Asegura que la GPU ha terminado antes de parar el reloj.
                batch_times.append(time.perf_counter() - begin)
                # [MEDICION TIEMPO] <<< fin de la latencia de UN batch
            return counts, batch_times

        rows = []
        latency_rows = []
        # inference_mode: sin calculo de gradientes. autocast BF16: la mayoria
        # de operaciones se ejecutan en bfloat16 (como en el notebook oficial).
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):

            # ==============================================================
            # ETAPA 6. Calentamiento (NO se mide)
            # Las primeras pasadas son lentas: compilacion de kernels CUDA,
            # reserva de memoria, caches de disco... Se descartan.
            # ==============================================================
            for i in range(args.warmup):
                run_pass()
                torch.cuda.synchronize()
                print(f"Warmup {i + 1}/{args.warmup}", flush=True)

            # ==============================================================
            # ETAPA 7. Pasadas medidas (repeats veces)
            # Cada repeticion procesa todas las imagenes y produce una fila
            # de measurements.csv.
            # ==============================================================
            # [NSIGHT] Capturar solo las pasadas posteriores al calentamiento.
            # --capture-range=cudaProfilerApi activa estas marcas en nsys.
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            try:
                reference_counts = None
                for i in range(args.repeats):
                    # --- Preparacion (fuera de las ventanas de medicion) ---
                    check_exclusive(handle)
                    torch.cuda.synchronize()  # Nada pendiente en la GPU antes de empezar.
                    # [MEDICION VRAM] >>> reiniciar el pico de memoria para esta pasada
                    torch.cuda.reset_peak_memory_stats()

                    # La ventana energetica engloba ligeramente la ventana temporal.
                    # [MEDICION ENERGIA] >>> lectura inicial del contador
                    e0 = nvml.nvmlDeviceGetTotalEnergyConsumption(handle)
                    # [MEDICION TIEMPO] >>> inicio de la pasada completa
                    start = time.perf_counter()

                    counts, latencies = run_pass()  # <- lo que se mide

                    torch.cuda.synchronize()  # Esperar a que la GPU termine de verdad.
                    elapsed = time.perf_counter() - start
                    # [MEDICION TIEMPO] <<< fin de la pasada completa
                    e1 = nvml.nvmlDeviceGetTotalEnergyConsumption(handle)
                    # [MEDICION ENERGIA] <<< lectura final del contador

                    # --- Validaciones (fuera de las ventanas de medicion) ---
                    # Si otro proceso aparecio durante la pasada, la energia no es solo nuestra.
                    check_exclusive(handle)
                    if e1 <= e0:
                        raise RuntimeError("El contador de energia no avanzo: medicion invalida")
                    # Las detecciones deberian ser identicas en todas las repeticiones.
                    if reference_counts is None:
                        reference_counts = counts
                    elif counts != reference_counts:
                        print("Aviso: cambiaron los recuentos de detecciones", flush=True)

                    # --- Calculo de metricas de esta repeticion ---
                    joules = (e1 - e0) / 1000  # NVML da milijulios
                    # [MEDICION VRAM] <<< se lee el pico dentro del diccionario (max_memory_*)
                    rows.append({
                        "repeat": i + 1, "batch_size": args.batch_size,
                        "num_images": len(samples), "total_seconds": elapsed,
                        "images_per_second": len(samples) / elapsed,
                        "amortized_ms_per_image": elapsed * 1000 / len(samples),
                        "gpu_energy_j": joules, "gpu_j_per_image": joules / len(samples),
                        "gpu_average_power_w_approx": joules / elapsed,
                        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
                        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
                        "detections_per_image": json.dumps(counts),
                    })
                    latency_rows.extend({"repeat": i + 1, "batch_index": j,
                                         "batch_size": args.batch_size, "latency_ms": s * 1000}
                                        for j, s in enumerate(latencies))
                    # --- Guardado ---
                    # Escritura e impresion fuera de las ventanas de tiempo y energia.
                    # Se reescriben en cada repeticion: si el proceso muere, no se pierde lo medido.
                    write_csv(args.output / "measurements.csv", rows)
                    write_csv(args.output / "batch_latencies.csv", latency_rows)
                    print(f"{i + 1}/{args.repeats}: {elapsed:.3f}s | "
                          f"{len(samples)/elapsed:.2f} img/s | {joules/len(samples):.3f} J/img", flush=True)
            finally:
                # Cerrar la captura incluso si falla una pasada.
                # La pasada opcional de predicciones queda fuera de la captura.
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStop()

            # ==============================================================
            # ETAPA 8 (opcional). Pasada extra para guardar predicciones (NO se mide)
            # Guardar .npz es lento; por eso va aparte y despues de medir.
            # ==============================================================
            if args.save_predictions:
                print("Pasada EXTRA de validacion, no medida...", flush=True)
                run_pass(save=True)

        # ==================================================================
        # ETAPA 9. Resumen de todas las repeticiones -> summary.json
        # median_*  = valor tipico de una repeticion (robusto a valores atipicos)
        # overall_* = total acumulado / total de imagenes (media ponderada)
        # ==================================================================
        def median(key):
            return float(np.median([r[key] for r in rows]))
        save_json(args.output / "summary.json", {
            "status": "completed", "batch_size": args.batch_size,
            "num_images_per_pass": len(samples), "measured_passes": len(rows),
            "median_pass_seconds": median("total_seconds"),
            "overall_images_per_second": len(samples) * len(rows) / sum(r["total_seconds"] for r in rows),
            "median_gpu_j_per_image": median("gpu_j_per_image"),
            "overall_gpu_j_per_image": sum(r["gpu_energy_j"] for r in rows) / (len(samples) * len(rows)),
            "median_batch_latency_ms": float(np.median([r["latency_ms"] for r in latency_rows])),
            "p95_batch_latency_ms": float(np.percentile([r["latency_ms"] for r in latency_rows], 95)),
            "max_peak_allocated_gib": max(r["peak_allocated_gib"] for r in rows),
            "max_peak_reserved_gib": max(r["peak_reserved_gib"] for r in rows),
            "detections_per_image": reference_counts,
        })
        print(f"Completado: {args.output.resolve()}", flush=True)

    # ======================================================================
    # Gestion de errores: siempre queda constancia en status.json
    # ======================================================================
    # OOM = este batch size no cabe en la GPU. Es un resultado valido, no un fallo.
    except torch.OutOfMemoryError as exc:
        save_json(args.output / "status.json", {"status": "oom", "batch_size": args.batch_size, "error": str(exc)})
        print("OOM registrado. Esta configuracion no cabe; no se reduce el batch automaticamente.", flush=True)
        raise SystemExit(2)
    except Exception as exc:
        save_json(args.output / "status.json", {"status": "error", "error": repr(exc)})
        raise
    finally:
        nvml.nvmlShutdown()


if __name__ == "__main__":
    main()
