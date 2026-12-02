"""Pipeline compartido de SAM 3 para benchmark y profiling.

No ejecuta experimentos al importarse. El llamador controla inference_mode,
autocast BF16, TF32, sincronizacion, calentamiento y ventanas de medicion.
stage_context permite etiquetar etapas sin depender de torch.profiler aqui.
"""
import csv
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pynvml as nvml
import torch
from PIL import Image

import sam3
from sam3.eval.postprocessors import PostProcessImage
from sam3.model.utils.misc import copy_data_to_device
from sam3.model_builder import build_sam3_image_model
from sam3.train.data.collator import collate_fn_api
from sam3.train.data.sam3_image_dataset import (
    Datapoint, FindQueryLoaded, Image as SAMImage, InferenceMetadata,
)
from sam3.train.transforms.basic_for_api import (
    ComposeAPI, NormalizeAPI, RandomResizeAPI, ToTensorAPI,
)


from contextlib import nullcontext

BATCH_SIZES = [1, 2, 4, 8, 16, 32]
RESOLUTION = 1008
THRESHOLD = 0.5

def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path, records):
    """Reescribe el CSV completo; las columnas salen de las claves del primer registro."""
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def sha256_file(path, chunk_size=8 * 1024 * 1024):
    """Hash SHA-256 leyendo por bloques, para no cargar en memoria ficheros de varios GB."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def git_state(path):
    """El diff conserva cambios locales que el commit por si solo no identifica."""
    def run(*args):
        return subprocess.check_output(
            ["git", "-C", str(path), *args], text=True, stderr=subprocess.DEVNULL
        ).strip()
    try:
        return {"commit": run("rev-parse", "HEAD"),
                "status": run("status", "--porcelain"), "diff": run("diff", "HEAD")}
    except (OSError, subprocess.CalledProcessError):
        return None


def check_exclusive(handle):
    """La energia es de toda la GPU: otro proceso invalidaria su atribucion."""
    others = [p.pid for p in nvml.nvmlDeviceGetComputeRunningProcesses(handle)
              if p.pid != os.getpid()]
    if others:
        raise RuntimeError(f"GPU compartida con procesos {others}; no medir energia")


def load_manifest(path, batch_size):
    """Lee el manifest y comprueba que todas las imagenes existen y se reparten en batches completos.

    Devuelve la ruta absoluta (las imagenes son relativas a su carpeta) y el contenido.
    """
    manifest_path = path.resolve()
    manifest = json.loads(manifest_path.read_text())
    samples = manifest["samples"]
    if not samples or len(samples) % batch_size:
        raise ValueError("El numero de imagenes debe ser positivo y divisible por batch size")
    for s in samples:
        if not (manifest_path.parent / s["image"]).is_file():
            raise FileNotFoundError(manifest_path.parent / s["image"])
    if len({s["sample_id"] for s in samples}) != len(samples):
        raise ValueError("Los sample_id deben ser unicos")
    return manifest_path, manifest


def load_model(checkpoint):
    """Construye SAM 3 original en modo evaluacion y mide cuanto tarda la carga."""
    torch.cuda.synchronize()
    t = time.perf_counter()
    kwargs = {"checkpoint_path": str(checkpoint)} if checkpoint else {}
    model = build_sam3_image_model(**kwargs).eval()
    torch.cuda.synchronize()
    return model, time.perf_counter() - t


def build_pipeline():
    """Preprocesado y postprocesado del notebook oficial de SAM 3."""
    transform = ComposeAPI(transforms=[
        # Redimensiona a un cuadrado RESOLUTION x RESOLUTION (sin mantener proporcion).
        RandomResizeAPI(sizes=RESOLUTION, max_size=RESOLUTION, square=True,
                        consistent_transform=False),
        ToTensorAPI(),
        # Lleva los pixeles de [0, 1] a [-1, 1].
        NormalizeAPI(mean=[0.5] * 3, std=[0.5] * 3),
    ])
    postprocessor = PostProcessImage(
        max_dets_per_img=-1,             # Sin limite de detecciones por imagen
        iou_type="segm",                 # Devolver mascaras, no solo cajas
        use_original_sizes_box=True,     # Cajas en coordenadas de la imagen original
        use_original_sizes_mask=True,    # Mascaras reescaladas al tamano original (en GPU)
        convert_mask_to_rle=False,       # Mascaras como tensores, sin comprimir
        detection_threshold=THRESHOLD,
        to_cpu=False,                    # La copia a CPU se hace despues, dentro del tiempo medido
    )
    return transform, postprocessor


def make_datapoint(image_path, query_id, prompt, transform, stage_context=None):
    """Convierte una imagen + un prompt de texto en la entrada que espera SAM 3.

    Un Datapoint contiene imagenes y "consultas" (find queries). Aqui hay una sola
    imagen y una sola consulta: "encuentra todos los <prompt>".
    query_id identifica la consulta; el postprocesador devuelve los resultados
    en un diccionario indexado por ese id.
    """
    stage = stage_context or (lambda name: nullcontext())
    with stage("01_read_decode"):
        with Image.open(image_path) as src:
            image = src.convert("RGB")
    with stage("02_preprocess"):
        width, height = image.size
        point = Datapoint(find_queries=[], images=[
            SAMImage(data=image, objects=[], size=[height, width])
        ])
        point.find_queries.append(FindQueryLoaded(
            query_text=prompt, image_id=0, object_ids_output=[],
            is_exhaustive=True, query_processing_order=0,
            inference_metadata=InferenceMetadata(
                coco_image_id=query_id, original_image_id=query_id,
                original_category_id=1, original_size=[height, width],
                object_id=0, frame_index=0,
            ),
        ))
        return transform(point)


def process_batch(samples, start, batch_size, samples_root, prompt, model,
                  transform, postprocessor, save_dir=None, stage_context=None):
    """Un forward por batch; devuelve detecciones por imagen tras copiar a CPU.

    Sin sincronizaciones extra entre etapas. El llamador espera al final del
    batch y mide tiempo/energia. save_dir se usa solo en la pasada extra.
    """
    stage = stage_context or (lambda name: nullcontext())
    group = samples[start:start + batch_size]
    # Lectura y preprocesado intercalados por imagen, igual que el baseline.
    points = [make_datapoint(samples_root / sample["image"], start + offset + 1,
                             prompt, transform, stage_context)
              for offset, sample in enumerate(group)]
    with stage("03_collate"):
        batch = collate_fn_api(points, dict_key="input")["input"]
    with stage("04_host_to_device"):
        batch = copy_data_to_device(batch, torch.device("cuda"), non_blocking=True)
    with stage("05_model_inference"):
        output = model(batch)
    with stage("06_postprocessing"):
        results = postprocessor.process_results(output, batch.find_metadatas)
    counts = []
    for offset, sample in enumerate(group):
        with stage("07_device_to_host"):
            item = results[start + offset + 1]
            cpu = {k: item[k].detach().cpu() for k in ("masks", "boxes", "scores")}
            counts.append(int(cpu["scores"].numel()))
        if save_dir is not None:
            save_dir.mkdir(exist_ok=True)
            np.savez_compressed(save_dir / (sample["sample_id"] + ".npz"),
                                **{k: v.float().numpy() if v.is_floating_point()
                                   else v.numpy() for k, v in cpu.items()})
        del cpu
    return counts
