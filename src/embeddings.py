"""Vision backbone loading, batched embedding extraction, and disk caching."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import timm
from timm.data import create_transform, resolve_model_data_config
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import BACKBONES, BackboneSpec
from src.data import ImageListDataset, ImageRecord


@dataclass
class EmbeddingResult:
    """Extracted embeddings and metadata for a dataset split."""

    backbone_key: str
    embeddings: np.ndarray        # Raw float32 features, shape (N, D)
    embeddings_norm: np.ndarray   # L2-normalized float32 features, shape (N, D)
    labels: np.ndarray            # Integer class labels, shape (N,)
    is_anomaly: np.ndarray        # Binary anomaly flags (0=normal, 1=anomaly), shape (N,)
    paths: np.ndarray             # String file paths, shape (N,)
    extract_seconds: float
    images_per_sec: float


def resolve_device(preferred: str = "auto") -> torch.device:
    """Select CUDA, Apple MPS, or CPU cleanly."""
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_backbone(
    backbone_key: str,
    pretrained: bool = True,
    device: Optional[torch.device] = None,
) -> Tuple[nn.Module, object, BackboneSpec, int]:
    """Load a timm vision encoder with its exact model-specific preprocessing.

    Using ``num_classes=0`` strips the classification head and returns the
    global pooled representation (GAP for ConvNeXt, CLS/pool for DINOv2,
    MAP/attention-pool for SigLIP 2). Using ``resolve_model_data_config``
    guarantees each model receives its exact resolution and normalization
    (for example, SigLIP uses mean=0.5, std=0.5 instead of ImageNet stats).
    """
    if backbone_key not in BACKBONES:
        raise ValueError(f"Unknown backbone '{backbone_key}'. Choose from {list(BACKBONES)}.")
    spec = BACKBONES[backbone_key]
    dev = device or resolve_device()

    create_kwargs = {"pretrained": pretrained, "num_classes": 0}
    if spec.supports_dynamic_img_size:
        create_kwargs["img_size"] = spec.input_size
        create_kwargs["dynamic_img_size"] = True

    model = timm.create_model(spec.timm_name, **create_kwargs)
    model.eval()
    model.to(dev)

    data_cfg = resolve_model_data_config(model)
    # Pin controlled spatial resolution (e.g. 224x224 for DINOv2 instead of 518x518)
    # while keeping each backbone's exact normalization mean/std and interpolation.
    data_cfg["input_size"] = (3, spec.input_size, spec.input_size)
    eval_transform = create_transform(**data_cfg, is_training=False)
    feat_dim = int(model.num_features)
    return model, eval_transform, spec, feat_dim


def embed_single_image(
    model: nn.Module,
    transform: object,
    image: Image.Image,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Embed a single PIL image and return (raw_vec, l2_norm_vec) as 1D float32 arrays."""
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.inference_mode():
        feat = model(tensor)
        if feat.ndim > 2:
            feat = feat.mean(dim=tuple(range(2, feat.ndim)))
        norm = F.normalize(feat, p=2, dim=-1)
    return feat.squeeze(0).cpu().float().numpy(), norm.squeeze(0).cpu().float().numpy()


def extract_or_load_embeddings(
    records: Sequence[ImageRecord],
    backbone_key: str,
    split_name: str,
    split_signature: str,
    cache_dir: Path,
    corruption: str = "clean",
    severity: int = 2,
    batch_size: int = 32,
    num_workers: int = 0,
    pretrained: bool = True,
    device: Optional[torch.device] = None,
    seed: int = 42,
    force_recompute: bool = False,
    model_and_transform: Optional[Tuple[nn.Module, object]] = None,
) -> EmbeddingResult:
    """Extract frozen visual embeddings with automatic .npz disk caching."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    pt_tag = "pt" if pretrained else "rand"
    corr_tag = "clean" if corruption == "clean" else f"{corruption}_s{severity}"
    cache_path = cache_dir / f"{backbone_key}_{pt_tag}_{split_signature}_{split_name}_{corr_tag}.npz"

    if cache_path.exists() and not force_recompute:
        data = np.load(cache_path, allow_pickle=False)
        return EmbeddingResult(
            backbone_key=backbone_key,
            embeddings=data["embeddings"].astype(np.float32),
            embeddings_norm=data["embeddings_norm"].astype(np.float32),
            labels=data["labels"].astype(np.int64),
            is_anomaly=data["is_anomaly"].astype(np.int64),
            paths=data["paths"].astype(str),
            extract_seconds=float(data["extract_seconds"]),
            images_per_sec=float(data["images_per_sec"]),
        )

    dev = device or resolve_device()
    if model_and_transform is not None:
        model, transform = model_and_transform
    else:
        model, transform, _, _ = load_backbone(backbone_key, pretrained=pretrained, device=dev)

    dataset = ImageListDataset(
        records=records,
        transform=transform,
        corruption=corruption,
        severity=severity,
        seed=seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(dev.type == "cuda"),
    )

    chunks = []
    use_amp = dev.type == "cuda"
    t0 = time.perf_counter()
    with torch.inference_mode():
        for images, _ in tqdm(
            loader,
            desc=f"[{backbone_key}] {split_name} ({corr_tag})",
            leave=False,
        ):
            images = images.to(dev, non_blocking=True)
            with torch.amp.autocast(device_type=dev.type, enabled=use_amp):
                feats = model(images)
                if feats.ndim > 2:
                    feats = feats.mean(dim=tuple(range(2, feats.ndim)))
            chunks.append(feats.float().cpu().numpy())
    elapsed = max(time.perf_counter() - t0, 1e-6)

    raw = np.concatenate(chunks, axis=0).astype(np.float32)
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    emb_norm = raw / np.clip(norms, 1e-12, None)

    labels = np.array([r.label for r in records], dtype=np.int64)
    is_anomaly = np.array([r.is_anomaly for r in records], dtype=np.int64)
    paths = np.array([r.path for r in records], dtype=str)
    throughput = float(len(records) / elapsed)

    np.savez_compressed(
        cache_path,
        embeddings=raw,
        embeddings_norm=emb_norm,
        labels=labels,
        is_anomaly=is_anomaly,
        paths=paths,
        extract_seconds=np.array(elapsed, dtype=np.float64),
        images_per_sec=np.array(throughput, dtype=np.float64),
    )

    return EmbeddingResult(
        backbone_key=backbone_key,
        embeddings=raw,
        embeddings_norm=emb_norm,
        labels=labels,
        is_anomaly=is_anomaly,
        paths=paths,
        extract_seconds=elapsed,
        images_per_sec=throughput,
    )
