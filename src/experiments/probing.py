"""Experiment 1: Linear Probe vs. Weighted k-NN vs. Fine-Tuning.

Evaluates the accuracy-vs-compute trade-off across vision backbones on identical
train/validation splits:
  1. Weighted Cosine k-NN (0 trainable params, pure embedding geometry)
  2. Linear Probe (convex L2-regularized multinomial logistic regression)
  3. Partial / Full Fine-Tuning (end-to-end or last-block PyTorch adaptation)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
import timm
from timm.data import create_transform, resolve_model_data_config
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import BACKBONES
from src.data import ImageListDataset, ImageRecord
from src.embeddings import EmbeddingResult, resolve_device


@dataclass
class ProbeMetric:
    """Single evaluation row for Experiment 1."""

    backbone: str
    method: str
    accuracy: float
    macro_f1: float
    train_seconds: float
    trainable_params: int
    notes: str = ""

    def to_dict(self) -> Dict[str, object]:
        return {
            "backbone": self.backbone,
            "method": self.method,
            "accuracy": round(self.accuracy, 4),
            "macro_f1": round(self.macro_f1, 4),
            "train_seconds": round(self.train_seconds, 3),
            "trainable_params": self.trainable_params,
            "notes": self.notes,
        }


class WeightedCosineKNN:
    """Temperature-weighted cosine k-NN classifier (standard DINOv2 protocol)."""

    def __init__(self, k: int = 20, temperature: float = 0.07) -> None:
        self.k = k
        self.temperature = temperature
        self._train_emb: Optional[np.ndarray] = None
        self._train_labels: Optional[np.ndarray] = None
        self._num_classes: int = 0

    def fit(self, train_emb_norm: np.ndarray, train_labels: np.ndarray) -> "WeightedCosineKNN":
        self._train_emb = train_emb_norm.astype(np.float32)
        self._train_labels = train_labels.astype(np.int64)
        self._num_classes = int(self._train_labels.max()) + 1
        return self

    def query_neighbors(
        self, query_emb_norm: np.ndarray, k: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (top_k_indices, top_k_cosine_similarities) for each query vector."""
        if self._train_emb is None:
            raise RuntimeError("WeightedCosineKNN must be fitted before querying.")
        k_eff = min(k or self.k, len(self._train_emb))
        sims = query_emb_norm.astype(np.float32) @ self._train_emb.T  # (Q, N_train)
        idx = np.argpartition(-sims, kth=k_eff - 1, axis=1)[:, :k_eff]
        row_ids = np.arange(sims.shape[0])[:, None]
        top_sims = sims[row_ids, idx]
        order = np.argsort(-top_sims, axis=1)
        return idx[row_ids, order], top_sims[row_ids, order]

    def predict(self, query_emb_norm: np.ndarray) -> np.ndarray:
        if self._train_labels is None:
            raise RuntimeError("WeightedCosineKNN must be fitted before predicting.")
        nn_idx, nn_sims = self.query_neighbors(query_emb_norm, k=self.k)
        nn_labels = self._train_labels[nn_idx]
        # Shift by row max for numerical stability before exp(sim / tau)
        scaled = (nn_sims - nn_sims.max(axis=1, keepdims=True)) / self.temperature
        weights = np.exp(scaled)

        votes = np.zeros((query_emb_norm.shape[0], self._num_classes), dtype=np.float64)
        for i in range(query_emb_norm.shape[0]):
            np.add.at(votes[i], nn_labels[i], weights[i])
        return votes.argmax(axis=1)


def evaluate_knn(
    train_res: EmbeddingResult,
    val_res: EmbeddingResult,
    k: int = 20,
    temperature: float = 0.07,
) -> Tuple[ProbeMetric, WeightedCosineKNN]:
    """Run temperature-weighted cosine k-NN evaluation on frozen embeddings."""
    k_eff = min(k, len(train_res.labels))
    t0 = time.perf_counter()
    knn = WeightedCosineKNN(k=k_eff, temperature=temperature).fit(
        train_res.embeddings_norm, train_res.labels
    )
    preds = knn.predict(val_res.embeddings_norm)
    elapsed = time.perf_counter() - t0

    metric = ProbeMetric(
        backbone=train_res.backbone_key,
        method=f"k-NN (k={k_eff})",
        accuracy=float(accuracy_score(val_res.labels, preds)),
        macro_f1=float(f1_score(val_res.labels, preds, average="macro", zero_division=0)),
        train_seconds=elapsed,
        trainable_params=0,
        notes=f"cosine, tau={temperature}",
    )
    return metric, knn


def evaluate_linear_probe(
    train_res: EmbeddingResult,
    val_res: EmbeddingResult,
    c_reg: float = 10.0,
    seed: int = 42,
) -> Tuple[ProbeMetric, LogisticRegression]:
    """Fit a convex L2-regularized multinomial linear probe on frozen features."""
    t0 = time.perf_counter()
    clf = LogisticRegression(
        C=c_reg,
        max_iter=1000,
        random_state=seed,
    )
    clf.fit(train_res.embeddings_norm, train_res.labels)
    elapsed = time.perf_counter() - t0

    preds = clf.predict(val_res.embeddings_norm)
    num_classes = len(np.unique(train_res.labels))
    feat_dim = train_res.embeddings_norm.shape[1]
    trainable_params = int((feat_dim + 1) * num_classes)

    metric = ProbeMetric(
        backbone=train_res.backbone_key,
        method="Linear Probe",
        accuracy=float(accuracy_score(val_res.labels, preds)),
        macro_f1=float(f1_score(val_res.labels, preds, average="macro", zero_division=0)),
        train_seconds=elapsed,
        trainable_params=trainable_params,
        notes=f"LogReg C={c_reg} on L2-norm features",
    )
    return metric, clf


def _configure_trainable_layers(model: nn.Module, ft_mode: str) -> None:
    """Freeze/unfreeze backbone layers for 'last_block' or 'full' fine-tuning."""
    if ft_mode == "full":
        for p in model.parameters():
            p.requires_grad = True
        return

    if ft_mode != "last_block":
        raise ValueError(f"Unsupported ft_mode '{ft_mode}'. Choose 'last_block' or 'full'.")

    # Freeze everything first, then unfreeze the classification head + final feature block
    for p in model.parameters():
        p.requires_grad = False

    # Always unfreeze classifier head & final norm/pool modules
    for attr in ("head", "fc", "fc_norm", "norm", "attn_pool"):
        mod = getattr(model, attr, None)
        if isinstance(mod, nn.Module):
            for p in mod.parameters():
                p.requires_grad = True

    # ViT (DINOv2 / SigLIP 2): unfreeze last transformer block
    if hasattr(model, "blocks") and len(model.blocks) > 0:
        for p in model.blocks[-1].parameters():
            p.requires_grad = True
    # ConvNeXt: unfreeze final stage
    elif hasattr(model, "stages") and len(model.stages) > 0:
        for p in model.stages[-1].parameters():
            p.requires_grad = True


def evaluate_finetuning(
    backbone_key: str,
    train_records: Sequence[ImageRecord],
    val_records: Sequence[ImageRecord],
    num_classes: int,
    epochs: int = 3,
    batch_size: int = 16,
    lr: float = 1e-4,
    weight_decay: float = 1e-2,
    ft_mode: str = "last_block",
    pretrained: bool = True,
    device: Optional[torch.device] = None,
    seed: int = 42,
    num_workers: int = 0,
) -> ProbeMetric:
    """Fine-tune the backbone (last block or full) + linear head with AdamW."""
    torch.manual_seed(seed)
    dev = device or resolve_device()
    spec = BACKBONES[backbone_key]

    create_kwargs = {"pretrained": pretrained, "num_classes": num_classes}
    if spec.supports_dynamic_img_size:
        create_kwargs["img_size"] = spec.input_size
        create_kwargs["dynamic_img_size"] = True

    model = timm.create_model(spec.timm_name, **create_kwargs)
    _configure_trainable_layers(model, ft_mode=ft_mode)
    model.to(dev)

    data_cfg = resolve_model_data_config(model)
    data_cfg["input_size"] = (3, spec.input_size, spec.input_size)
    train_tf = create_transform(**data_cfg, is_training=True)
    val_tf = create_transform(**data_cfg, is_training=False)

    train_loader = DataLoader(
        ImageListDataset(train_records, transform=train_tf),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(dev.type == "cuda"),
    )
    val_loader = DataLoader(
        ImageListDataset(val_records, transform=val_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(dev.type == "cuda"),
    )

    trainable = [p for p in model.parameters() if p.requires_grad]
    trainable_params = int(sum(p.numel() for p in trainable))

    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    total_steps = max(1, epochs * len(train_loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    criterion = nn.CrossEntropyLoss()
    use_amp = dev.type == "cuda"

    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for images, targets in train_loader:
            images = images.to(dev, non_blocking=True)
            targets = targets.to(dev, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            scheduler.step()
    train_seconds = time.perf_counter() - t0

    model.eval()
    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    with torch.inference_mode():
        for images, targets in val_loader:
            images = images.to(dev, non_blocking=True)
            with torch.amp.autocast(device_type=dev.type, enabled=use_amp):
                logits = model(images)
            all_preds.append(logits.argmax(dim=-1).cpu().numpy())
            all_targets.append(targets.numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)

    return ProbeMetric(
        backbone=backbone_key,
        method=f"Fine-Tune ({ft_mode})",
        accuracy=float(accuracy_score(y_true, y_pred)),
        macro_f1=float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        train_seconds=train_seconds,
        trainable_params=trainable_params,
        notes=f"{epochs} epochs, lr={lr:g}",
    )
