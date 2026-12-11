"""Experiment 3: Corruption Robustness, Cosine Feature Drift & UMAP Projection.

Evaluates how much a vision backbone's representations shift under realistic
visual degradations (blur, noise, low-light, tight crop):
  - Cosine feature drift: mean(1 - cos(z_clean, z_corrupt))
  - Downstream accuracy retention (Linear Probe & k-NN)
  - One-class false-alarm shift on normal images (using Mahalanobis detector)
  - Shared 2D UMAP projection (fit on clean, transform corrupted) for visualizing
    cluster separation and drift vectors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from src.experiments.one_class import OneClassSuite
from src.experiments.probing import WeightedCosineKNN


@dataclass
class RobustnessMetric:
    """Single (backbone, corruption) robustness measurement."""

    backbone: str
    corruption: str
    severity: int
    cosine_drift_mean: float
    cosine_drift_p95: float
    linear_acc_clean: Optional[float]
    linear_acc_corrupt: Optional[float]
    linear_retention: Optional[float]
    knn_acc_clean: Optional[float]
    knn_acc_corrupt: Optional[float]
    knn_retention: Optional[float]
    normal_false_alarm_rate: float
    anomaly_score_shift_z: float

    def to_dict(self) -> Dict[str, object]:
        def _r(v: Optional[float]) -> Optional[float]:
            return None if v is None else round(v, 4)

        return {
            "backbone": self.backbone,
            "corruption": self.corruption,
            "severity": self.severity,
            "cosine_drift_mean": round(self.cosine_drift_mean, 4),
            "cosine_drift_p95": round(self.cosine_drift_p95, 4),
            "linear_acc_clean": _r(self.linear_acc_clean),
            "linear_acc_corrupt": _r(self.linear_acc_corrupt),
            "linear_retention": _r(self.linear_retention),
            "knn_acc_clean": _r(self.knn_acc_clean),
            "knn_acc_corrupt": _r(self.knn_acc_corrupt),
            "knn_retention": _r(self.knn_retention),
            "normal_false_alarm_rate": round(self.normal_false_alarm_rate, 4),
            "anomaly_score_shift_z": round(self.anomaly_score_shift_z, 3),
        }


@dataclass
class Projection2D:
    """Fitted 2D projector mapping clean and corrupted embeddings into one space."""

    method: str  # "umap" or "pca"
    clean_coords: np.ndarray  # shape (N, 2)
    projector: object         # fitted UMAP or PCA instance supporting .transform()

    def transform(self, emb_norm: np.ndarray) -> np.ndarray:
        coords = self.projector.transform(emb_norm.astype(np.float32))
        return np.asarray(coords, dtype=np.float32)


def compute_cosine_drift(
    clean_emb_norm: np.ndarray, corrupt_emb_norm: np.ndarray
) -> np.ndarray:
    """Per-sample cosine distance 1 - cos(z_clean, z_corrupt) in [0, 2]."""
    sims = np.sum(clean_emb_norm * corrupt_emb_norm, axis=1)
    return (1.0 - np.clip(sims, -1.0, 1.0)).astype(np.float32)


def evaluate_corruption_robustness(
    backbone_key: str,
    corruption: str,
    severity: int,
    clean_emb_norm: np.ndarray,
    corrupt_emb_norm: np.ndarray,
    val_labels: np.ndarray,
    linear_probe: Optional[LogisticRegression],
    knn_clf: Optional[WeightedCosineKNN],
    one_class_suite: OneClassSuite,
    normal_mask: np.ndarray,
) -> Tuple[RobustnessMetric, np.ndarray]:
    """Measure feature drift, accuracy retention, and OOD false-alarm shift."""
    drift = compute_cosine_drift(clean_emb_norm, corrupt_emb_norm)

    lin_clean = lin_corr = lin_ret = None
    if linear_probe is not None:
        lin_clean = float(accuracy_score(val_labels, linear_probe.predict(clean_emb_norm)))
        lin_corr = float(accuracy_score(val_labels, linear_probe.predict(corrupt_emb_norm)))
        lin_ret = float(lin_corr / max(lin_clean, 1e-8))

    knn_clean = knn_corr = knn_ret = None
    if knn_clf is not None:
        knn_clean = float(accuracy_score(val_labels, knn_clf.predict(clean_emb_norm)))
        knn_corr = float(accuracy_score(val_labels, knn_clf.predict(corrupt_emb_norm)))
        knn_ret = float(knn_corr / max(knn_clean, 1e-8))

    # Measure whether corruption causes normal samples to trigger false anomaly alarms
    # using Mahalanobis distance calibrated at the 95th percentile of clean normal val scores
    mahal_key = "Mahalanobis (Ledoit-Wolf)"
    clean_normal_scores = one_class_suite.detectors[mahal_key].score(clean_emb_norm[normal_mask])
    corrupt_normal_scores = one_class_suite.detectors[mahal_key].score(
        corrupt_emb_norm[normal_mask]
    )
    thresh_95 = float(np.percentile(clean_normal_scores, 95))
    false_alarm_rate = float(np.mean(corrupt_normal_scores > thresh_95))
    std_clean = max(float(np.std(clean_normal_scores)), 1e-6)
    score_shift_z = float((np.mean(corrupt_normal_scores) - np.mean(clean_normal_scores)) / std_clean)

    metric = RobustnessMetric(
        backbone=backbone_key,
        corruption=corruption,
        severity=severity,
        cosine_drift_mean=float(np.mean(drift)),
        cosine_drift_p95=float(np.percentile(drift, 95)),
        linear_acc_clean=lin_clean,
        linear_acc_corrupt=lin_corr,
        linear_retention=lin_ret,
        knn_acc_clean=knn_clean,
        knn_acc_corrupt=knn_corr,
        knn_retention=knn_ret,
        normal_false_alarm_rate=false_alarm_rate,
        anomaly_score_shift_z=score_shift_z,
    )
    return metric, drift


def fit_2d_projection(
    clean_emb_norm: np.ndarray,
    seed: int = 42,
    prefer_umap: bool = True,
) -> Projection2D:
    """Fit a 2D UMAP projection (or PCA fallback if umap-learn is not installed)."""
    x = clean_emb_norm.astype(np.float32)
    if prefer_umap and len(x) >= 10:
        try:
            import umap

            n_neighbors = min(15, max(5, len(x) // 5))
            reducer = umap.UMAP(
                n_components=2,
                n_neighbors=n_neighbors,
                min_dist=0.15,
                metric="cosine",
                random_state=seed,
            )
            coords = reducer.fit_transform(x)
            return Projection2D(
                method="umap",
                clean_coords=np.asarray(coords, dtype=np.float32),
                projector=reducer,
            )
        except ImportError:
            pass

    pca = PCA(n_components=2, random_state=seed)
    coords = pca.fit_transform(x)
    return Projection2D(
        method="pca",
        clean_coords=np.asarray(coords, dtype=np.float32),
        projector=pca,
    )
