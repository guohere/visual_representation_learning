"""Experiment 2: One-Class Anomaly Detection on Frozen Vision Embeddings.

Fits three classical one-class detectors strictly on NORMAL training embeddings
(zero anomalies observed at training time) and evaluates AUROC, Average Precision
(AP), and FPR@95%TPR on unseen test anomalies:
  1. Mahalanobis Distance with Ledoit-Wolf shrinkage covariance
  2. One-Class SVM (RBF kernel)
  3. k-NN Density (mean cosine distance to top-k normal neighbors)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.covariance import LedoitWolf
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.svm import OneClassSVM


@dataclass
class OneClassMetric:
    """Evaluation summary for one (backbone, detector) pair."""

    backbone: str
    detector: str
    auroc: float
    auroc_std: float
    average_precision: float
    fpr_at_95_tpr: float
    num_tasks: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "backbone": self.backbone,
            "detector": self.detector,
            "auroc": round(self.auroc, 4),
            "auroc_std": round(self.auroc_std, 4),
            "average_precision": round(self.average_precision, 4),
            "fpr_at_95_tpr": round(self.fpr_at_95_tpr, 4),
            "num_tasks": self.num_tasks,
        }


def compute_fpr_at_95_tpr(y_true: np.ndarray, scores: np.ndarray) -> float:
    """False positive rate at 95% true positive rate (lower is better)."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    valid = np.where(tpr >= 0.95)[0]
    if len(valid) == 0:
        return 1.0
    return float(fpr[valid[0]])


class MahalanobisDetector:
    """Shrinkage-regularized Mahalanobis distance in embedding space.

    Empirical covariance matrices become singular or noisy when embedding
    dimension D (384-768) approaches or exceeds normal sample count N.
    Ledoit-Wolf analytical shrinkage regularizes Sigma toward a scaled identity
    matrix, producing a stable precision matrix without manual tuning.
    """

    def __init__(self) -> None:
        self._mean: Optional[np.ndarray] = None
        self._precision: Optional[np.ndarray] = None

    def fit(self, normal_emb_norm: np.ndarray) -> "MahalanobisDetector":
        x = normal_emb_norm.astype(np.float64)
        lw = LedoitWolf(assume_centered=False).fit(x)
        self._mean = lw.location_
        self._precision = lw.precision_
        return self

    def score(self, emb_norm: np.ndarray) -> np.ndarray:
        if self._mean is None or self._precision is None:
            raise RuntimeError("MahalanobisDetector must be fitted before scoring.")
        diff = emb_norm.astype(np.float64) - self._mean[None, :]
        # Squared Mahalanobis distance: (x - mu)^T Sigma^{-1} (x - mu)
        quad = np.einsum("ij,jk,ik->i", diff, self._precision, diff)
        return np.sqrt(np.clip(quad, 0.0, None)).astype(np.float32)


class OCSVMDetector:
    """One-Class SVM with RBF kernel on L2-normalized features."""

    def __init__(self, nu: float = 0.05, gamma: str = "scale") -> None:
        self.nu = nu
        self.gamma = gamma
        self._svm = OneClassSVM(kernel="rbf", nu=nu, gamma=gamma)

    def fit(self, normal_emb_norm: np.ndarray) -> "OCSVMDetector":
        self._svm.fit(normal_emb_norm.astype(np.float64))
        return self

    def score(self, emb_norm: np.ndarray) -> np.ndarray:
        # Negate decision function so higher score = more anomalous
        return (-self._svm.decision_function(emb_norm.astype(np.float64))).astype(np.float32)


class KNNDensityDetector:
    """Non-parametric k-NN cosine density score (image-level PatchCore idea)."""

    def __init__(self, k: int = 5) -> None:
        self.k = k
        self._bank: Optional[np.ndarray] = None

    def fit(self, normal_emb_norm: np.ndarray) -> "KNNDensityDetector":
        self._bank = normal_emb_norm.astype(np.float32)
        return self

    def score(self, emb_norm: np.ndarray) -> np.ndarray:
        if self._bank is None:
            raise RuntimeError("KNNDensityDetector must be fitted before scoring.")
        k_eff = min(self.k, len(self._bank))
        dists = cdist(emb_norm.astype(np.float32), self._bank, metric="cosine")
        nearest = np.partition(dists, kth=k_eff - 1, axis=1)[:, :k_eff]
        return nearest.mean(axis=1).astype(np.float32)


class OneClassSuite:
    """Bundle of all three one-class detectors fitted on a normal training set."""

    def __init__(self, knn_k: int = 5, ocsvm_nu: float = 0.05) -> None:
        self.detectors: Dict[str, object] = {
            "Mahalanobis (Ledoit-Wolf)": MahalanobisDetector(),
            "One-Class SVM (RBF)": OCSVMDetector(nu=ocsvm_nu),
            f"k-NN Density (k={knn_k})": KNNDensityDetector(k=knn_k),
        }
        self.clean_normal_scores: Dict[str, np.ndarray] = {}

    def fit(self, normal_train_emb_norm: np.ndarray) -> "OneClassSuite":
        for name, det in self.detectors.items():
            det.fit(normal_train_emb_norm)
            self.clean_normal_scores[name] = det.score(normal_train_emb_norm)
        return self

    def score_all(self, emb_norm: np.ndarray) -> Dict[str, np.ndarray]:
        return {name: det.score(emb_norm) for name, det in self.detectors.items()}

    def percentile_vs_normal(self, scores: Dict[str, float]) -> Dict[str, float]:
        """Express each scalar anomaly score as a percentile of training-normal scores."""
        percentiles: Dict[str, float] = {}
        for name, val in scores.items():
            ref = self.clean_normal_scores[name]
            percentiles[name] = float(100.0 * np.mean(ref <= val))
        return percentiles


def evaluate_one_class_benchmark(
    backbone_key: str,
    train_emb_norm: np.ndarray,
    train_labels: np.ndarray,
    val_emb_norm: np.ndarray,
    val_labels: np.ndarray,
    val_is_anomaly: np.ndarray,
    task_type: str,
    class_names: Sequence[str],
    reference_normal_class: int = 0,
    knn_k: int = 5,
) -> Tuple[List[OneClassMetric], OneClassSuite, np.ndarray]:
    """Run one-class anomaly detection benchmark.

    - For 'one_class' datasets (e.g. MVTec-AD): fits on all train/good samples
      and evaluates on val (good=0 vs defect=1).
    - For 'multiclass' datasets (e.g. Imagenette): runs leave-one-class-in over
      every class (fit ONLY on train[y == c], test val[y == c] as normal vs
      val[y != c] as unseen anomalies) and reports mean +/- std across classes.

    Returns:
        metrics: Aggregated OneClassMetric list (one per detector).
        reference_suite: Fitted OneClassSuite for the reference normal class
            (used in Experiment 3 corruption-alarm analysis and the Explorer).
        reference_val_normal_mask: Boolean mask of normal validation samples
            for the reference suite.
    """
    per_detector: Dict[str, List[Tuple[float, float, float]]] = {}
    reference_suite: Optional[OneClassSuite] = None
    reference_val_normal_mask: np.ndarray

    if task_type == "one_class":
        suite = OneClassSuite(knn_k=knn_k).fit(train_emb_norm)
        scores_map = suite.score_all(val_emb_norm)
        y_anom = val_is_anomaly.astype(np.int64)
        for det_name, scores in scores_map.items():
            auroc = float(roc_auc_score(y_anom, scores))
            ap = float(average_precision_score(y_anom, scores))
            fpr95 = compute_fpr_at_95_tpr(y_anom, scores)
            per_detector.setdefault(det_name, []).append((auroc, ap, fpr95))
        reference_suite = suite
        reference_val_normal_mask = (y_anom == 0)
    else:
        unique_classes = sorted(int(c) for c in np.unique(train_labels))
        ref_class = (
            reference_normal_class
            if reference_normal_class in unique_classes
            else unique_classes[0]
        )
        reference_val_normal_mask = (val_labels == ref_class)

        for cls_id in unique_classes:
            normal_train = train_emb_norm[train_labels == cls_id]
            if len(normal_train) < 3:
                continue
            y_anom = (val_labels != cls_id).astype(np.int64)
            if y_anom.sum() == 0 or (1 - y_anom).sum() == 0:
                continue

            suite = OneClassSuite(knn_k=knn_k).fit(normal_train)
            scores_map = suite.score_all(val_emb_norm)
            for det_name, scores in scores_map.items():
                auroc = float(roc_auc_score(y_anom, scores))
                ap = float(average_precision_score(y_anom, scores))
                fpr95 = compute_fpr_at_95_tpr(y_anom, scores)
                per_detector.setdefault(det_name, []).append((auroc, ap, fpr95))

            if cls_id == ref_class:
                reference_suite = suite

    if reference_suite is None:
        reference_suite = OneClassSuite(knn_k=knn_k).fit(train_emb_norm)
        reference_val_normal_mask = np.ones(len(val_labels), dtype=bool)

    metrics: List[OneClassMetric] = []
    for det_name, rows in per_detector.items():
        aurocs = np.array([r[0] for r in rows], dtype=np.float64)
        aps = np.array([r[1] for r in rows], dtype=np.float64)
        fprs = np.array([r[2] for r in rows], dtype=np.float64)
        metrics.append(
            OneClassMetric(
                backbone=backbone_key,
                detector=det_name,
                auroc=float(aurocs.mean()),
                auroc_std=float(aurocs.std(ddof=0)),
                average_precision=float(aps.mean()),
                fpr_at_95_tpr=float(fprs.mean()),
                num_tasks=len(rows),
            )
        )

    return metrics, reference_suite, reference_val_normal_mask
