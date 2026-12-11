"""Offline end-to-end verification tests for Project 1.

Uses synthetic geometric images and random-init backbones (no internet required)
to verify every module, metric, plot, report, and Explorer backend callback.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.launch_explorer import ExplorerBackend
from scripts.run_lab import parse_args, run_pipeline
from src.corruptions import SUPPORTED_CORRUPTIONS, apply_corruption
from src.data import load_mvtec_ad, load_synthetic
from src.experiments.one_class import OneClassSuite, compute_fpr_at_95_tpr
from src.experiments.probing import WeightedCosineKNN
from src.experiments.robustness import compute_cosine_drift


def test_corruptions_preserve_shape_and_determinism() -> None:
    img = Image.fromarray(np.full((96, 128, 3), 140, dtype=np.uint8), mode="RGB")
    for corr in SUPPORTED_CORRUPTIONS:
        out1 = apply_corruption(img, corruption=corr, severity=2, seed=123)
        out2 = apply_corruption(img, corruption=corr, severity=2, seed=123)
        assert out1.size == img.size
        assert out1.mode == "RGB"
        assert np.array_equal(np.asarray(out1), np.asarray(out2))


def test_one_class_detectors_separate_outliers() -> None:
    rng = np.random.default_rng(7)
    # Normal cluster around unit vector e0; anomalies around e1
    normal_train = rng.normal(loc=0.0, scale=0.08, size=(60, 32))
    normal_train[:, 0] += 1.0
    normal_train /= np.linalg.norm(normal_train, axis=1, keepdims=True)

    normal_val = rng.normal(loc=0.0, scale=0.08, size=(20, 32))
    normal_val[:, 0] += 1.0
    normal_val /= np.linalg.norm(normal_val, axis=1, keepdims=True)

    anom_val = rng.normal(loc=0.0, scale=0.08, size=(20, 32))
    anom_val[:, 1] += 1.0
    anom_val /= np.linalg.norm(anom_val, axis=1, keepdims=True)

    suite = OneClassSuite(knn_k=5).fit(normal_train)
    val_all = np.vstack([normal_val, anom_val])
    y_true = np.array([0] * 20 + [1] * 20)

    scores_map = suite.score_all(val_all)
    for det_name, scores in scores_map.items():
        assert scores.shape == (40,)
        assert scores[20:].mean() > scores[:20].mean(), f"{det_name} failed to score anomalies higher"
        assert compute_fpr_at_95_tpr(y_true, scores) <= 0.15


def test_weighted_knn_and_cosine_drift() -> None:
    emb = np.eye(4, dtype=np.float32)
    labels = np.array([0, 1, 2, 3], dtype=np.int64)
    knn = WeightedCosineKNN(k=2, temperature=0.07).fit(emb, labels)
    preds = knn.predict(emb)
    assert np.array_equal(preds, labels)
    assert np.allclose(compute_cosine_drift(emb, emb), 0.0, atol=1e-6)


def test_mvtec_adapter_reads_folder_structure(tmp_path: Path) -> None:
    cat = tmp_path / "widget"
    for rel in ("train/good", "test/good", "test/scratch"):
        (cat / rel).mkdir(parents=True, exist_ok=True)
        for i in range(3):
            Image.new("RGB", (32, 32), color=(100 + i * 20, 80, 60)).save(cat / rel / f"{i}.png")

    bundle = load_mvtec_ad(tmp_path, category="widget")
    assert bundle.task_type == "one_class"
    assert len(bundle.train) == 3
    assert len(bundle.val) == 6
    assert sum(r.is_anomaly for r in bundle.val) == 3


def test_full_end_to_end_pipeline_and_explorer(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"

    args = parse_args(
        [
            "--dataset", "synthetic",
            "--data-dir", str(data_dir),
            "--output-dir", str(out_dir),
            "--max-train-per-class", "6",
            "--max-val-per-class", "4",
            "--backbones", "convnext", "dinov2", "siglip2",
            "--corruptions", "blur", "low_light",
            "--severity", "2",
            "--batch-size", "16",
            "--ft-epochs", "1",
            "--ft-mode", "last_block",
            "--no-pretrained",
            "--device", "cpu",
        ]
    )
    report_path = run_pipeline(args)

    assert report_path.exists()
    assert (out_dir / "results.json").exists()
    assert (out_dir / "figures" / "exp1_probing_accuracy.png").exists()
    assert (out_dir / "figures" / "exp2_one_class_auroc.png").exists()
    assert (out_dir / "figures" / "exp3_corruption_robustness.png").exists()
    assert (out_dir / "explorer_state.pkl").exists()

    results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    # 3 backbones x 3 methods (k-NN, Linear Probe, Fine-Tune) = 9 rows
    assert len(results["exp1_probing"]) == 9
    # 3 backbones x 3 detectors = 9 rows
    assert len(results["exp2_one_class"]) == 9
    # 3 backbones x 2 corruptions = 6 rows
    assert len(results["exp3_robustness"]) == 6

    # Verify ExplorerBackend query (clean + live corruption)
    backend = ExplorerBackend(state_path=out_dir / "explorer_state.pkl", device_str="cpu")
    img_clean, gallery, md_clean, fig_clean = backend.inspect_image(
        backbone_key="convnext", val_index=0, corruption="clean", top_k=4
    )
    assert isinstance(img_clean, Image.Image)
    assert len(gallery) == 4
    assert "One-Class Anomaly Scores" in md_clean
    assert len(fig_clean.data) >= 2

    img_corr, _, md_corr, fig_corr = backend.inspect_image(
        backbone_key="convnext", val_index=0, corruption="low_light", severity=2, top_k=4
    )
    assert isinstance(img_corr, Image.Image)
    assert "low_light" in md_corr
    assert len(fig_corr.data) >= 2


if __name__ == "__main__":
    import tempfile

    test_corruptions_preserve_shape_and_determinism()
    test_one_class_detectors_separate_outliers()
    test_weighted_knn_and_cosine_drift()
    with tempfile.TemporaryDirectory() as d1:
        test_mvtec_adapter_reads_folder_structure(Path(d1))
    with tempfile.TemporaryDirectory() as d2:
        test_full_end_to_end_pipeline_and_explorer(Path(d2))
    print("ALL TESTS PASSED!")
