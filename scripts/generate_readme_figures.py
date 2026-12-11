"""Generate clean, publication-quality README figures from verified Colab GPU results.

All values in this script are transcribed verbatim from:
  - Imagenette (10 classes, 2000 train / 1000 val) run on Colab Tesla T4 GPU
  - FGVC-Aircraft (100 variants), DTD (47 textures), and MVTec-AD (5 categories)
    run on Colab NVIDIA L4 GPU

Usage:
    python -m scripts.generate_readme_figures
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = PROJECT_ROOT / "assets" / "figures"

COLORS = {
    "convnext": "#2563eb",  # Royal blue
    "dinov2": "#16a34a",    # Emerald green
    "siglip2": "#ea580c",   # Warm orange
}
LABELS = {
    "convnext": "ConvNeXt-Tiny (CNN)",
    "dinov2": "DINOv2-Small+Reg (SSL ViT)",
    "siglip2": "SigLIP 2-Base (Contrastive ViT)",
}

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def _add_bar_labels(ax, bars, fmt: str = "%.1f%%", pad: float = 2.5) -> None:
    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            fmt % h,
            xy=(bar.get_x() + bar.get_width() / 2.0, h),
            xytext=(0, pad),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="semibold",
            color="#1e293b",
        )


def make_aircraft_probing_and_corruption() -> None:
    """Two-panel chart for FGVC-Aircraft (100 variants)."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))

    # Left: k-NN vs Linear Probe vs Fine-Tune
    ax = axes[0]
    methods = ["k-NN\n(0 params, 0.07s)", "Linear Probe\n(~11s)", "Fine-Tune last_block\n(5 ep, ~219s)"]
    data = {
        "convnext": [34.2, 53.3, 57.3],
        "dinov2": [43.5, 66.8, 62.7],
        "siglip2": [53.7, 64.1, 64.7],
    }
    x = np.arange(len(methods))
    w = 0.25
    for i, bk in enumerate(["convnext", "dinov2", "siglip2"]):
        bars = ax.bar(x + (i - 1) * w, data[bk], width=w, color=COLORS[bk], label=LABELS[bk])
        _add_bar_labels(ax, bars, fmt="%.1f%%")
    ax.set_title("FGVC-Aircraft (100 Variants): Adaptation Regimes")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylim(0, 79)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8.5, loc="upper left")

    # Right: Corruption Robustness (Linear Probe Accuracy under corruptions)
    ax = axes[1]
    conds = ["Clean", "Blur (s=2)", "Noise (s=2)", "Low-Light (s=2)", "Crop (s=2)"]
    corr_acc = {
        "convnext": [53.3, 41.5, 38.5, 50.3, 40.9],
        "dinov2": [66.8, 65.3, 62.7, 63.4, 49.4],
        "siglip2": [64.1, 53.9, 60.3, 62.4, 48.7],
    }
    x2 = np.arange(len(conds))
    for i, bk in enumerate(["convnext", "dinov2", "siglip2"]):
        bars = ax.bar(x2 + (i - 1) * w, corr_acc[bk], width=w, color=COLORS[bk], label=LABELS[bk])
        _add_bar_labels(ax, bars, fmt="%.1f", pad=2)
    ax.set_title("FGVC-Aircraft: Linear Probe Accuracy Under Corruptions")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_xticks(x2)
    ax.set_xticklabels(conds, fontsize=9)
    ax.set_ylim(0, 79)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "aircraft_benchmark.png", dpi=170, bbox_inches="tight")
    plt.close()


def make_dtd_probing_and_flip() -> None:
    """Two-panel chart for DTD (47 textures): Clean Probing vs. Corruption Leaderboard Flip."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))

    # Left: Adaptation regimes
    ax = axes[0]
    methods = ["k-NN\n(0 params)", "Linear Probe\n(~11s)", "Fine-Tune last_block\n(5 ep, ~124s)"]
    data = {
        "convnext": [75.3, 78.5, 80.7],
        "dinov2": [79.6, 79.2, 81.8],
        "siglip2": [79.8, 84.2, 85.4],
    }
    x = np.arange(len(methods))
    w = 0.25
    for i, bk in enumerate(["convnext", "dinov2", "siglip2"]):
        bars = ax.bar(x + (i - 1) * w, data[bk], width=w, color=COLORS[bk], label=LABELS[bk])
        _add_bar_labels(ax, bars, fmt="%.1f%%")
    ax.set_title("DTD (47 Textures): Clean Adaptation Regimes")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylim(55, 94)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8.5, loc="upper left")

    # Right: Clean vs Corrupted Linear Probe (Leaderboard Flip under Blur & Noise)
    ax = axes[1]
    conds = ["Clean", "Blur (s=2)", "Noise (s=2)", "Low-Light (s=2)", "Crop (s=2)"]
    corr_acc = {
        "convnext": [78.5, 65.9, 72.7, 74.7, 76.3],
        "dinov2": [79.2, 75.6, 77.1, 77.9, 79.0],
        "siglip2": [84.2, 68.4, 71.4, 79.9, 81.3],
    }
    x2 = np.arange(len(conds))
    for i, bk in enumerate(["convnext", "dinov2", "siglip2"]):
        bars = ax.bar(x2 + (i - 1) * w, corr_acc[bk], width=w, color=COLORS[bk], label=LABELS[bk])
        _add_bar_labels(ax, bars, fmt="%.1f", pad=2)
    ax.set_title("DTD: DINOv2 Overtakes SigLIP 2 Under Blur & Noise")
    ax.set_ylabel("Linear Probe Accuracy (%)")
    ax.set_xticks(x2)
    ax.set_xticklabels(conds, fontsize=9)
    ax.set_ylim(55, 94)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "dtd_benchmark.png", dpi=170, bbox_inches="tight")
    plt.close()


def make_mvtec_benchmark() -> None:
    """Two-panel chart for MVTec-AD: Per-category AUROC + Detector comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: Per-category Mahalanobis AUROC
    ax = axes[0]
    cats = ["bottle\n(glass)", "carpet\n(texture)", "cable\n(layout)", "transistor\n(structure)", "screw\n(360° rot.)"]
    mahal = {
        "convnext": [0.999, 0.992, 0.911, 0.943, 0.772],
        "dinov2": [1.000, 0.982, 0.939, 0.939, 0.791],
        "siglip2": [0.995, 1.000, 0.860, 0.873, 0.891],
    }
    x = np.arange(len(cats))
    w = 0.25
    for i, bk in enumerate(["convnext", "dinov2", "siglip2"]):
        bars = ax.bar(x + (i - 1) * w, mahal[bk], width=w, color=COLORS[bk], label=LABELS[bk])
        _add_bar_labels(ax, bars, fmt="%.2f", pad=2)
    ax.set_title("MVTec-AD Per-Category AUROC (Mahalanobis Ledoit-Wolf)")
    ax.set_ylabel("Image-Level AUROC (Normal-Only Fit)")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9)
    ax.set_ylim(0.65, 1.08)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8.3, loc="lower left")

    # Right: Mean AUROC across all 5 categories by One-Class Detector
    ax = axes[1]
    dets = ["Mahalanobis\n(Ledoit-Wolf)", "k-NN Density\n(k=5)", "One-Class SVM\n(RBF)"]
    det_scores = {
        "convnext": [0.9237, 0.8998, 0.8284],
        "dinov2": [0.9302, 0.9025, 0.8427],
        "siglip2": [0.9237, 0.8861, 0.8447],
    }
    x2 = np.arange(len(dets))
    for i, bk in enumerate(["convnext", "dinov2", "siglip2"]):
        bars = ax.bar(x2 + (i - 1) * w, det_scores[bk], width=w, color=COLORS[bk], label=LABELS[bk])
        _add_bar_labels(ax, bars, fmt="%.3f", pad=2)
    ax.set_title("MVTec-AD Mean AUROC by Detector (5 Categories)")
    ax.set_ylabel("Mean AUROC")
    ax.set_xticks(x2)
    ax.set_xticklabels(dets, fontsize=9)
    ax.set_ylim(0.75, 0.98)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "mvtec_benchmark.png", dpi=170, bbox_inches="tight")
    plt.close()


def make_anisotropy_paradox() -> None:
    """Two-panel chart illustrating the SigLIP 2 Narrow-Cone Anisotropy Paradox on Imagenette."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))
    corrs = ["Blur", "Noise", "Crop", "Low-Light"]
    x = np.arange(len(corrs))
    w = 0.25

    # Left: Mean Cosine Feature Drift (lower looks better)
    ax = axes[0]
    drift = {
        "convnext": [0.555, 0.255, 0.208, 0.092],
        "dinov2": [0.426, 0.212, 0.156, 0.070],
        "siglip2": [0.241, 0.179, 0.117, 0.069],
    }
    for i, bk in enumerate(["convnext", "dinov2", "siglip2"]):
        bars = ax.bar(x + (i - 1) * w, drift[bk], width=w, color=COLORS[bk], label=LABELS[bk])
        _add_bar_labels(ax, bars, fmt="%.2f", pad=2)
    ax.set_title("Imagenette: Raw Cosine Feature Drift (Looks Best for SigLIP 2)")
    ax.set_ylabel("Mean Cosine Drift  1 - cos(z_clean, z_corrupt)")
    ax.set_xticks(x)
    ax.set_xticklabels(corrs)
    ax.set_ylim(0, 0.66)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8.5, loc="upper right")

    # Right: Normal False-Alarm Rate (%) under Mahalanobis (exposes anisotropy!)
    ax = axes[1]
    far = {
        "convnext": [55.0, 18.0, 9.0, 9.0],
        "dinov2": [55.0, 23.0, 11.0, 8.0],
        "siglip2": [100.0, 77.0, 35.0, 28.0],
    }
    for i, bk in enumerate(["convnext", "dinov2", "siglip2"]):
        bars = ax.bar(x + (i - 1) * w, far[bk], width=w, color=COLORS[bk], label=LABELS[bk])
        _add_bar_labels(ax, bars, fmt="%.0f%%", pad=2)
    ax.set_title("Imagenette: Normal False-Alarm Rate (Exposes SigLIP 2 Narrow Cone)")
    ax.set_ylabel("Normal Images Triggering OOD Alarm (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(corrs)
    ax.set_ylim(0, 116)
    ax.axhline(5.0, color="#64748b", linestyle=":", linewidth=1.2, label="Clean 5% baseline")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8.3, loc="upper right")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "imagenette_anisotropy_paradox.png", dpi=170, bbox_inches="tight")
    plt.close()


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_anisotropy_paradox()
    make_aircraft_probing_and_corruption()
    make_dtd_probing_and_flip()
    make_mvtec_benchmark()
    print(f"Generated 4 README figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
