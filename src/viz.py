"""Publication-quality Matplotlib plots and interactive Plotly UMAP figures."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go


PALETTE = [
    "#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed",
    "#0891b2", "#db2777", "#65a30d", "#ea580c", "#4f46e5",
]


def plot_probing_summary(df: pd.DataFrame, out_path: Path) -> None:
    """Bar chart comparing k-NN, Linear Probe, and Fine-Tuning accuracy across backbones."""
    if df.empty:
        return
    pivot = df.pivot(index="backbone", columns="method", values="accuracy")
    ax = pivot.plot(kind="bar", figsize=(9, 4.8), width=0.72, colormap="viridis")
    ax.set_title("Experiment 1: Classification Accuracy Across Adaptation Regimes", fontsize=12, weight="bold")
    ax.set_ylabel("Validation Accuracy")
    ax.set_xlabel("Vision Backbone")
    ax.set_ylim(0.0, 1.08)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(title="Method", frameon=True)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)
    plt.xticks(rotation=0)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160)
    plt.close()


def plot_one_class_summary(df: pd.DataFrame, out_path: Path) -> None:
    """Grouped bar chart of One-Class Anomaly Detection AUROC per backbone & detector."""
    if df.empty:
        return
    pivot = df.pivot(index="backbone", columns="detector", values="auroc")
    ax = pivot.plot(kind="bar", figsize=(9.5, 4.8), width=0.72, color=["#2563eb", "#0891b2", "#7c3aed"])
    ax.set_title("Experiment 2: One-Class Anomaly Detection (AUROC, Normal-Only Fit)", fontsize=12, weight="bold")
    ax.set_ylabel("AUROC (Higher is Better)")
    ax.set_xlabel("Vision Backbone")
    ax.set_ylim(0.4, 1.08)
    ax.axhline(0.5, color="#94a3b8", linestyle=":", linewidth=1.2, label="Random (0.50)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(title="Detector", frameon=True, loc="lower right")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)
    plt.xticks(rotation=0)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160)
    plt.close()


def plot_corruption_drift(df: pd.DataFrame, out_path: Path) -> None:
    """Two-panel chart: Cosine Feature Drift and Linear Probe Accuracy Retention."""
    if df.empty:
        return
    has_acc = df["linear_retention"].notna().any()
    ncols = 2 if has_acc else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.2 * ncols, 4.6))
    if ncols == 1:
        axes = [axes]

    drift_piv = df.pivot(index="corruption", columns="backbone", values="cosine_drift_mean")
    drift_piv.plot(kind="bar", ax=axes[0], width=0.72, color=PALETTE[: len(drift_piv.columns)])
    axes[0].set_title("Cosine Feature Drift Under Corruption (Lower = More Invariant)", fontsize=11, weight="bold")
    axes[0].set_ylabel("Mean Cosine Drift  1 - cos(z_clean, z_corrupt)")
    axes[0].set_xlabel("Corruption")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].tick_params(axis="x", rotation=0)
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.2f", fontsize=8, padding=2)

    if has_acc:
        ret_piv = df.pivot(index="corruption", columns="backbone", values="linear_retention")
        ret_piv.plot(kind="bar", ax=axes[1], width=0.72, color=PALETTE[: len(ret_piv.columns)])
        axes[1].set_title("Linear Probe Accuracy Retention (Higher = More Robust)", fontsize=11, weight="bold")
        axes[1].set_ylabel("Acc(corrupt) / Acc(clean)")
        axes[1].set_xlabel("Corruption")
        axes[1].set_ylim(0.0, 1.12)
        axes[1].axhline(1.0, color="#94a3b8", linestyle=":", linewidth=1.1)
        axes[1].grid(axis="y", linestyle="--", alpha=0.4)
        axes[1].tick_params(axis="x", rotation=0)
        for container in axes[1].containers:
            axes[1].bar_label(container, fmt="%.2f", fontsize=8, padding=2)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160)
    plt.close()


def plot_embedding_drift_2d(
    clean_coords: np.ndarray,
    corrupt_coords: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str],
    backbone_key: str,
    corruption: str,
    projection_method: str,
    out_path: Path,
    max_arrows: int = 80,
) -> None:
    """Side-by-side 2D embedding cluster plot: clean vs corrupted + drift vectors."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharex=True, sharey=True)
    unique_labels = sorted(int(c) for c in np.unique(labels))

    for ax, coords, title in [
        (axes[0], clean_coords, f"{backbone_key} — Clean ({projection_method.upper()})"),
        (axes[1], corrupt_coords, f"{backbone_key} — After '{corruption}' (with drift arrows)"),
    ]:
        for lbl in unique_labels:
            mask = labels == lbl
            color = PALETTE[lbl % len(PALETTE)]
            cname = class_names[lbl] if lbl < len(class_names) else str(lbl)
            ax.scatter(
                coords[mask, 0],
                coords[mask, 1],
                s=22,
                alpha=0.78,
                color=color,
                label=cname,
                edgecolors="none",
            )
        ax.set_title(title, fontsize=11, weight="bold")
        ax.grid(True, linestyle="--", alpha=0.25)

    # Overlay subtle displacement arrows on the right panel showing clean -> corrupt movement
    step = max(1, len(clean_coords) // max_arrows)
    for i in range(0, len(clean_coords), step):
        axes[1].annotate(
            "",
            xy=(corrupt_coords[i, 0], corrupt_coords[i, 1]),
            xytext=(clean_coords[i, 0], clean_coords[i, 1]),
            arrowprops=dict(arrowstyle="->", color="#475569", alpha=0.35, lw=0.8),
        )

    if len(unique_labels) <= 15:
        handles, leg_labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            leg_labels,
            loc="lower center",
            ncol=min(5, len(leg_labels)),
            frameon=True,
            fontsize=8.5,
            bbox_to_anchor=(0.5, -0.02),
        )
        plt.tight_layout(rect=(0, 0.08, 1, 1))
    else:
        plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close()


def plot_mvtec_categories(df: pd.DataFrame, out_path: Path, detector: str = "k-NN Density (k=5)") -> None:
    """Grouped bar chart of MVTec-AD per-category AUROC across vision backbones."""
    if df.empty:
        return
    sub = df[df["detector"] == detector]
    if sub.empty:
        sub = df
    pivot = sub.pivot(index="category", columns="backbone", values="auroc")
    ax = pivot.plot(kind="bar", figsize=(10, 4.8), width=0.72, color=PALETTE[: len(pivot.columns)])
    ax.set_title(f"MVTec-AD Industrial One-Class AUROC by Category ({detector})", fontsize=12, weight="bold")
    ax.set_ylabel("Image-Level AUROC")
    ax.set_xlabel("MVTec-AD Category")
    ax.set_ylim(0.45, 1.08)
    ax.axhline(0.5, color="#94a3b8", linestyle=":", linewidth=1.1)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(title="Backbone", frameon=True, loc="lower right")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)
    plt.xticks(rotation=0)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160)
    plt.close()


def build_interactive_embedding_figure(
    coords_2d: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str],
    paths: Sequence[str],
    projection_method: str,
    backbone_key: str,
    query_coord: Optional[Tuple[float, float]] = None,
    clean_query_coord: Optional[Tuple[float, float]] = None,
    neighbor_coords: Optional[np.ndarray] = None,
    title_suffix: str = "",
) -> go.Figure:
    """Create an interactive Plotly scatter plot for the Gradio Embedding Explorer."""
    fig = go.Figure()
    unique_labels = sorted(int(c) for c in np.unique(labels))

    for lbl in unique_labels:
        mask = labels == lbl
        cname = class_names[lbl] if lbl < len(class_names) else str(lbl)
        hover = [f"Class: {cname}<br>File: {Path(paths[i]).name}" for i in np.where(mask)[0]]
        fig.add_trace(
            go.Scatter(
                x=coords_2d[mask, 0],
                y=coords_2d[mask, 1],
                mode="markers",
                name=cname,
                marker=dict(size=7, opacity=0.72, color=PALETTE[lbl % len(PALETTE)]),
                text=hover,
                hoverinfo="text",
            )
        )

    if neighbor_coords is not None and len(neighbor_coords) > 0:
        fig.add_trace(
            go.Scatter(
                x=neighbor_coords[:, 0],
                y=neighbor_coords[:, 1],
                mode="markers",
                name="Nearest Neighbors",
                marker=dict(
                    size=12,
                    color="rgba(0,0,0,0)",
                    line=dict(color="#111827", width=2.2),
                    symbol="circle",
                ),
                hoverinfo="name",
            )
        )

    if clean_query_coord is not None and query_coord is not None:
        fig.add_trace(
            go.Scatter(
                x=[clean_query_coord[0], query_coord[0]],
                y=[clean_query_coord[1], query_coord[1]],
                mode="lines+markers",
                name="Clean -> Corrupted Drift",
                line=dict(color="#ef4444", width=2.5, dash="dot"),
                marker=dict(size=[11, 15], symbol=["circle", "star"], color=["#10b981", "#ef4444"]),
            )
        )
    elif query_coord is not None:
        fig.add_trace(
            go.Scatter(
                x=[query_coord[0]],
                y=[query_coord[1]],
                mode="markers",
                name="Query Image",
                marker=dict(
                    size=16,
                    color="#ef4444",
                    symbol="star",
                    line=dict(color="#111827", width=1.5),
                ),
            )
        )

    fig.update_layout(
        title=f"{backbone_key} Embedding Space ({projection_method.upper()}){title_suffix}",
        xaxis_title=f"{projection_method.upper()}-1",
        yaxis_title=f"{projection_method.upper()}-2",
        template="plotly_white",
        height=470,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=-0.22),
    )
    return fig
