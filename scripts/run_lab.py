"""Unified CLI runner for Project 1: Visual Representation Learning Lab.

Runs all 3 controlled experiments across ConvNeXt, DINOv2, and SigLIP 2 on the
exact same splits, saves structured metrics + figures + a Markdown summary
report, and exports an explorer state bundle for the Gradio UI.

Examples:
    # Fast CPU-friendly run on Imagenette (60 train / 30 val per class)
    python -m scripts.run_lab --dataset imagenette --max-train-per-class 60 --max-val-per-class 30 --skip-finetune

    # Full GPU run including last-block fine-tuning
    python -m scripts.run_lab --dataset imagenette --max-train-per-class 200 --max-val-per-class 100 --ft-epochs 3

    # Industrial one-class anomaly detection on MVTec-AD
    python -m scripts.run_lab --dataset mvtec --mvtec-root data/mvtec_ad --mvtec-category bottle

    # Instant offline dry-run on synthetic geometric shapes (no internet needed)
    python -m scripts.run_lab --dataset synthetic --no-pretrained --skip-finetune
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# Allow running either via `python -m scripts.run_lab` or `python scripts/run_lab.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BACKBONES,
    DEFAULT_BACKBONE_KEYS,
    DEFAULT_CORRUPTIONS,
    DEFAULT_DATA_DIR,
    DEFAULT_OUTPUT_DIR,
)
from src.data import (
    DatasetBundle,
    ensure_mvtec_categories,
    load_dtd,
    load_fgvc_aircraft,
    load_imagenette,
    load_mvtec_ad,
    load_synthetic,
)
from src.embeddings import extract_or_load_embeddings, load_backbone, resolve_device
from src.experiments.one_class import OneClassMetric, evaluate_one_class_benchmark
from src.experiments.probing import (
    ProbeMetric,
    evaluate_finetuning,
    evaluate_knn,
    evaluate_linear_probe,
)
from src.experiments.robustness import (
    RobustnessMetric,
    evaluate_corruption_robustness,
    fit_2d_projection,
)
from src.viz import (
    plot_corruption_drift,
    plot_embedding_drift_2d,
    plot_one_class_summary,
    plot_probing_summary,
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Visual Representation Learning & One-Class Robustness Lab."
    )
    parser.add_argument(
        "--dataset",
        choices=["imagenette", "aircraft", "dtd", "mvtec", "synthetic"],
        default="imagenette",
        help="Dataset to evaluate (default: imagenette).",
    )
    parser.add_argument(
        "--aircraft-level",
        choices=["variant", "family", "manufacturer"],
        default="variant",
        help="FGVC-Aircraft granularity (100 variants / 70 families / 30 manufacturers).",
    )
    parser.add_argument(
        "--auto-download-mvtec",
        action="store_true",
        help="Automatically download MVTec-AD category from Hugging Face if missing.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Root directory for downloaded/generated datasets.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for metrics, figures, report, and explorer cache.",
    )
    parser.add_argument(
        "--imagenette-size",
        choices=["160px", "320px", "full"],
        default="160px",
        help="Imagenette archive resolution (160px is ~94MB and fast to download).",
    )
    parser.add_argument(
        "--max-train-per-class",
        type=int,
        default=60,
        help="Stratified train cap per class for Imagenette/synthetic (0 = all).",
    )
    parser.add_argument(
        "--max-val-per-class",
        type=int,
        default=30,
        help="Stratified val cap per class for Imagenette/synthetic (0 = all).",
    )
    parser.add_argument(
        "--mvtec-root",
        type=Path,
        default=DEFAULT_DATA_DIR / "mvtec_ad",
        help="Path to MVTec-AD root folder containing category subfolders.",
    )
    parser.add_argument(
        "--mvtec-category",
        type=str,
        default="bottle",
        help="MVTec-AD category name (e.g. bottle, cable, hazelnut, screw).",
    )
    parser.add_argument(
        "--backbones",
        nargs="+",
        choices=list(BACKBONES.keys()),
        default=list(DEFAULT_BACKBONE_KEYS),
        help="Which vision backbones to compare.",
    )
    parser.add_argument(
        "--corruptions",
        nargs="+",
        choices=["blur", "noise", "low_light", "crop"],
        default=list(DEFAULT_CORRUPTIONS),
        help="Corruptions to apply in Experiment 3.",
    )
    parser.add_argument(
        "--severity",
        type=int,
        choices=[1, 2, 3],
        default=2,
        help="Corruption severity level (1=mild, 2=moderate, 3=severe).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for frozen embedding extraction.",
    )
    parser.add_argument(
        "--knn-k",
        type=int,
        default=20,
        help="Number of neighbors for Experiment 1 weighted k-NN.",
    )
    parser.add_argument(
        "--normal-class-idx",
        type=int,
        default=0,
        help="Reference normal class index for Explorer & corruption alarm shift (multiclass datasets).",
    )
    parser.add_argument(
        "--skip-finetune",
        action="store_true",
        help="Skip Experiment 1 fine-tuning (recommended for quick CPU runs).",
    )
    parser.add_argument(
        "--ft-epochs",
        type=int,
        default=3,
        help="Epochs for Experiment 1 fine-tuning.",
    )
    parser.add_argument(
        "--ft-mode",
        choices=["last_block", "full"],
        default="last_block",
        help="Fine-tuning scope: last transformer block/stage + head or full model.",
    )
    parser.add_argument(
        "--ft-lr",
        type=float,
        default=1e-4,
        help="Learning rate for AdamW fine-tuning.",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Use random-init weights (for offline testing without downloading checkpoints).",
    )
    parser.add_argument(
        "--force-recompute",
        action="store_true",
        help="Ignore cached .npz embeddings and re-extract from scratch.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="PyTorch device: 'auto', 'cuda', 'mps', or 'cpu'.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Global random seed for splits, corruptions, and projections.",
    )
    return parser.parse_args(argv)


def load_dataset_bundle(args: argparse.Namespace) -> DatasetBundle:
    max_tr = args.max_train_per_class if args.max_train_per_class > 0 else None
    max_va = args.max_val_per_class if args.max_val_per_class > 0 else None

    if args.dataset == "imagenette":
        return load_imagenette(
            data_dir=args.data_dir,
            size=args.imagenette_size,
            max_train_per_class=max_tr,
            max_val_per_class=max_va,
            seed=args.seed,
        )
    if args.dataset == "aircraft":
        return load_fgvc_aircraft(
            data_dir=args.data_dir,
            annotation_level=args.aircraft_level,
            max_train_per_class=max_tr,
            max_val_per_class=max_va,
            seed=args.seed,
        )
    if args.dataset == "dtd":
        return load_dtd(
            data_dir=args.data_dir,
            max_train_per_class=max_tr,
            max_val_per_class=max_va,
            seed=args.seed,
        )
    if args.dataset == "mvtec":
        if args.auto_download_mvtec:
            ensure_mvtec_categories(args.mvtec_root, [args.mvtec_category])
        return load_mvtec_ad(
            mvtec_root=args.mvtec_root,
            category=args.mvtec_category,
            seed=args.seed,
        )
    return load_synthetic(
        data_dir=args.data_dir,
        train_per_class=max_tr or 24,
        val_per_class=max_va or 12,
        seed=args.seed,
    )


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Format a DataFrame as a clean GitHub-flavored Markdown table without tabulate."""
    if df.empty:
        return "_No results recorded._"
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for _, row in df.iterrows():
        vals = ["-" if pd.isna(row[c]) else str(row[c]) for c in cols]
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep] + rows)


def write_markdown_report(
    out_path: Path,
    bundle: DatasetBundle,
    args: argparse.Namespace,
    probe_df: pd.DataFrame,
    oc_df: pd.DataFrame,
    rob_df: pd.DataFrame,
    projection_methods: Dict[str, str],
) -> None:
    lines = [
        f"# Visual Representation Learning Lab Report — `{bundle.name}`",
        "",
        f"- **Task Type:** `{bundle.task_type}` ({len(bundle.class_names)} classes)",
        f"- **Splits:** {len(bundle.train)} train / {len(bundle.val)} val (`sig={bundle.split_signature}`)",
        f"- **Backbones:** {', '.join(args.backbones)} (`pretrained={not args.no_pretrained}`)",
        f"- **Corruptions (severity={args.severity}):** {', '.join(args.corruptions)}",
        f"- **2D Projections:** {', '.join(f'{k}={v.upper()}' for k, v in projection_methods.items())}",
        "",
        "## Experiment 1 — Linear Probe vs. Weighted k-NN vs. Fine-Tuning",
        "",
        _df_to_markdown(probe_df),
        "",
        "## Experiment 2 — One-Class Anomaly Detection (Normal-Only Fit)",
        "",
        _df_to_markdown(oc_df),
        "",
        "## Experiment 3 — Corruption Robustness & Feature Drift",
        "",
        _df_to_markdown(rob_df),
        "",
        "## Key VLA & Representation Takeaways to Inspect",
        "",
        "1. **k-NN vs. Linear Probe gap:** A tiny gap means raw cosine geometry is already linearly separable (classic DINOv2 / SigLIP strength).",
        "2. **One-Class AUROC (Mahalanobis vs. k-NN density):** Measures whether normal concepts form a tight manifold without seeing anomalies during training.",
        "3. **Cosine drift under low-light/blur/crop:** Directly predicts how fragile a frozen VLA vision encoder (like SigLIP in SmolVLA or DINOv2+SigLIP in OpenVLA) will be under harsh camera conditions.",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_pipeline(args: argparse.Namespace) -> Path:
    device = resolve_device(args.device)
    pretrained = not args.no_pretrained
    output_dir = Path(args.output_dir)
    cache_dir = output_dir / "cache"
    fig_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Lab] Device: {device} | Pretrained: {pretrained}")
    bundle = load_dataset_bundle(args)
    print(
        f"[Lab] Dataset '{bundle.name}' ({bundle.task_type}): "
        f"{len(bundle.train)} train / {len(bundle.val)} val | classes={bundle.class_names}"
    )

    probe_rows: List[ProbeMetric] = []
    oc_rows: List[OneClassMetric] = []
    rob_rows: List[RobustnessMetric] = []
    projection_methods: Dict[str, str] = {}

    # Saved state for the interactive Gradio Embedding Explorer
    explorer_state: Dict[str, object] = {
        "dataset_name": bundle.name,
        "task_type": bundle.task_type,
        "class_names": bundle.class_names,
        "reference_normal_class": (
            "good"
            if bundle.task_type == "one_class"
            else bundle.class_names[args.normal_class_idx % len(bundle.class_names)]
        ),
        "pretrained": pretrained,
        "val_records": bundle.val,
        "train_records": bundle.train,
        "backbones": {},
    }

    for bk in args.backbones:
        spec = BACKBONES[bk]
        print(f"\n=== Backbone: {spec.display_name} ({spec.timm_name}) ===")
        model, transform, _, feat_dim = load_backbone(bk, pretrained=pretrained, device=device)
        print(f"    Feature dim: {feat_dim}")

        # 1. Extract frozen train & clean val embeddings
        train_emb = extract_or_load_embeddings(
            records=bundle.train,
            backbone_key=bk,
            split_name="train",
            split_signature=bundle.split_signature,
            cache_dir=cache_dir,
            corruption="clean",
            batch_size=args.batch_size,
            pretrained=pretrained,
            device=device,
            seed=args.seed,
            force_recompute=args.force_recompute,
            model_and_transform=(model, transform),
        )
        val_clean_emb = extract_or_load_embeddings(
            records=bundle.val,
            backbone_key=bk,
            split_name="val",
            split_signature=bundle.split_signature,
            cache_dir=cache_dir,
            corruption="clean",
            batch_size=args.batch_size,
            pretrained=pretrained,
            device=device,
            seed=args.seed,
            force_recompute=args.force_recompute,
            model_and_transform=(model, transform),
        )
        print(
            f"    Extracted train ({train_emb.images_per_sec:.1f} img/s) "
            f"& clean val ({val_clean_emb.images_per_sec:.1f} img/s)"
        )

        # 2. Experiment 1: Probing & Fine-Tuning (multiclass datasets only)
        knn_clf = None
        linear_clf = None
        if bundle.task_type == "multiclass" and len(np.unique(train_emb.labels)) >= 2:
            knn_metric, knn_clf = evaluate_knn(train_emb, val_clean_emb, k=args.knn_k)
            lin_metric, linear_clf = evaluate_linear_probe(
                train_emb, val_clean_emb, seed=args.seed
            )
            probe_rows.extend([knn_metric, lin_metric])
            print(
                f"    [Exp 1] k-NN acc={knn_metric.accuracy:.3f} | "
                f"Linear Probe acc={lin_metric.accuracy:.3f} ({lin_metric.train_seconds:.2f}s)"
            )
            if not args.skip_finetune:
                ft_metric = evaluate_finetuning(
                    backbone_key=bk,
                    train_records=bundle.train,
                    val_records=bundle.val,
                    num_classes=len(bundle.class_names),
                    epochs=args.ft_epochs,
                    lr=args.ft_lr,
                    ft_mode=args.ft_mode,
                    pretrained=pretrained,
                    device=device,
                    seed=args.seed,
                )
                probe_rows.append(ft_metric)
                print(
                    f"    [Exp 1] Fine-Tune ({args.ft_mode}) acc={ft_metric.accuracy:.3f} "
                    f"({ft_metric.train_seconds:.1f}s, {ft_metric.trainable_params:,} params)"
                )

        # 3. Experiment 2: One-Class Anomaly Detection
        oc_metrics, ref_suite, ref_normal_mask = evaluate_one_class_benchmark(
            backbone_key=bk,
            train_emb_norm=train_emb.embeddings_norm,
            train_labels=train_emb.labels,
            val_emb_norm=val_clean_emb.embeddings_norm,
            val_labels=val_clean_emb.labels,
            val_is_anomaly=val_clean_emb.is_anomaly,
            task_type=bundle.task_type,
            class_names=bundle.class_names,
            reference_normal_class=args.normal_class_idx,
            knn_k=5,
        )
        oc_rows.extend(oc_metrics)
        for m in oc_metrics:
            print(
                f"    [Exp 2] {m.detector}: AUROC={m.auroc:.3f} +/- {m.auroc_std:.3f} | "
                f"AP={m.average_precision:.3f} | FPR@95={m.fpr_at_95_tpr:.3f}"
            )

        # 4. Experiment 3: Corruption Robustness & 2D Embedding Visualization
        proj_2d = fit_2d_projection(val_clean_emb.embeddings_norm, seed=args.seed)
        projection_methods[bk] = proj_2d.method

        for corr in args.corruptions:
            val_corr_emb = extract_or_load_embeddings(
                records=bundle.val,
                backbone_key=bk,
                split_name="val",
                split_signature=bundle.split_signature,
                cache_dir=cache_dir,
                corruption=corr,
                severity=args.severity,
                batch_size=args.batch_size,
                pretrained=pretrained,
                device=device,
                seed=args.seed,
                force_recompute=args.force_recompute,
                model_and_transform=(model, transform),
            )
            rob_metric, _ = evaluate_corruption_robustness(
                backbone_key=bk,
                corruption=corr,
                severity=args.severity,
                clean_emb_norm=val_clean_emb.embeddings_norm,
                corrupt_emb_norm=val_corr_emb.embeddings_norm,
                val_labels=val_clean_emb.labels,
                linear_probe=linear_clf,
                knn_clf=knn_clf,
                one_class_suite=ref_suite,
                normal_mask=ref_normal_mask,
            )
            rob_rows.append(rob_metric)
            print(
                f"    [Exp 3] {corr:9s}: drift={rob_metric.cosine_drift_mean:.3f} | "
                f"lin_ret={rob_metric.linear_retention if rob_metric.linear_retention is not None else 'n/a'} | "
                f"false_alarm={rob_metric.normal_false_alarm_rate:.2f}"
            )

            corrupt_coords = proj_2d.transform(val_corr_emb.embeddings_norm)
            plot_embedding_drift_2d(
                clean_coords=proj_2d.clean_coords,
                corrupt_coords=corrupt_coords,
                labels=val_clean_emb.labels,
                class_names=bundle.class_names,
                backbone_key=bk,
                corruption=corr,
                projection_method=proj_2d.method,
                out_path=fig_dir / f"embedding_drift_{bk}_{corr}.png",
            )

        # Save explorer artifacts for this backbone
        explorer_state["backbones"][bk] = {
            "train_emb_norm": train_emb.embeddings_norm,
            "train_labels": train_emb.labels,
            "train_paths": train_emb.paths,
            "val_emb_norm": val_clean_emb.embeddings_norm,
            "val_labels": val_clean_emb.labels,
            "val_paths": val_clean_emb.paths,
            "val_coords_2d": proj_2d.clean_coords,
            "projection_method": proj_2d.method,
            "projector": proj_2d.projector,
            "one_class_suite": ref_suite,
            "linear_probe": linear_clf,
        }

        # Free backbone memory before loading the next model
        del model

    # Save structured tables, JSON, plots, Markdown report, and Explorer state
    probe_df = pd.DataFrame([m.to_dict() for m in probe_rows])
    oc_df = pd.DataFrame([m.to_dict() for m in oc_rows])
    rob_df = pd.DataFrame([m.to_dict() for m in rob_rows])

    probe_df.to_csv(output_dir / "exp1_probing.csv", index=False)
    oc_df.to_csv(output_dir / "exp2_one_class.csv", index=False)
    rob_df.to_csv(output_dir / "exp3_robustness.csv", index=False)

    summary_json = {
        "dataset": bundle.name,
        "task_type": bundle.task_type,
        "exp1_probing": [m.to_dict() for m in probe_rows],
        "exp2_one_class": [m.to_dict() for m in oc_rows],
        "exp3_robustness": [m.to_dict() for m in rob_rows],
    }
    (output_dir / "results.json").write_text(
        json.dumps(summary_json, indent=2), encoding="utf-8"
    )

    plot_probing_summary(probe_df, fig_dir / "exp1_probing_accuracy.png")
    plot_one_class_summary(oc_df, fig_dir / "exp2_one_class_auroc.png")
    plot_corruption_drift(rob_df, fig_dir / "exp3_corruption_robustness.png")

    report_path = output_dir / "report.md"
    write_markdown_report(
        out_path=report_path,
        bundle=bundle,
        args=args,
        probe_df=probe_df,
        oc_df=oc_df,
        rob_df=rob_df,
        projection_methods=projection_methods,
    )

    explorer_path = output_dir / "explorer_state.pkl"
    with open(explorer_path, "wb") as f:
        pickle.dump(explorer_state, f)

    print(f"\n[Lab] Done! Report saved to: {report_path}")
    print(f"[Lab] Figures saved to:      {fig_dir}")
    print(f"[Lab] Explorer bundle:       {explorer_path}")
    return report_path


if __name__ == "__main__":
    run_pipeline(parse_args())
