"""Hard, architecture-separating benchmark suite for Project 1.

Runs three genuinely challenging benchmarks across ConvNeXt, DINOv2, and SigLIP 2
to expose each architecture's real strengths, blind spots, and fine-tuning trade-offs:
  1. FGVC-Aircraft (100 fine-grained aircraft variants) -> Exp 1 (Probing vs Fine-Tune) + Exp 3 (Robustness)
  2. DTD (47 visual texture classes)                   -> Exp 1 (CNN texture bias vs ViT) + Exp 3 (Robustness)
  3. MVTec-AD (5 industrial defect categories)         -> Exp 2 (Near-OOD One-Class Anomaly Detection)

Usage:
    python -m scripts.run_hard_benchmarks --batch-size 64 --ft-epochs 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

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
    load_mvtec_ad,
)
from src.embeddings import extract_or_load_embeddings, load_backbone, resolve_device
from src.experiments.one_class import evaluate_one_class_benchmark
from src.experiments.probing import (
    evaluate_finetuning,
    evaluate_knn,
    evaluate_linear_probe,
)
from src.experiments.robustness import evaluate_corruption_robustness
from src.viz import (
    plot_corruption_drift,
    plot_mvtec_categories,
    plot_probing_summary,
)


DEFAULT_MVTEC_CATEGORIES = ("carpet", "bottle", "cable", "transistor", "screw")


def _df_to_markdown(df: pd.DataFrame) -> str:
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


def _run_multiclass_benchmark(
    bundle: DatasetBundle,
    backbones: List[str],
    corruptions: List[str],
    severity: int,
    batch_size: int,
    ft_epochs: int,
    ft_mode: str,
    ft_lr: float,
    skip_finetune: bool,
    pretrained: bool,
    device,
    cache_dir: Path,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Exp 1 (k-NN, Linear Probe, Fine-Tune) and Exp 3 (Robustness) on a hard multiclass dataset."""
    probe_rows = []
    rob_rows = []

    print(
        f"\n================ BENCHMARK: {bundle.name} "
        f"({len(bundle.class_names)} classes | {len(bundle.train)} train / {len(bundle.val)} val) ================"
    )

    for bk in backbones:
        spec = BACKBONES[bk]
        print(f"\n--- [{bundle.name}] Backbone: {spec.display_name} ---")
        model, transform, _, _ = load_backbone(bk, pretrained=pretrained, device=device)

        train_emb = extract_or_load_embeddings(
            records=bundle.train,
            backbone_key=bk,
            split_name="train",
            split_signature=bundle.split_signature,
            cache_dir=cache_dir,
            corruption="clean",
            batch_size=batch_size,
            pretrained=pretrained,
            device=device,
            seed=seed,
            model_and_transform=(model, transform),
        )
        val_clean_emb = extract_or_load_embeddings(
            records=bundle.val,
            backbone_key=bk,
            split_name="val",
            split_signature=bundle.split_signature,
            cache_dir=cache_dir,
            corruption="clean",
            batch_size=batch_size,
            pretrained=pretrained,
            device=device,
            seed=seed,
            model_and_transform=(model, transform),
        )

        # Experiment 1: k-NN vs Linear Probe vs Fine-Tune
        knn_m, knn_clf = evaluate_knn(train_emb, val_clean_emb, k=20)
        lin_m, lin_clf = evaluate_linear_probe(train_emb, val_clean_emb, c_reg=10.0, seed=seed)
        probe_rows.extend([knn_m.to_dict(), lin_m.to_dict()])
        print(
            f"    [Exp 1] k-NN={knn_m.accuracy:.3f} | "
            f"Linear Probe={lin_m.accuracy:.3f} ({lin_m.train_seconds:.2f}s)"
        )

        if not skip_finetune:
            ft_m = evaluate_finetuning(
                backbone_key=bk,
                train_records=bundle.train,
                val_records=bundle.val,
                num_classes=len(bundle.class_names),
                epochs=ft_epochs,
                batch_size=min(32, batch_size),
                lr=ft_lr,
                ft_mode=ft_mode,
                pretrained=pretrained,
                device=device,
                seed=seed,
            )
            probe_rows.append(ft_m.to_dict())
            print(
                f"    [Exp 1] Fine-Tune ({ft_mode}, {ft_epochs}ep)={ft_m.accuracy:.3f} "
                f"({ft_m.train_seconds:.1f}s)"
            )

        # Reference one-class suite (class 0) for corruption false-alarm measurement
        _, ref_suite, ref_normal_mask = evaluate_one_class_benchmark(
            backbone_key=bk,
            train_emb_norm=train_emb.embeddings_norm,
            train_labels=train_emb.labels,
            val_emb_norm=val_clean_emb.embeddings_norm,
            val_labels=val_clean_emb.labels,
            val_is_anomaly=val_clean_emb.is_anomaly,
            task_type="multiclass",
            class_names=bundle.class_names,
            reference_normal_class=0,
            knn_k=5,
        )

        # Experiment 3: Corruptions
        for corr in corruptions:
            val_corr_emb = extract_or_load_embeddings(
                records=bundle.val,
                backbone_key=bk,
                split_name="val",
                split_signature=bundle.split_signature,
                cache_dir=cache_dir,
                corruption=corr,
                severity=severity,
                batch_size=batch_size,
                pretrained=pretrained,
                device=device,
                seed=seed,
                model_and_transform=(model, transform),
            )
            rob_m, _ = evaluate_corruption_robustness(
                backbone_key=bk,
                corruption=corr,
                severity=severity,
                clean_emb_norm=val_clean_emb.embeddings_norm,
                corrupt_emb_norm=val_corr_emb.embeddings_norm,
                val_labels=val_clean_emb.labels,
                linear_probe=lin_clf,
                knn_clf=knn_clf,
                one_class_suite=ref_suite,
                normal_mask=ref_normal_mask,
            )
            rob_rows.append(rob_m.to_dict())
            print(
                f"    [Exp 3] {corr:9s}: drift={rob_m.cosine_drift_mean:.3f} | "
                f"lin_acc={rob_m.linear_acc_corrupt:.3f} (ret={rob_m.linear_retention:.3f}) | "
                f"false_alarm={rob_m.normal_false_alarm_rate:.2f}"
            )

        del model

    return pd.DataFrame(probe_rows), pd.DataFrame(rob_rows)


def _run_mvtec_suite(
    mvtec_root: Path,
    categories: List[str],
    backbones: List[str],
    batch_size: int,
    pretrained: bool,
    device,
    cache_dir: Path,
    seed: int,
) -> pd.DataFrame:
    """Run Exp 2 (One-Class Anomaly Detection) across multiple MVTec-AD categories."""
    print(f"\n================ BENCHMARK: MVTec-AD ({', '.join(categories)}) ================")
    ensure_mvtec_categories(mvtec_root, categories)

    bundles = {cat: load_mvtec_ad(mvtec_root=mvtec_root, category=cat, seed=seed) for cat in categories}
    rows = []

    for bk in backbones:
        spec = BACKBONES[bk]
        print(f"\n--- [MVTec-AD] Backbone: {spec.display_name} ---")
        model, transform, _, _ = load_backbone(bk, pretrained=pretrained, device=device)

        for cat, bundle in bundles.items():
            train_emb = extract_or_load_embeddings(
                records=bundle.train,
                backbone_key=bk,
                split_name="train",
                split_signature=bundle.split_signature,
                cache_dir=cache_dir,
                corruption="clean",
                batch_size=batch_size,
                pretrained=pretrained,
                device=device,
                seed=seed,
                model_and_transform=(model, transform),
            )
            val_emb = extract_or_load_embeddings(
                records=bundle.val,
                backbone_key=bk,
                split_name="val",
                split_signature=bundle.split_signature,
                cache_dir=cache_dir,
                corruption="clean",
                batch_size=batch_size,
                pretrained=pretrained,
                device=device,
                seed=seed,
                model_and_transform=(model, transform),
            )
            oc_metrics, _, _ = evaluate_one_class_benchmark(
                backbone_key=bk,
                train_emb_norm=train_emb.embeddings_norm,
                train_labels=train_emb.labels,
                val_emb_norm=val_emb.embeddings_norm,
                val_labels=val_emb.labels,
                val_is_anomaly=val_emb.is_anomaly,
                task_type="one_class",
                class_names=bundle.class_names,
                knn_k=5,
            )
            for m in oc_metrics:
                row = m.to_dict()
                row["category"] = cat
                row["n_train_good"] = len(bundle.train)
                row["n_test_good"] = int((val_emb.is_anomaly == 0).sum())
                row["n_test_defect"] = int((val_emb.is_anomaly == 1).sum())
                rows.append(row)
            summary_str = " | ".join(f"{m.detector.split()[0]}={m.auroc:.3f}" for m in oc_metrics)
            print(f"    {cat:11s} ({len(bundle.train)} good -> {len(bundle.val)} test): {summary_str}")

        del model

    return pd.DataFrame(rows)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Hard Architecture-Separating Benchmarks.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR / "hard_benchmarks")
    parser.add_argument(
        "--backbones",
        nargs="+",
        choices=list(BACKBONES.keys()),
        default=list(DEFAULT_BACKBONE_KEYS),
    )
    parser.add_argument(
        "--corruptions",
        nargs="+",
        choices=["blur", "noise", "low_light", "crop"],
        default=list(DEFAULT_CORRUPTIONS),
    )
    parser.add_argument("--severity", type=int, choices=[1, 2, 3], default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--ft-epochs", type=int, default=5)
    parser.add_argument("--ft-mode", choices=["last_block", "full"], default="last_block")
    parser.add_argument("--ft-lr", type=float, default=3e-4)
    parser.add_argument("--skip-finetune", action="store_true")
    parser.add_argument("--aircraft-train-per-class", type=int, default=30)
    parser.add_argument("--aircraft-val-per-class", type=int, default=15)
    parser.add_argument(
        "--mvtec-categories",
        nargs="+",
        default=list(DEFAULT_MVTEC_CATEGORIES),
    )
    parser.add_argument("--skip-aircraft", action="store_true")
    parser.add_argument("--skip-dtd", action="store_true")
    parser.add_argument("--skip-mvtec", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> Path:
    args = parse_args(argv)
    device = resolve_device(args.device)
    pretrained = not args.no_pretrained
    out_dir = Path(args.output_dir)
    cache_dir = out_dir / "cache"
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Hard Benchmarks] Device: {device} | Backbones: {args.backbones}")

    results_payload: Dict[str, object] = {"backbones": args.backbones}
    md_sections = [
        "# Hard Architecture-Separating Benchmarks Report",
        "",
        f"- **Device:** `{device}` | **Backbones:** {', '.join(args.backbones)} (`pretrained={pretrained}`)",
        f"- **Fine-Tuning:** `{args.ft_mode}`, `{args.ft_epochs}` epochs, `lr={args.ft_lr}`",
        f"- **Corruptions:** {', '.join(args.corruptions)} (severity `{args.severity}`)",
        "",
    ]

    # 1. FGVC-Aircraft (Fine-grained 100 aircraft variants)
    if not args.skip_aircraft:
        ac_bundle = load_fgvc_aircraft(
            data_dir=args.data_dir,
            annotation_level="variant",
            max_train_per_class=args.aircraft_train_per_class or None,
            max_val_per_class=args.aircraft_val_per_class or None,
            seed=args.seed,
        )
        ac_probe_df, ac_rob_df = _run_multiclass_benchmark(
            bundle=ac_bundle,
            backbones=args.backbones,
            corruptions=args.corruptions,
            severity=args.severity,
            batch_size=args.batch_size,
            ft_epochs=args.ft_epochs,
            ft_mode=args.ft_mode,
            ft_lr=args.ft_lr,
            skip_finetune=args.skip_finetune,
            pretrained=pretrained,
            device=device,
            cache_dir=cache_dir,
            seed=args.seed,
        )
        ac_probe_df.to_csv(out_dir / "aircraft_probing.csv", index=False)
        ac_rob_df.to_csv(out_dir / "aircraft_robustness.csv", index=False)
        plot_probing_summary(ac_probe_df, fig_dir / "aircraft_probing.png")
        plot_corruption_drift(ac_rob_df, fig_dir / "aircraft_robustness.png")
        results_payload["aircraft"] = {
            "probing": ac_probe_df.to_dict(orient="records"),
            "robustness": ac_rob_df.to_dict(orient="records"),
        }
        md_sections.extend(
            [
                "## Benchmark 1 — FGVC-Aircraft (100 Fine-Grained Variants)",
                f"_Split: {len(ac_bundle.train)} train / {len(ac_bundle.val)} test_",
                "",
                "### Probing vs. Fine-Tuning",
                _df_to_markdown(ac_probe_df),
                "",
                "### Corruption Robustness",
                _df_to_markdown(ac_rob_df),
                "",
            ]
        )

    # 2. DTD (47 Describable Textures)
    if not args.skip_dtd:
        dtd_bundle = load_dtd(data_dir=args.data_dir, partition=1, seed=args.seed)
        dtd_probe_df, dtd_rob_df = _run_multiclass_benchmark(
            bundle=dtd_bundle,
            backbones=args.backbones,
            corruptions=args.corruptions,
            severity=args.severity,
            batch_size=args.batch_size,
            ft_epochs=args.ft_epochs,
            ft_mode=args.ft_mode,
            ft_lr=args.ft_lr,
            skip_finetune=args.skip_finetune,
            pretrained=pretrained,
            device=device,
            cache_dir=cache_dir,
            seed=args.seed,
        )
        dtd_probe_df.to_csv(out_dir / "dtd_probing.csv", index=False)
        dtd_rob_df.to_csv(out_dir / "dtd_robustness.csv", index=False)
        plot_probing_summary(dtd_probe_df, fig_dir / "dtd_probing.png")
        plot_corruption_drift(dtd_rob_df, fig_dir / "dtd_robustness.png")
        results_payload["dtd"] = {
            "probing": dtd_probe_df.to_dict(orient="records"),
            "robustness": dtd_rob_df.to_dict(orient="records"),
        }
        md_sections.extend(
            [
                "## Benchmark 2 — DTD (47 Surface Texture Classes)",
                f"_Split: {len(dtd_bundle.train)} train / {len(dtd_bundle.val)} test_",
                "",
                "### Probing vs. Fine-Tuning",
                _df_to_markdown(dtd_probe_df),
                "",
                "### Corruption Robustness",
                _df_to_markdown(dtd_rob_df),
                "",
            ]
        )

    # 3. MVTec-AD (Real Industrial Near-OOD One-Class Anomaly Detection)
    if not args.skip_mvtec:
        try:
            mvtec_df = _run_mvtec_suite(
                mvtec_root=args.data_dir / "mvtec_ad",
                categories=list(args.mvtec_categories),
                backbones=args.backbones,
                batch_size=args.batch_size,
                pretrained=pretrained,
                device=device,
                cache_dir=cache_dir,
                seed=args.seed,
            )
            mvtec_df.to_csv(out_dir / "mvtec_one_class.csv", index=False)
            plot_mvtec_categories(mvtec_df, fig_dir / "mvtec_categories_knn.png", detector="k-NN Density (k=5)")
            plot_mvtec_categories(
                mvtec_df,
                fig_dir / "mvtec_categories_mahal.png",
                detector="Mahalanobis (Ledoit-Wolf)",
            )

            # Mean AUROC across all MVTec categories per (backbone, detector)
            mvtec_mean_df = (
                mvtec_df.groupby(["backbone", "detector"], as_index=False)[
                    ["auroc", "average_precision", "fpr_at_95_tpr"]
                ]
                .mean()
                .round(4)
            )
            # Pivot table: Category x Backbone (using best/k-NN density & Mahalanobis)
            knn_piv = (
                mvtec_df[mvtec_df["detector"] == "k-NN Density (k=5)"]
                .pivot(index="category", columns="backbone", values="auroc")
                .reset_index()
                .round(4)
            )
            mahal_piv = (
                mvtec_df[mvtec_df["detector"] == "Mahalanobis (Ledoit-Wolf)"]
                .pivot(index="category", columns="backbone", values="auroc")
                .reset_index()
                .round(4)
            )

            results_payload["mvtec"] = {
                "per_category": mvtec_df.to_dict(orient="records"),
                "mean_by_detector": mvtec_mean_df.to_dict(orient="records"),
            }
            md_sections.extend(
                [
                    f"## Benchmark 3 — MVTec-AD Industrial One-Class Anomaly Detection ({len(args.mvtec_categories)} Categories)",
                    "",
                    "### Mean Across Categories (by Detector)",
                    _df_to_markdown(mvtec_mean_df),
                    "",
                    "### Per-Category AUROC — k-NN Density (k=5)",
                    _df_to_markdown(knn_piv),
                    "",
                    "### Per-Category AUROC — Mahalanobis (Ledoit-Wolf)",
                    _df_to_markdown(mahal_piv),
                    "",
                ]
            )
        except Exception as exc:
            print(f"[MVTec-AD] Warning: skipped due to error: {exc}")
            results_payload["mvtec_error"] = str(exc)
            md_sections.extend(
                [
                    "## Benchmark 3 — MVTec-AD",
                    f"_Skipped due to error: `{exc}`_",
                    "",
                ]
            )

    summary_md = out_dir / "hard_summary.md"
    summary_md.write_text("\n".join(md_sections), encoding="utf-8")
    (out_dir / "hard_summary.json").write_text(
        json.dumps(results_payload, indent=2), encoding="utf-8"
    )
    print(f"\n[Hard Benchmarks] Done! Summary written to: {summary_md}")
    return summary_md


if __name__ == "__main__":
    main()
