"""Interactive Gradio Embedding Explorer for Project 1.

Lets you pick any validation image (or upload your own image), switch between
ConvNeXt / DINOv2 / SigLIP 2, optionally apply live corruptions (blur, noise,
low_light, crop), and inspect:
  1. Top-K nearest neighbors in cosine embedding space
  2. One-class anomaly scores & percentiles vs. the normal distribution
  3. Live cosine feature drift (clean vs. corrupted)
  4. Interactive 2D UMAP/PCA scatter plot highlighting the query & drift vector

Usage:
    python -m scripts.launch_explorer --state outputs/explorer_state.pkl
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import plotly.graph_objects as go

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BACKBONES, DEFAULT_OUTPUT_DIR
from src.corruptions import SUPPORTED_CORRUPTIONS, apply_corruption
from src.embeddings import embed_single_image, load_backbone, resolve_device
from src.viz import build_interactive_embedding_figure


class ExplorerBackend:
    """Stateless-style query engine backing the Gradio Embedding Explorer."""

    def __init__(self, state_path: Path, device_str: str = "auto") -> None:
        with open(state_path, "rb") as f:
            self.state = pickle.load(f)
        self.device = resolve_device(device_str)
        self.class_names: List[str] = self.state["class_names"]
        self.backbone_keys: List[str] = list(self.state["backbones"].keys())
        self.pretrained: bool = bool(self.state.get("pretrained", True))
        self.normal_class_name: str = str(self.state.get("reference_normal_class", "normal"))
        self._loaded_models: Dict[str, Tuple[object, object]] = {}

    def _get_model(self, backbone_key: str) -> Tuple[object, object]:
        if backbone_key not in self._loaded_models:
            model, tf, _, _ = load_backbone(
                backbone_key, pretrained=self.pretrained, device=self.device
            )
            self._loaded_models[backbone_key] = (model, tf)
        return self._loaded_models[backbone_key]

    def inspect_image(
        self,
        backbone_key: str,
        val_index: int,
        uploaded_image: Optional[Image.Image] = None,
        corruption: str = "clean",
        severity: int = 2,
        top_k: int = 6,
    ) -> Tuple[Image.Image, List[Tuple[Image.Image, str]], str, go.Figure]:
        """Run nearest-neighbor, one-class anomaly, drift, and UMAP lookup."""
        bdata = self.state["backbones"][backbone_key]
        val_emb = bdata["val_emb_norm"]
        val_labels = bdata["val_labels"]
        val_paths = bdata["val_paths"]
        val_coords = bdata["val_coords_2d"]
        projector = bdata["projector"]
        proj_method = bdata["projection_method"]
        suite = bdata["one_class_suite"]
        linear_probe = bdata.get("linear_probe")

        if uploaded_image is not None:
            clean_pil = uploaded_image.convert("RGB")
            source_desc = "Uploaded Image"
            model, tf = self._get_model(backbone_key)
            _, clean_vec = embed_single_image(model, tf, clean_pil, self.device)
            clean_coord_arr = np.asarray(projector.transform(clean_vec[None, :]), dtype=np.float32)[0]
        else:
            idx = int(np.clip(val_index, 0, len(val_paths) - 1))
            with Image.open(val_paths[idx]) as im:
                clean_pil = im.convert("RGB")
            true_cls = self.class_names[int(val_labels[idx])]
            source_desc = f"Val #{idx} (true class: `{true_cls}`, file: `{Path(val_paths[idx]).name}`)"
            clean_vec = val_emb[idx]
            clean_coord_arr = val_coords[idx]

        # Apply optional live corruption and re-embed to inspect live cosine drift
        if corruption != "clean":
            display_pil = apply_corruption(clean_pil, corruption=corruption, severity=int(severity), seed=42)
            model, tf = self._get_model(backbone_key)
            _, query_vec = embed_single_image(model, tf, display_pil, self.device)
            query_coord_arr = np.asarray(projector.transform(query_vec[None, :]), dtype=np.float32)[0]
            cosine_drift = float(1.0 - np.clip(np.dot(clean_vec, query_vec), -1.0, 1.0))
        else:
            display_pil = clean_pil
            query_vec = clean_vec
            query_coord_arr = clean_coord_arr
            cosine_drift = 0.0

        # Nearest neighbors in validation embedding gallery
        sims = val_emb @ query_vec
        k_eff = min(int(top_k), len(val_paths))
        top_idx = np.argsort(-sims)[:k_eff]
        gallery: List[Tuple[Image.Image, str]] = []
        for rank, n_idx in enumerate(top_idx, start=1):
            with Image.open(val_paths[n_idx]) as nim:
                npil = nim.convert("RGB")
            cls_name = self.class_names[int(val_labels[n_idx])]
            caption = f"#{rank} {cls_name} (cos={sims[n_idx]:.3f})"
            gallery.append((npil, caption))

        # One-class anomaly scores + percentile relative to normal training set
        raw_scores = {k: float(v[0]) for k, v in suite.score_all(query_vec[None, :]).items()}
        pcts = suite.percentile_vs_normal(raw_scores)

        # Optional linear probe prediction
        pred_line = ""
        if linear_probe is not None:
            probs = linear_probe.predict_proba(query_vec[None, :])[0]
            top_pred = int(np.argmax(probs))
            pred_line = f"- **Linear Probe Prediction:** `{self.class_names[top_pred]}` ({probs[top_pred]*100:.1f}%)\n"

        spec = BACKBONES[backbone_key]
        md_lines = [
            f"### Query Summary — {spec.display_name}",
            f"- **Source:** {source_desc}",
            f"- **Corruption:** `{corruption}` (severity {severity}) → **Cosine Drift:** `{cosine_drift:.4f}`",
        ]
        if pred_line:
            md_lines.append(pred_line.strip())
        md_lines.extend(
            [
                "",
                f"#### One-Class Anomaly Scores (Normal reference: `{self.normal_class_name}`)",
                "| Detector | Score | Percentile vs. Normal |",
                "| --- | --- | --- |",
            ]
        )
        for det_name, score_val in raw_scores.items():
            md_lines.append(f"| {det_name} | `{score_val:.3f}` | `{pcts[det_name]:.1f}%` |")

        fig = build_interactive_embedding_figure(
            coords_2d=val_coords,
            labels=val_labels,
            class_names=self.class_names,
            paths=val_paths,
            projection_method=proj_method,
            backbone_key=backbone_key,
            query_coord=(float(query_coord_arr[0]), float(query_coord_arr[1])),
            clean_query_coord=(
                (float(clean_coord_arr[0]), float(clean_coord_arr[1]))
                if corruption != "clean"
                else None
            ),
            neighbor_coords=val_coords[top_idx],
            title_suffix=f" | {corruption} (drift={cosine_drift:.3f})",
        )
        return display_pil, gallery, "\n".join(md_lines), fig


def launch_ui(state_path: Path, port: int = 7860, share: bool = False) -> None:
    try:
        import gradio as gr
    except ImportError as exc:
        raise SystemExit(
            "Gradio is not installed in this environment. Install it with:\n"
            "    pip install gradio umap-learn"
        ) from exc

    backend = ExplorerBackend(state_path=state_path)
    max_idx = len(backend.state["val_records"]) - 1

    with gr.Blocks(title="Visual Representation & One-Class Explorer") as demo:
        gr.Markdown(
            f"# Visual Representation Learning & One-Class Explorer\n"
            f"Dataset: **`{backend.state['dataset_name']}`** | "
            f"Compare **ConvNeXt**, **DINOv2**, and **SigLIP 2** embeddings, "
            f"nearest neighbors, one-class anomaly scores, and live corruption drift."
        )
        with gr.Row():
            with gr.Column(scale=1):
                backbone_dd = gr.Dropdown(
                    choices=backend.backbone_keys,
                    value=backend.backbone_keys[0],
                    label="Vision Backbone",
                )
                idx_slider = gr.Slider(
                    minimum=0,
                    maximum=max(0, max_idx),
                    step=1,
                    value=0,
                    label="Validation Image Index (ignored if image uploaded)",
                )
                upload_img = gr.Image(type="pil", label="Or Upload Custom Image (optional)")
                corr_dd = gr.Dropdown(
                    choices=list(SUPPORTED_CORRUPTIONS),
                    value="clean",
                    label="Live Corruption Simulator",
                )
                sev_slider = gr.Slider(minimum=1, maximum=3, step=1, value=2, label="Severity")
                topk_slider = gr.Slider(minimum=3, maximum=12, step=1, value=6, label="Top-K Neighbors")
                run_btn = gr.Button("Inspect Representation", variant="primary")

            with gr.Column(scale=2):
                with gr.Row():
                    query_preview = gr.Image(label="Evaluated Query Image", height=240)
                    summary_md = gr.Markdown()
                nn_gallery = gr.Gallery(
                    label="Nearest Neighbors in Cosine Space",
                    columns=3,
                    height=240,
                    object_fit="contain",
                )
                umap_plot = gr.Plot(label="2D Embedding Cluster Space")

        inputs = [backbone_dd, idx_slider, upload_img, corr_dd, sev_slider, topk_slider]
        outputs = [query_preview, nn_gallery, summary_md, umap_plot]
        run_btn.click(fn=backend.inspect_image, inputs=inputs, outputs=outputs)
        demo.load(fn=backend.inspect_image, inputs=inputs, outputs=outputs)

    demo.launch(server_port=port, share=share)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the Gradio Embedding Explorer.")
    parser.add_argument(
        "--state",
        type=Path,
        default=DEFAULT_OUTPUT_DIR / "explorer_state.pkl",
        help="Path to explorer_state.pkl generated by scripts/run_lab.py.",
    )
    parser.add_argument("--port", type=int, default=7860, help="Local server port.")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link.")
    args = parser.parse_args()
    if not args.state.exists():
        raise SystemExit(
            f"Explorer state not found at '{args.state}'. Run scripts/run_lab.py first."
        )
    launch_ui(state_path=args.state, port=args.port, share=args.share)


if __name__ == "__main__":
    main()
