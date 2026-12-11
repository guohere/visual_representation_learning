# Visual Representation Learning & One-Class Robustness Lab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/guohere/visual_representation_learning/blob/master/colab_runner.ipynb)

A clean, modular, scientifically controlled PyTorch + `timm` + `scikit-learn` lab comparing **three fundamentally different vision backbones** on identical splits:

| Key | Model (`timm`) | Paradigm | Why It Matters for VLAs |
| --- | --- | --- | --- |
| `convnext` | `convnext_tiny.fb_in22k_ft_in1k` | Supervised CNN | Local inductive bias, hierarchical receptive fields (strong texture/edge baseline) |
| `dinov2` | `vit_small_patch14_reg4_dinov2.lvd142m` | Self-Supervised ViT (+ registers) | Dense object geometry & part layout; concatenated with SigLIP in **OpenVLA** |
| `siglip2` | `vit_base_patch16_siglip_224.v2_webli` | Image-Text Contrastive ViT | Semantic language-aligned concepts; core encoder family in **PaliGemma / SmolVLA / pi0** |

---

## Controlled Experiments Included

1. **Experiment 1 — Linear Probe vs. Weighted k-NN vs. Fine-Tuning (`src/experiments/probing.py`)**
   - Evaluates **Temperature-Weighted Cosine k-NN** (0 trainable params, DINOv2 eval protocol), **L2-Regularized Multinomial Linear Probe**, and **PyTorch Fine-Tuning** (`last_block` or `full` with AdamW + cosine schedule) on identical splits.
   - Tracks accuracy, macro-F1, trainable parameter count, and wall-clock training time.

2. **Experiment 2 — One-Class Anomaly Detection (`src/experiments/one_class.py`)**
   - Fits three one-class detectors **strictly on normal training embeddings** (zero anomalies seen during training):
     - **Mahalanobis Distance** with analytical **Ledoit-Wolf covariance shrinkage** (prevents singular precision matrices when $D \approx N$)
     - **One-Class SVM** (RBF kernel)
     - **k-NN Cosine Density** (image-level PatchCore intuition)
   - Evaluates **AUROC**, **Average Precision (AP)**, and **FPR@95%TPR** on unseen anomalies (supports both **MVTec-AD** industrial folders and **leave-one-class-in** semantic OOD on **Imagenette**).

3. **Experiment 3 — Corruption Robustness & Embedding Visualization (`src/experiments/robustness.py`)**
   - Applies deterministic corruptions (`blur`, `noise`, `low_light`, `crop`) at configurable severity (`1–3`).
   - Measures **Cosine Feature Drift** ($1 - \cos(z_{\text{clean}}, z_{\text{corrupt}})$), **Accuracy Retention**, and **One-Class False-Alarm Shift** on normal images.
   - Fits a shared 2D **UMAP** projection on clean embeddings (automatically falling back to PCA if `umap-learn` is not installed) and transforms corrupted embeddings into the same coordinate frame to plot cluster drift arrows.

4. **Interactive Gradio Embedding Explorer (`scripts/launch_explorer.py`)**
   - Inspect any validation image or upload your own image, toggle between `convnext` / `dinov2` / `siglip2`, apply live corruptions, and view top-K nearest neighbors, one-class anomaly percentiles, live cosine drift, and an interactive Plotly UMAP scatter plot.

---

## Setup

```bash
pip install -r requirements.txt
```

*(Note: `torch`, `torchvision`, `timm`, `scikit-learn`, `matplotlib`, and `plotly` are sufficient to run the full lab with PCA fallback; install `umap-learn` and `gradio` for UMAP projections and the interactive web explorer.)*

---

## Quickstart Commands

### 1. Fast CPU-Friendly Run on Imagenette
Downloads `imagenette2-160` (~94 MB), caches frozen embeddings to `outputs/cache/`, and runs all 3 experiments across ConvNeXt, DINOv2, and SigLIP 2:

```bash
python -m scripts.run_lab \
  --dataset imagenette \
  --max-train-per-class 60 \
  --max-val-per-class 30 \
  --skip-finetune
```

### 2. Full Run with Fine-Tuning (Recommended on GPU / Colab)
```bash
python -m scripts.run_lab \
  --dataset imagenette \
  --max-train-per-class 200 \
  --max-val-per-class 100 \
  --ft-mode last_block \
  --ft-epochs 3
```

### 3. Industrial Anomaly Detection on MVTec-AD (or Custom Folder)
Organize your dataset as `<mvtec_root>/<category>/train/good/*` and `<mvtec_root>/<category>/test/{good,<defect_name>}/*`:

```bash
python -m scripts.run_lab \
  --dataset mvtec \
  --mvtec-root data/mvtec_ad \
  --mvtec-category bottle
```

### 4. Instant Offline Dry-Run (No Downloads Required)
```bash
python -m scripts.run_lab \
  --dataset synthetic \
  --max-train-per-class 16 \
  --max-val-per-class 8 \
  --no-pretrained \
  --ft-epochs 1
```

### 5. Launch the Interactive Gradio Embedding Explorer
```bash
python -m scripts.launch_explorer --state outputs/explorer_state.pkl
```

---

## Project Layout

```text
visual_representation_learning/
├── README.md
├── requirements.txt
├── src/
│   ├── config.py                # Backbone registry (ConvNeXt, DINOv2, SigLIP 2)
│   ├── data.py                  # Imagenette, MVTec-AD, & synthetic dataset loaders
│   ├── corruptions.py           # Blur, noise, low-light, and crop corruptions
│   ├── embeddings.py            # timm backbone loading, exact transforms, .npz cache
│   ├── viz.py                   # Matplotlib comparison plots & Plotly UMAP builder
│   └── experiments/
│       ├── probing.py           # Exp 1: k-NN, Linear Probe, Fine-Tuning
│       ├── one_class.py         # Exp 2: Mahalanobis, OC-SVM, k-NN Density
│       └── robustness.py        # Exp 3: Cosine drift, retention, 2D UMAP/PCA
├── scripts/
│   ├── run_lab.py               # End-to-end CLI experiment runner & report generator
│   └── launch_explorer.py       # Interactive Gradio Embedding Explorer
└── tests/
    └── test_pipeline.py         # Fast offline verification tests
```

## Outputs Generated by `scripts/run_lab.py`

- `outputs/report.md` — Markdown summary tables across all 3 experiments
- `outputs/results.json`, `exp1_probing.csv`, `exp2_one_class.csv`, `exp3_robustness.csv` — Machine-readable metrics
- `outputs/figures/` — Accuracy bar chart, One-Class AUROC chart, Cosine Drift & Retention plot, and per-(backbone, corruption) 2D embedding drift plots
- `outputs/explorer_state.pkl` — Precomputed embeddings, detectors, and 2D projectors for `scripts/launch_explorer.py`
