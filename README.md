# Visual Representation Learning & One-Class Robustness Lab

[![Open Imagenette Lab in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/guohere/visual_representation_learning/blob/master/colab_runner.ipynb)
[![Open Hard Benchmarks in Colab](https://img.shields.io/badge/Colab-Hard%20Benchmarks%20(Aircraft%2FDTD%2FMVTec)-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/guohere/visual_representation_learning/blob/master/colab_hard_benchmarks.ipynb)

A modular, scientifically controlled PyTorch + `timm` + `scikit-learn` benchmark lab comparing **three fundamentally different vision representation paradigms** on identical splits and a controlled `224×224` input resolution:

| Key | Model (`timm`) | Params | Dim | Paradigm | Why It Matters for VLAs & CV |
| --- | --- | :---: | :---: | --- | --- |
| `convnext` | `convnext_tiny.fb_in22k_ft_in1k` | 28M | 768 | Supervised CNN (IN-22k → 1k) | Local inductive bias & hierarchical receptive fields (edge/texture baseline) |
| `dinov2` | `vit_small_patch14_reg4_dinov2.lvd142m` | 22M | 384 | Self-Supervised ViT (+ registers) | Dense geometry & spatial part layout; paired with SigLIP in **OpenVLA** |
| `siglip2` | `vit_base_patch16_siglip_224.v2_webli` | 86M | 768 | Image-Text Contrastive ViT | Semantic language-aligned concepts; encoder family in **PaliGemma / SmolVLA / pi0** |

---

## Controlled Experiments

1. **Experiment 1 — Linear Probe vs. Weighted k-NN vs. Fine-Tuning (`src/experiments/probing.py`)**
   - Evaluates **Temperature-Weighted Cosine k-NN** (0 trainable params, DINOv2 protocol), **L2-Regularized Multinomial Linear Probe**, and **PyTorch Fine-Tuning** (`last_block` or `full` with AdamW + cosine schedule) on identical splits.
2. **Experiment 2 — One-Class Anomaly Detection (`src/experiments/one_class.py`)**
   - Fits three one-class detectors **strictly on normal training embeddings** (zero anomalies observed during fit): **Mahalanobis Distance (Ledoit-Wolf shrinkage covariance)**, **One-Class SVM (RBF)**, and **k-NN Cosine Density**.
   - Reports **AUROC**, **Average Precision (AP)**, and **FPR@95%TPR** on unseen anomalies.
3. **Experiment 3 — Corruption Robustness & Embedding Drift (`src/experiments/robustness.py`)**
   - Applies deterministic `blur`, `noise`, `low_light`, and `crop` corruptions (severities 1–3) and measures **Cosine Feature Drift** ($1 - \cos(z_{\text{clean}}, z_{\text{corrupt}})$), **Accuracy Retention**, **Normal False-Alarm Rate**, and shared-frame **2D UMAP** drift projections.
4. **Interactive Gradio Embedding Explorer (`scripts/launch_explorer.py`)**
   - Inspect any validation or uploaded image across backbones with top-K nearest neighbors, one-class anomaly percentiles, live corruption drift, and interactive Plotly UMAP scatter plots.

---

## Empirical Benchmark Results (Colab GPU)

All experiments below were run on Google Colab GPUs (`Tesla T4` for Imagenette; `NVIDIA L4` for FGVC-Aircraft, DTD, and MVTec-AD) using identical splits, `224×224` resolution, `severity=2` corruptions, and `last_block` fine-tuning.

### 1. Coarse Natural Objects — Imagenette (10 classes, 2000 train / 1000 val)

![Imagenette Anisotropy Paradox](assets/figures/imagenette_anisotropy_paradox.png)

| Backbone | k-NN (`0` params) | Linear Probe | Fine-Tune (`last_block`, 3 ep) | Blur Retention (Linear) | Blur Drift | Blur False-Alarm Rate (`z`-shift) | Noise Retention (Linear) | Noise False-Alarm Rate (`z`-shift) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ConvNeXt-Tiny** | `99.6%` | **`99.7%`** | `98.9%` *(overfit)* | `85.9%` | `0.555` | `55%` (`+2.13σ`) | `98.3%` | **`18%`** (`+1.01σ`) |
| **DINOv2-Small+Reg** | `99.1%` | `98.8%` | `98.8%` | **`91.9%`** | `0.426` | `55%` (`+2.36σ`) | **`98.6%`** | `23%` (`+1.08σ`) |
| **SigLIP 2-Base** | `99.5%` | **`99.7%`** | **`99.7%`** | `87.4%` | **`0.241`** | **`100%`** (`+4.63σ`) | `93.6%` | **`77%`** (`+2.85σ`) |

*(Far-OOD leave-one-class-in AUROC on Imagenette saturates at `0.992–1.000` for all backbones, motivating the harder benchmarks below.)*

---

### 2. Fine-Grained Recognition — FGVC-Aircraft (100 Variants, 3000 train / 1500 test)

![FGVC-Aircraft Benchmark](assets/figures/aircraft_benchmark.png)

| Backbone | k-NN (`0.07s`) | Linear Probe (`~11s`) | Fine-Tune `last_block` (`5 ep`, `~219s`) | Blur Acc (Ret.) | Noise Acc (Ret.) | Low-Light Acc (Ret.) | Crop Acc (Ret.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ConvNeXt-Tiny** | `34.2%` | `53.3%` | `57.3%` *(+4.0)* | `41.5%` (`77.9%`) | `38.5%` (`72.3%`) | `50.3%` (`94.3%`) | `40.9%` (`76.6%`) |
| **DINOv2-Small+Reg** | `43.5%` | **`66.8%`** | `62.7%` *(-4.1)* | **`65.3%`** (**`97.8%`**) | **`62.7%`** (`93.8%`) | **`63.4%`** (`94.9%`) | **`49.4%`** (`74.0%`) |
| **SigLIP 2-Base** | **`53.7%`** | `64.1%` | **`64.7%`** *(+0.6)* | `53.9%` (`84.0%`) | `60.3%` (**`94.0%`**) | `62.4%` (**`97.3%`**) | `48.7%` (`75.9%`) |

---

### 3. Surface Texture Bias — DTD (47 Describable Textures, 3760 train / 1880 test)

![DTD Benchmark](assets/figures/dtd_benchmark.png)

| Backbone | k-NN (`0.1s`) | Linear Probe (`~11s`) | Fine-Tune `last_block` (`5 ep`, `~124s`) | Blur Acc (Ret.) | Noise Acc (Ret.) | Low-Light Acc (Ret.) | Crop Acc (Ret.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ConvNeXt-Tiny** | `75.3%` | `78.5%` | `80.7%` | `65.9%` (`83.9%`) | `72.7%` (`92.7%`) | `74.7%` (`95.3%`) | `76.3%` (`97.3%`) |
| **DINOv2-Small+Reg** | `79.6%` | `79.2%` | `81.8%` | **`75.6%`** (**`95.5%`**) | **`77.1%`** (**`97.3%`**) | `77.9%` (**`98.4%`**) | `79.0%` (**`99.7%`**) |
| **SigLIP 2-Base** | **`79.8%`** | **`84.2%`** | **`85.4%`** | `68.4%` (`81.2%`) | `71.4%` (`84.8%`) | **`79.9%`** (`94.9%`) | **`81.3%`** (`96.7%`) |

---

### 4. Real Industrial Near-OOD — MVTec-AD (5 Categories, Normal-Only Fit)

![MVTec-AD Industrial One-Class Benchmark](assets/figures/mvtec_benchmark.png)

#### Mean Across 5 Categories by Detector
| Backbone | Mahalanobis (Ledoit-Wolf) AUROC / FPR@95 | k-NN Density (`k=5`) AUROC / FPR@95 | One-Class SVM (RBF) AUROC / FPR@95 |
| :--- | :---: | :---: | :---: |
| **ConvNeXt-Tiny** | `0.9237` / `27.9%` | `0.8998` / `37.0%` | `0.8284` / `53.9%` |
| **DINOv2-Small+Reg** | **`0.9302`** / **`25.2%`** | **`0.9025`** / `45.6%` | `0.8427` / `57.6%` |
| **SigLIP 2-Base** | `0.9237` / `30.5%` | `0.8861` / `43.0%` | **`0.8447`** / **`45.6%`** |

#### Per-Category Image-Level AUROC — Mahalanobis (Ledoit-Wolf) vs. k-NN Density
| MVTec-AD Category | Defect Type | ConvNeXt (Mahal / k-NN) | DINOv2 (Mahal / k-NN) | SigLIP 2 (Mahal / k-NN) |
| :--- | :--- | :---: | :---: | :---: |
| `bottle` | Broken glass / contamination | `0.999` / `0.992` | **`1.000`** / **`0.998`** | `0.995` / `0.995` |
| `carpet` | Fabric texture defect | `0.992` / `0.980` | `0.982` / `0.969` | **`1.000`** / **`0.997`** |
| `cable` | Swapped wires / global layout | `0.911` / `0.890` | **`0.939`** / **`0.892`** | `0.860` / `0.802` |
| `transistor` | Misplaced / damaged lead (structure) | **`0.943`** / **`0.928`** | `0.939` / `0.897` | `0.873` / `0.778` |
| `screw` | Micro-scratches under 360° rotation | `0.772` / `0.710` | `0.791` / `0.757` | **`0.891`** / **`0.858`** |

---

## Key Architectural Takeaways & VLA Implications

| Dimension | ConvNeXt-Tiny (Supervised CNN) | DINOv2-Small+Reg (Self-Supervised ViT) | SigLIP 2-Base (Contrastive ViT) |
| :--- | :--- | :--- | :--- |
| **Strongest At** | Fast baseline; aligned structural anomalies (`transistor` `0.943`); benefits most from fine-tuning on new fine-grained domains (`+4.0%` on Aircraft) | **Overall robustness champion** (`97.8%` blur retention on Aircraft, `95.5–99.7%` across all DTD corruptions); **#1 fine-grained linear probe** (`66.8%` Aircraft with only 22M params); **#1 mean MVTec-AD AUROC** (`0.930`) & structural layout (`cable` `0.939`) | **Zero-shot / semantic alignment** (`53.7%` Aircraft k-NN, `85.4%` DTD fine-tuned); **view/rotation invariance** (`screw` `0.891`, beating DINOv2 by +10 pts!) |
| **Blind Spots** | Supervised ImageNet collapse hurts fine-grained frozen features (`34.2%` Aircraft k-NN); local high-frequency kernels degrade heavily under **blur & noise** (`77.9%` / `72.3%` Aircraft retention) | Sensitive to **360° global rotation** when using global pooled features (`screw` `0.791`); small-data high-LR fine-tuning can hurt pretrained geometry (`66.8% → 62.7%` on Aircraft) | **Anisotropic "narrow cone" geometry** makes raw cosine drift deceptive (small drift yet `77–100%` OOD false alarms on Imagenette blur/noise and sharp DTD blur/noise drops); **spatial layout blind spot** (`transistor` `0.778` k-NN, `cable` `0.802` k-NN) |

### Five Concrete Research Lessons Confirmed by These Numbers
1. **Raw Cosine Drift Alone Is Misleading (Anisotropy Paradox):** On Imagenette, SigLIP 2 had the *lowest* raw cosine drift under blur (`0.24` vs. DINOv2's `0.43`), yet suffered **`100%` normal false alarms (`+4.63σ`)** and worse k-NN retention (`82.6%` vs. `90.7%`). Contrastive vision-language models pack features into a narrow cone, so a small raw distance crosses multiple standard deviations of the normal manifold.
2. **Mahalanobis (Ledoit-Wolf Shrinkage) Beats Isotropic k-NN & OC-SVM on Industrial OOD:** Across all 3 backbones on MVTec-AD, shrinkage-regularized Mahalanobis improved AUROC by `+2.4` to `+3.8` points over k-NN Density and `+8` to `+9.5` points over RBF One-Class SVM, cutting FPR@95%TPR by up to 20 points.
3. **Corruption Robustness Flips the Leaderboard:** On clean DTD textures, SigLIP 2 leads DINOv2 by `+5.0%` (`84.2%` vs. `79.2%`). Under moderate blur or Gaussian noise, **DINOv2 overtakes SigLIP 2 by `+5.7` to `+7.2` percentage points** (`75.6%` vs. `68.4%` blur; `77.1%` vs. `71.4%` noise).
4. **Fine-Tuning Only Helps When Frozen Features Underfit:** On Imagenette (`99.7%` linear probe) and 30-shot Aircraft with DINOv2 (`66.8%`), high-LR `last_block` fine-tuning slightly *hurt* accuracy; on supervised ConvNeXt (`53.3% → 57.3%`) and DTD textures (`+1.2%` to `+2.6%`), fine-tuning consistently helped.
5. **Why OpenVLA Concatenates DINOv2 + SigLIP:** MVTec-AD makes this complementarity unmistakable — **SigLIP 2** excels when semantic/viewpoint invariance matters (`screw` `0.891`, `DTD` `85.4%`) but is blind to **spatial rearrangement** (`cable` `0.860`, `transistor` `0.873`), whereas **DINOv2** anchors **spatial geometry and corruption stability** (`cable` `0.939`, `transistor` `0.939`, `97.8%` Aircraft blur retention).

---

## Setup & CLI Usage

```bash
pip install -r requirements.txt
```

### Run the Hard Architecture-Separating Suite (Aircraft + DTD + MVTec-AD)
```bash
python -m scripts.run_hard_benchmarks \
  --batch-size 64 \
  --ft-mode last_block \
  --ft-epochs 5 \
  --ft-lr 3e-4 \
  --mvtec-categories carpet bottle cable transistor screw
```

### Run Single-Dataset Lab (`imagenette`, `aircraft`, `dtd`, `mvtec`, or `synthetic`)
```bash
# Imagenette (fast CPU-friendly run)
python -m scripts.run_lab --dataset imagenette --max-train-per-class 60 --max-val-per-class 30 --skip-finetune

# MVTec-AD (auto-downloads category from Hugging Face if missing)
python -m scripts.run_lab --dataset mvtec --mvtec-category cable --auto-download-mvtec

# Offline synthetic dry-run (no internet needed)
python -m scripts.run_lab --dataset synthetic --max-train-per-class 12 --max-val-per-class 6 --no-pretrained --skip-finetune
```

### Launch the Interactive Gradio Embedding Explorer
```bash
python -m scripts.launch_explorer --state outputs/explorer_state.pkl
```

---

## Project Layout

```text
visual_representation_learning/
├── README.md                       # Guide + verified empirical results & architectural analysis
├── requirements.txt                # PyTorch, timm, scikit-learn, UMAP, Gradio, Plotly, HF
├── colab_runner.ipynb              # Colab GPU notebook (Imagenette + UMAP + Gradio Explorer)
├── colab_hard_benchmarks.ipynb     # Colab GPU notebook (FGVC-Aircraft + DTD + MVTec-AD)
├── assets/figures/                 # Publication-quality benchmark plots embedded in README
├── src/
│   ├── config.py                   # Backbone registry (ConvNeXt, DINOv2, SigLIP 2 @ 224x224)
│   ├── data.py                     # Imagenette, FGVC-Aircraft, DTD, MVTec-AD (+HF auto-dl), synthetic
│   ├── corruptions.py              # Deterministic blur, noise, low_light, and crop corruptions
│   ├── embeddings.py               # timm feature extraction, exact normalization, .npz cache
│   ├── viz.py                      # Matplotlib comparison/drift plots & Plotly interactive UMAP
│   └── experiments/
│       ├── probing.py              # Exp 1: Weighted k-NN, Linear Probe, PyTorch Fine-Tuning
│       ├── one_class.py            # Exp 2: Mahalanobis (Ledoit-Wolf), OC-SVM, k-NN Density
│       └── robustness.py           # Exp 3: Cosine drift, retention, false-alarm shift, UMAP/PCA
├── scripts/
│   ├── run_lab.py                  # Single-dataset CLI runner + Explorer state exporter
│   ├── run_hard_benchmarks.py      # Multi-benchmark suite (Aircraft + DTD + MVTec-AD)
│   ├── generate_readme_figures.py  # Reproduces all README benchmark charts in assets/figures/
│   └── launch_explorer.py          # Interactive Gradio Embedding Explorer
└── tests/
    └── test_pipeline.py            # Offline end-to-end verification tests
```
