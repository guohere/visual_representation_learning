"""Central configuration for backbones, paths, and experiment defaults."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_CACHE_DIR = DEFAULT_OUTPUT_DIR / "cache"


@dataclass(frozen=True)
class BackboneSpec:
    """Metadata describing a vision backbone evaluated in this lab."""

    key: str
    display_name: str
    timm_name: str
    paradigm: str
    vla_note: str
    input_size: int = 224
    supports_dynamic_img_size: bool = False


# Three fundamentally different vision representation paradigms evaluated at a
# controlled 224x224 input resolution for fair compute & accuracy comparison:
# 1. Supervised CNN (local inductive bias, hierarchical receptive fields)
# 2. Self-supervised ViT (dense geometry, object parts, spatial consistency)
# 3. Image-text contrastive ViT (semantic concepts aligned with natural language)
BACKBONES: Dict[str, BackboneSpec] = {
    "convnext": BackboneSpec(
        key="convnext",
        display_name="ConvNeXt-Tiny (Supervised CNN)",
        timm_name="convnext_tiny.fb_in22k_ft_in1k",
        paradigm="Supervised CNN (ImageNet-22k -> 1k)",
        vla_note="Strong local texture/edge bias; baseline for non-ViT encoders.",
        input_size=224,
        supports_dynamic_img_size=False,
    ),
    "dinov2": BackboneSpec(
        key="dinov2",
        display_name="DINOv2-Small+Reg (Self-Supervised ViT)",
        timm_name="vit_small_patch14_reg4_dinov2.lvd142m",
        paradigm="Self-Supervised ViT (DINOv2 w/ register tokens)",
        vla_note="Used alongside SigLIP in OpenVLA for dense geometry & spatial layout.",
        input_size=224,
        supports_dynamic_img_size=True,
    ),
    "siglip2": BackboneSpec(
        key="siglip2",
        display_name="SigLIP 2-Base (Image-Text Contrastive ViT)",
        timm_name="vit_base_patch16_siglip_224.v2_webli",
        paradigm="Language-Aligned Contrastive ViT (SigLIP 2)",
        vla_note="Core vision backbone family in PaliGemma, SmolVLA, and pi0.",
        input_size=224,
        supports_dynamic_img_size=True,
    ),
}

DEFAULT_BACKBONE_KEYS = ("convnext", "dinov2", "siglip2")
DEFAULT_CORRUPTIONS = ("blur", "noise", "low_light", "crop")
