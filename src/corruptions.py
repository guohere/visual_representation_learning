"""Controlled image corruptions for robustness and embedding drift analysis."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


SUPPORTED_CORRUPTIONS: Tuple[str, ...] = ("clean", "blur", "noise", "low_light", "crop")

# Severity presets (1 = mild, 2 = moderate, 3 = severe)
_BLUR_RADII: Dict[int, float] = {1: 1.5, 2: 3.0, 3: 5.0}
_NOISE_STDS: Dict[int, float] = {1: 15.0, 2: 30.0, 3: 50.0}
_LOW_LIGHT_PARAMS: Dict[int, Tuple[float, float]] = {
    # (gamma > 1 darkens midtones, contrast factor)
    1: (1.8, 0.85),
    2: (2.6, 0.72),
    3: (3.6, 0.60),
}
_CROP_SCALES: Dict[int, float] = {1: 0.78, 2: 0.64, 3: 0.50}


def apply_corruption(
    image: Image.Image,
    corruption: str = "clean",
    severity: int = 2,
    seed: int = 42,
) -> Image.Image:
    """Apply a deterministic visual corruption to a PIL RGB image.

    Args:
        image: Input PIL image (converted to RGB if needed).
        corruption: One of {"clean", "blur", "noise", "low_light", "crop"}.
        severity: Integer severity level in {1, 2, 3}.
        seed: Random seed for stochastic corruptions (noise, off-center crop).

    Returns:
        Corrupted PIL RGB image of the same spatial dimensions as input.
    """
    if corruption not in SUPPORTED_CORRUPTIONS:
        raise ValueError(
            f"Unknown corruption '{corruption}'. Supported: {SUPPORTED_CORRUPTIONS}"
        )
    if severity not in (1, 2, 3):
        raise ValueError(f"Severity must be 1, 2, or 3; got {severity}.")

    img = image.convert("RGB")
    if corruption == "clean":
        return img

    if corruption == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=_BLUR_RADII[severity]))

    if corruption == "noise":
        rng = np.random.default_rng(seed)
        arr = np.asarray(img, dtype=np.float32)
        noise = rng.normal(loc=0.0, scale=_NOISE_STDS[severity], size=arr.shape)
        noisy = np.clip(arr + noise, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(noisy, mode="RGB")

    if corruption == "low_light":
        gamma, contrast = _LOW_LIGHT_PARAMS[severity]
        arr = np.asarray(img, dtype=np.float32) / 255.0
        darkened = np.power(np.clip(arr, 0.0, 1.0), gamma) * 255.0
        dark_img = Image.fromarray(np.clip(darkened, 0.0, 255.0).astype(np.uint8), mode="RGB")
        return ImageEnhance.Contrast(dark_img).enhance(contrast)

    if corruption == "crop":
        rng = np.random.default_rng(seed)
        w, h = img.size
        scale = _CROP_SCALES[severity]
        crop_w = max(8, int(round(w * scale)))
        crop_h = max(8, int(round(h * scale)))
        max_x = max(0, w - crop_w)
        max_y = max(0, h - crop_h)
        left = int(rng.integers(0, max_x + 1)) if max_x > 0 else 0
        top = int(rng.integers(0, max_y + 1)) if max_y > 0 else 0
        cropped = img.crop((left, top, left + crop_w, top + crop_h))
        return cropped.resize((w, h), resample=Image.Resampling.BICUBIC)

    raise AssertionError(f"Unhandled corruption: {corruption}")
