"""Restaurant-light augmentation: dataset photos are mostly bright and sharp, real scans
are not (field scans 2026-11-28 and 2026-12-01: candle and tungsten light, mean luma
50-75 of 255, motion blur from long exposures).

Simulates the phone's pipeline in a dim room on an already-cropped training image:
1. linear light scaled down (the scene is dim);
2. shot and read noise at that level;
3. auto exposure brings it most of the way back up, so the noise is amplified;
4. warm white balance (tungsten or candle light the camera did not fully correct);
5. motion blur along a random direction (long exposure, hand shake);
6. JPEG re-compression.
"""
from __future__ import annotations

import io
import math
import random

import numpy as np
from PIL import Image
from scipy import ndimage


def _to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def motion_kernel(length: int, angle: float) -> np.ndarray:
    """Normalized line kernel `length` px long at `angle` radians."""
    size = length if length % 2 else length + 1
    k = np.zeros((size, size), np.float32)
    c = size // 2
    for t in np.linspace(-(length - 1) / 2, (length - 1) / 2, 4 * length):
        x, y = int(round(c + t * math.cos(angle))), int(round(c + t * math.sin(angle)))
        k[y, x] = 1
    return k / k.sum()


def restaurant_light(image: Image.Image, rng: random.Random) -> Image.Image:
    x = _to_linear(np.asarray(image.convert("RGB"), np.float32) / 255)
    level = rng.uniform(0.08, 0.5)                          # Scene light relative to the dataset photo.
    x = x * level
    photons = rng.uniform(300, 2000)                        # Full-well scale: fewer photons, more shot noise.
    x = np.random.default_rng(rng.getrandbits(32)).poisson(np.clip(x, 0, None) * photons) / photons
    x = x + np.random.default_rng(rng.getrandbits(32)).normal(0, rng.uniform(0.001, 0.004), x.shape)
    x = x / level * rng.uniform(0.35, 0.8)                  # Auto exposure, not quite all the way back.
    warm = rng.uniform(0, 1)
    x = x * np.array([1 + 0.25 * warm, 1 + 0.03 * warm, 1 - 0.35 * warm], np.float32)
    if rng.random() < 0.6:
        k = motion_kernel(rng.randint(3, 11), rng.uniform(0, math.pi))
        x = np.stack([ndimage.convolve(x[..., c], k, mode="reflect") for c in range(3)], axis=-1)
    out = Image.fromarray((_to_srgb(x) * 255 + 0.5).astype(np.uint8))
    if rng.random() < 0.5:
        buffer = io.BytesIO()
        out.save(buffer, "JPEG", quality=rng.randint(45, 90))
        out = Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")
    return out


class RestaurantLight:
    """torchvision-style transform: applies `restaurant_light` with probability p."""

    def __init__(self, p: float):
        self.p = p

    def __call__(self, image: Image.Image) -> Image.Image:
        rng = random.Random()
        return restaurant_light(image, rng) if rng.random() < self.p else image
