"""Deterministic disturbance suite, observable image-quality features and action preprocessing.

All disturbances operate on the 512x512 cached RGB uint8 image and are seeded by
(image_id, condition) so every run, split and process sees identical pixels.
The quality-feature code is mirrored line by line in web/js/imageops.js.
"""
from __future__ import annotations

import cv2
import numpy as np

from .common import IMAGENET_MEAN, IMAGENET_STD, stable_seed

# name -> list of (op, level)
CONDITIONS: dict[str, list[tuple[str, float]]] = {
    "clean": [],
    "blur1": [("blur", 1)],
    "blur2": [("blur", 2)],
    "blur3": [("blur", 3)],
    "dark80": [("dark", 0.8)],
    "dark60": [("dark", 0.6)],
    "dark40": [("dark", 0.4)],
    "noise5": [("noise", 5)],
    "noise15": [("noise", 15)],
    "noise30": [("noise", 30)],
    "jpeg80": [("jpeg", 80)],
    "jpeg40": [("jpeg", 40)],
    "jpeg20": [("jpeg", 20)],
    # held-out combinations: never used for fitting or tuning, test split only
    "blur2_dark40": [("blur", 2), ("dark", 0.4)],
    "noise30_jpeg40": [("noise", 30), ("jpeg", 40)],
}
HELDOUT = ["blur2_dark40", "noise30_jpeg40"]
PROFILE_CONDITIONS = [c for c in CONDITIONS if c not in HELDOUT]  # 13
SINGLE_CORRUPTIONS = [c for c in PROFILE_CONDITIONS if c != "clean"]  # 12


def _op(img: np.ndarray, op: str, level: float, rng: np.random.Generator) -> np.ndarray:
    if op == "blur":
        return cv2.GaussianBlur(img, (0, 0), sigmaX=float(level), sigmaY=float(level), borderType=cv2.BORDER_REFLECT_101)
    if op == "dark":
        return np.clip(np.rint(img.astype(np.float32) * float(level)), 0, 255).astype(np.uint8)
    if op == "noise":
        n = rng.normal(0.0, float(level), size=img.shape).astype(np.float32)
        return np.clip(np.rint(img.astype(np.float32) + n), 0, 255).astype(np.uint8)
    if op == "jpeg":
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(level)])
        assert ok
        return cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    raise ValueError(f"unknown op {op}")


def apply_condition(img: np.ndarray, image_id: str, condition: str) -> np.ndarray:
    """Apply a named condition deterministically. img: HxWx3 uint8 RGB."""
    if condition not in CONDITIONS:
        raise KeyError(f"unknown condition {condition!r}")
    assert img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] == 3
    rng = np.random.default_rng(stable_seed(image_id, condition))
    out = img
    for op, level in CONDITIONS[condition]:
        out = _op(out, op, level, rng)
    return np.ascontiguousarray(out)


def apply_random_training_corruption(img: np.ndarray, rng: np.random.Generator, p: float = 0.6) -> np.ndarray:
    """Training-only augmentation: random single corruption with random (not benchmark-seeded) noise."""
    if rng.random() > p:
        return img
    cond = SINGLE_CORRUPTIONS[int(rng.integers(len(SINGLE_CORRUPTIONS)))]
    out = img
    for op, level in CONDITIONS[cond]:
        out = _op(out, op, level, rng)
    return out


# ----------------------------------------------------------------------------- quality features

def gray_f32(img: np.ndarray) -> np.ndarray:
    x = img.astype(np.float32)
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


def gray_u8_half(img: np.ndarray) -> np.ndarray:
    """512x512 RGB -> 256x256 uint8 gray: 2x2 block mean of float gray, rounded with floor(x + 0.5)."""
    g = gray_f32(img)
    h, w = g.shape
    b = g.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    return np.floor(b + 0.5).astype(np.uint8)


def quality_features(img: np.ndarray) -> dict[str, float]:
    """Observable pre-action features on a 256x256 uint8 gray frame; Laplacian and median use interior
    pixels only (no border handling), so the browser port (web/js/imageops.js) gives identical numbers."""
    gu = gray_u8_half(img)
    g = gu.astype(np.float32)
    brightness = float(g.mean() / 255.0)
    contrast = float(g.std() / 255.0)
    c = g[1:-1, 1:-1]
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4.0 * c
    blur_score = float(lap.var())
    med = cv2.medianBlur(gu, 3)[1:-1, 1:-1].astype(np.float32)
    noise_proxy = float(np.abs(c - med).mean() / 255.0)
    return {
        "brightness": brightness,
        "contrast": contrast,
        "blur_score": blur_score,
        "log_blur": float(np.log1p(blur_score)),
        "noise_proxy": noise_proxy,
    }


# ----------------------------------------------------------------------------- preprocessing

def clahe_lab(img: np.ndarray, clip: float = 2.0, grid: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    cl = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
    lab[..., 0] = cl.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def to_tensor(img: np.ndarray, size: int) -> np.ndarray:
    """RGB uint8 -> 1x3xSxS float32 normalized (bilinear, OpenCV half-pixel convention)."""
    r = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR) if img.shape[0] != size else img
    x = r.astype(np.float32) / 255.0
    x = (x - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])
