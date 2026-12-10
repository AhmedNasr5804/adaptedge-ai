"""Dump real images + Python reference outputs for the browser-port parity check (scripts/js_parity.mjs)."""
import json, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adaptedge.common import OUT
from adaptedge.corruptions import apply_condition, quality_features, to_tensor, clahe_lab
from adaptedge.data import load_cached, load_manifest
d = OUT / "parity"; d.mkdir(exist_ok=True)
val = load_manifest("val").sort_values("image_id")
items = []
for _, r in val.iloc[[0, 50, 105]].iterrows():
    base = load_cached(r)
    for c in ["clean", "dark40", "blur2", "noise15"]:
        im = apply_condition(base, r.image_id, c)
        key = f"{r.image_id}_{c}"
        rgba = np.dstack([im, np.full(im.shape[:2], 255, np.uint8)])
        rgba.tofile(d / f"{key}.rgba")
        to_tensor(im, 224).astype(np.float32).tofile(d / f"{key}.t224")
        clahe_lab(im).tofile(d / f"{key}.clahe")
        items.append({"key": key, "features": quality_features(im)})
    # cv2 blur reference of the clean image for the JS blur port
    cv2.GaussianBlur(base, (0, 0), 2.0, borderType=cv2.BORDER_REFLECT_101).tofile(d / f"{r.image_id}_cvblur2.rgb")
    items[-1]["blur_ref"] = f"{r.image_id}_cvblur2.rgb"; items[-1]["clean_key"] = f"{r.image_id}_clean"
json.dump(items, open(d / "items.json", "w"), indent=1)
print(len(items), "items")
