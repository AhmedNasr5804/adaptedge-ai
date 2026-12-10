"""WP1: acquire VisA PCB1, deduplicate, build stratified splits and the 512px cache."""
from __future__ import annotations

import csv
import hashlib
import tarfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .common import CACHE, CACHE_SIZE, DATA, OUT, SEED, now_iso, read_json, sha256_file, write_json

VISA_URL = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
SPLIT_FRACTIONS = {"train": 0.60, "val": 0.10, "profile": 0.15, "test": 0.15}


def extract(archive: Path, root: Path, categories: list[str]) -> dict:
    """Hash the archive and extract only the requested categories (plus split_csv/licence files).
    Rejects absolute paths and parent-directory traversal."""
    root.mkdir(parents=True, exist_ok=True)
    digest = sha256_file(archive)
    keep_prefixes = tuple(f"{c}/" for c in categories) + ("split_csv/",)
    n = 0
    with tarfile.open(archive, "r") as tf:
        for m in tf:
            name = m.name.lstrip("./")
            if not (name.startswith(keep_prefixes) or "LICENSE" in name.upper() or name.lower().startswith("readme")):
                continue
            target = (root / name).resolve()
            if root.resolve() not in target.parents and target != root.resolve():
                raise RuntimeError(f"unsafe path in archive: {m.name}")
            if m.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not m.isfile():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(m) as src, open(target, "wb") as dst:
                dst.write(src.read())
            n += 1
    meta = {
        "source_url": VISA_URL,
        "archive": archive.name,
        "archive_bytes": archive.stat().st_size,
        "archive_sha256": digest,
        "categories": categories,
        "files_extracted": n,
        "extracted_at": now_iso(),
        "license": "CC BY 4.0 (VisA, Amazon Science; Zou et al., ECCV 2022)",
    }
    write_json(OUT / "data_source.json", meta)
    return meta


def _decode(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"cannot decode {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def prepare(root: Path, category: str = "pcb1", seed: int = SEED) -> pd.DataFrame:
    base = root / category / "Data" / "Images"
    rows = []
    for label_name, label in (("Normal", 0), ("Anomaly", 1)):
        for p in sorted((base / label_name).glob("*")):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            rows.append({"path": p, "label": label, "label_name": label_name})
    if not rows:
        raise RuntimeError(f"no images under {base}")

    cache_dir = CACHE / "img512" / category
    cache_dir.mkdir(parents=True, exist_ok=True)
    recs = []
    for r in rows:
        img = _decode(r["path"])
        h, w = img.shape[:2]
        pix = hashlib.sha256(img.tobytes()).hexdigest()
        image_id = f"{category}_{r['label_name'].lower()}_{r['path'].stem}"
        small = cv2.resize(img, (CACHE_SIZE, CACHE_SIZE), interpolation=cv2.INTER_AREA)
        cpath = cache_dir / f"{image_id}.png"
        cv2.imwrite(str(cpath), cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
        recs.append(
            {
                "image_id": image_id,
                "category": category,
                "label": r["label"],
                "src_path": r["path"].relative_to(root).as_posix(),
                "cache_path": cpath.relative_to(OUT.parent).as_posix(),
                "file_sha256": sha256_file(r["path"]),
                "pixel_sha256": pix,
                "width": w,
                "height": h,
            }
        )
    df = pd.DataFrame(recs)

    # exact decoded-image duplicates: keep first, fail on conflicting labels
    dup_report = []
    for pix, g in df.groupby("pixel_sha256"):
        if len(g) > 1:
            if g["label"].nunique() > 1:
                raise RuntimeError(f"conflicting labels for identical pixels: {list(g.image_id)}")
            dup_report.append(list(g.image_id))
    df = df.drop_duplicates("pixel_sha256", keep="first").reset_index(drop=True)

    # stratified split by label, seed 42. VisA has no board IDs, so each image is its own group.
    rng = np.random.default_rng(seed)
    df["split"] = ""
    for label, g in df.groupby("label"):
        idx = g.index.to_numpy()
        idx = idx[rng.permutation(len(idx))]
        n = len(idx)
        n_train = int(round(n * SPLIT_FRACTIONS["train"]))
        n_val = int(round(n * SPLIT_FRACTIONS["val"]))
        n_prof = int(round(n * SPLIT_FRACTIONS["profile"]))
        df.loc[idx[:n_train], "split"] = "train"
        df.loc[idx[n_train : n_train + n_val], "split"] = "val"
        df.loc[idx[n_train + n_val : n_train + n_val + n_prof], "split"] = "profile"
        df.loc[idx[n_train + n_val + n_prof :], "split"] = "test"
    df["group"] = df["image_id"]
    df = df.sort_values(["split", "label", "image_id"]).reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "manifest.csv", index=False)

    counts = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    counts.columns = ["normal", "anomaly"]
    counts.to_csv(OUT / "split_counts.csv")
    write_json(
        OUT / "manifest_meta.json",
        {
            "created_at": now_iso(),
            "seed": seed,
            "category": category,
            "fractions": SPLIT_FRACTIONS,
            "images_found": len(rows),
            "images_after_dedup": len(df),
            "exact_duplicate_groups": dup_report,
            "grouping": "image_id (VisA provides no board IDs; near-duplicate grouping not audited)",
            "cache": f"{CACHE_SIZE}x{CACHE_SIZE} RGB PNG, INTER_AREA from original",
            "counts": {s: {"normal": int(r.normal), "anomaly": int(r.anomaly)} for s, r in counts.iterrows()},
            "manifest_sha256": sha256_file(OUT / "manifest.csv"),
        },
    )
    return df


def verify(manifest: Path = OUT / "manifest.csv") -> dict:
    df = pd.read_csv(manifest)
    problems = []
    if df["pixel_sha256"].duplicated().any():
        problems.append("duplicate pixels across manifest")
    for s in SPLIT_FRACTIONS:
        sub = df[df.split == s]
        if sub.empty or sub.label.nunique() < 2:
            problems.append(f"split {s} lacks both classes")
    overlap = df.groupby("pixel_sha256")["split"].nunique().max()
    if overlap > 1:
        problems.append("image overlap between splits")
    missing = [p for p in df.cache_path if not (OUT.parent / p).exists()]
    if missing:
        problems.append(f"{len(missing)} cache files missing")
    rep = {
        "ok": not problems,
        "problems": problems,
        "n": len(df),
        "counts": {f"{k[0]}/{k[1]}": int(v) for k, v in Counter(zip(df.split, df.label)).items()},
        "checked_at": now_iso(),
    }
    write_json(OUT / "verify_data.json", rep)
    return rep


def load_manifest(split: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(OUT / "manifest.csv")
    return df if split is None else df[df.split == split].reset_index(drop=True)


def load_cached(row) -> np.ndarray:
    img = cv2.imread(str(OUT.parent / row["cache_path"]), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
