"""WP3: execute every action on the profile split under controlled visual and CPU conditions."""
from __future__ import annotations

import csv
import os
import platform
import time
from pathlib import Path

import numpy as np
import psutil

from .common import MODELS, OUT, SEED, env_info, now_iso, read_json, sha256_file, stable_seed, write_json
from .corruptions import PROFILE_CONDITIONS, apply_condition
from .data import load_cached, load_manifest
from .registry import ACTIONS, BY_ID, Executor, perceive
from .workload import Workload, idle_probe_ms, load_probe

# load level name -> (workers, duty)
LOADS = {"idle": (0, 1.0), "medium": (8, 1.0), "heavy": (16, 1.0)}

FIELDS = [
    "split", "image_id", "category", "label", "condition", "repeat", "load_level",
    "strategy", "model_sha256", "arch", "resolution", "precision", "enhance",
    "brightness", "contrast", "blur_score", "log_blur", "noise_proxy",
    "worker_count", "worker_duty", "eligible_cpu_count", "cpu_eligible_percent", "cpu_system_percent",
    "cpu_freq_mhz", "ram_available_bytes", "process_rss_bytes", "probe_ms", "probe_ratio",
    "quality_ms", "preprocess_ms", "inference_ms", "postprocess_ms", "total_ms", "process_cpu_ms",
    "prob_defect", "prediction", "correct", "false_negative", "false_positive",
]


def run_profile(split: str, out_dir: Path, conditions: list[str], loads: list[str], repeats: int = 1,
                limit: int | None = None, threads: int = 2, seed: int = SEED) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_manifest(split)
    if limit:
        # balanced documented subset: all anomalies up to limit//2, rest normals, deterministic
        rng = np.random.default_rng(seed)
        pos = df[df.label == 1].iloc[rng.permutation((df.label == 1).sum())[: limit // 2]]
        neg = df[df.label == 0].iloc[rng.permutation((df.label == 0).sum())[: limit - len(pos)]]
        df = pd_concat([pos, neg])
    reg = read_json(MODELS / "registry.json")
    sha = {a["id"]: a["model_sha256"] for a in reg["actions"]}

    t_build = time.time()
    samples = []
    for _, r in df.iterrows():
        base = load_cached(r)
        for c in conditions:
            samples.append((r, c, apply_condition(base, r.image_id, c)))
    print(f"[profile] {len(samples)} image-condition pairs prepared in {time.time()-t_build:.1f}s", flush=True)

    ex = Executor(threads=threads)
    idle_probe = idle_probe_ms()
    proc = psutil.Process()
    elig = len(proc.cpu_affinity()) if hasattr(proc, "cpu_affinity") else os.cpu_count()
    meas = out_dir / "measurements.csv"
    rows_written, failures = 0, 0
    t_start = time.time()
    with open(meas, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for rep in range(repeats):
            rng = np.random.default_rng(stable_seed(seed, "loadorder", rep))
            load_order = [loads[i] for i in rng.permutation(len(loads))]
            for lv in load_order:
                workers, duty = LOADS[lv]
                with Workload(workers, duty):
                    psutil.cpu_percent(interval=0.5)
                    order = rng.permutation(len(samples))
                    tb = time.time()
                    for k in order:
                        r, cond, img = samples[k]
                        probe = load_probe()
                        cpu_sys = psutil.cpu_percent(interval=None)
                        freq = psutil.cpu_freq()
                        q, q_ms = perceive(img)
                        for ai in rng.permutation(len(ACTIONS)):
                            a = ACTIONS[ai]
                            c0 = time.process_time()
                            try:
                                res = ex.run(a.id, img)
                            except Exception as e:  # tool failure is recorded, never silently dropped
                                failures += 1
                                print(f"[profile] failure {a.id} {r.image_id} {cond}: {e}", flush=True)
                                continue
                            cpu_ms = (time.process_time() - c0) * 1e3
                            pred = int(res["prob_defect"] >= 0.5)
                            y = int(r.label)
                            w.writerow({
                                "split": split, "image_id": r.image_id, "category": r.category, "label": y,
                                "condition": cond, "repeat": rep, "load_level": lv, "strategy": a.id,
                                "model_sha256": sha[a.id], "arch": a.arch, "resolution": a.size,
                                "precision": a.precision, "enhance": int(a.enhance), **q,
                                "worker_count": workers, "worker_duty": duty, "eligible_cpu_count": elig,
                                "cpu_eligible_percent": cpu_sys, "cpu_system_percent": cpu_sys,
                                "cpu_freq_mhz": freq.current if freq else "", "ram_available_bytes": psutil.virtual_memory().available,
                                "process_rss_bytes": proc.memory_info().rss, "probe_ms": probe,
                                "probe_ratio": probe / idle_probe, "quality_ms": q_ms,
                                "preprocess_ms": res["preprocess_ms"], "inference_ms": res["inference_ms"],
                                "postprocess_ms": res["postprocess_ms"], "total_ms": q_ms + res["exec_ms"],
                                "process_cpu_ms": cpu_ms, "prob_defect": res["prob_defect"], "prediction": pred,
                                "correct": int(pred == y), "false_negative": int(y == 1 and pred == 0),
                                "false_positive": int(y == 0 and pred == 1),
                            })
                            rows_written += 1
                    print(f"[profile] repeat {rep} load {lv}: {len(samples)} pairs in {time.time()-tb:.0f}s "
                          f"(rows so far {rows_written})", flush=True)
                    f.flush()
    expected = len(samples) * len(ACTIONS) * len(loads) * repeats
    run = {
        "split": split, "conditions": conditions, "loads": {k: LOADS[k] for k in loads}, "repeats": repeats,
        "limit": limit, "images": int(len(df)), "positives": int(df.label.sum()), "threads": threads,
        "rows_expected": expected, "rows_written": rows_written, "failures": failures,
        "complete": rows_written == expected, "idle_probe_ms": idle_probe, "elapsed_min": (time.time() - t_start) / 60,
        "env": env_info(), "onnxruntime": __import__("onnxruntime").__version__,
        "registry": {a["id"]: a["model_sha256"] for a in reg["actions"]},
        "measurements_sha256": sha256_file(meas), "finished_at": now_iso(),
        "timing_contract": "total_ms = quality features + preprocess (incl. CLAHE) + ONNX inference + postprocess; "
                           "excludes decoding, disturbance generation, telemetry calls, orchestration, warm-up",
        "cpu_ms_note": "process_cpu_ms uses time.process_time (Windows granularity ~15.6 ms); use aggregate means only",
    }
    write_json(out_dir / "run.json", run)
    _summary(meas, out_dir / "summary.csv")
    return run


def pd_concat(parts):
    import pandas as pd

    return pd.concat(parts).reset_index(drop=True)


def _summary(meas: Path, out: Path):
    import pandas as pd

    m = pd.read_csv(meas)
    g = m.groupby(["strategy", "load_level"])
    s = g.agg(n=("total_ms", "size"), p50_ms=("total_ms", "median"),
              p95_ms=("total_ms", lambda x: x.quantile(0.95)), p99_ms=("total_ms", lambda x: x.quantile(0.99)),
              mean_cpu_ms=("process_cpu_ms", "mean"), cpu_sys_pct=("cpu_system_percent", "mean"),
              probe_ratio=("probe_ratio", "median"))
    cls = m[m.repeat == 0].drop_duplicates(["image_id", "condition", "strategy"])
    acc = cls.groupby("strategy").apply(lambda d: pd.Series({
        "recall": d[d.label == 1].correct.mean(), "specificity": d[d.label == 0].correct.mean()}), include_groups=False)
    s = s.reset_index().merge(acc.reset_index(), on="strategy")
    s.to_csv(out, index=False)
    return s
