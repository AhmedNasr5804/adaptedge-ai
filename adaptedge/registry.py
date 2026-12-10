"""Frozen tool registry: the four inspection actions and an ONNX Runtime executor."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .common import MODELS, OUT, now_iso, read_json, sha256_file, write_json
from .corruptions import clahe_lab, quality_features, to_tensor


@dataclass(frozen=True)
class Action:
    id: str
    model_file: str
    arch: str
    size: int
    precision: str
    enhance: bool


ACTIONS = [
    Action("fast_fp32", "mobilenet.onnx", "mobilenet_v3_small", 224, "fp32", False),
    Action("fast_int8", "mobilenet_int8.onnx", "mobilenet_v3_small", 224, "int8_qdq", False),
    Action("enhanced_fast", "mobilenet.onnx", "mobilenet_v3_small", 224, "fp32", True),
    Action("highres_resnet", "resnet384.onnx", "resnet18", 384, "fp32", False),
]
ACTION_IDS = [a.id for a in ACTIONS]
BY_ID = {a.id: a for a in ACTIONS}


def freeze_registry(models_dir: Path = MODELS) -> dict:
    reg = {"frozen_at": now_iso(), "actions": []}
    for a in ACTIONS:
        p = models_dir / a.model_file
        reg["actions"].append({**a.__dict__, "model_sha256": sha256_file(p), "model_bytes": p.stat().st_size})
    write_json(models_dir / "registry.json", reg)
    return reg


def _softmax_pos(logits: np.ndarray) -> float:
    z = logits.reshape(-1).astype(np.float64)
    z = z - z.max()
    e = np.exp(z)
    return float(e[1] / e.sum())


class Executor:
    """Loads every model once (warm), then runs one action on one image with stage timings."""

    def __init__(self, models_dir: Path = MODELS, threads: int = 2, warmup: int = 3):
        import onnxruntime as ort

        self.threads = threads
        self.sessions = {}
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        for f in {a.model_file for a in ACTIONS}:
            self.sessions[f] = ort.InferenceSession(str(models_dir / f), opts, providers=["CPUExecutionProvider"])
        dummy = np.zeros((512, 512, 3), np.uint8)
        for a in ACTIONS:
            for _ in range(warmup):
                self.run(a.id, dummy)

    def run(self, action_id: str, img: np.ndarray) -> dict:
        a = BY_ID[action_id]
        t0 = time.perf_counter()
        x_img = clahe_lab(img) if a.enhance else img
        x = to_tensor(x_img, a.size)
        t1 = time.perf_counter()
        logits = self.sessions[a.model_file].run(None, {"input": x})[0]
        t2 = time.perf_counter()
        p = _softmax_pos(logits)
        t3 = time.perf_counter()
        return {
            "prob_defect": p,
            "preprocess_ms": (t1 - t0) * 1e3,
            "inference_ms": (t2 - t1) * 1e3,
            "postprocess_ms": (t3 - t2) * 1e3,
            "exec_ms": (t3 - t0) * 1e3,
        }


def perceive(img: np.ndarray) -> tuple[dict, float]:
    t0 = time.perf_counter()
    q = quality_features(img)
    return q, (time.perf_counter() - t0) * 1e3
