"""Command dispatcher: python -m adaptedge <command> [options]."""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

from .common import DATA, MODELS, OUT, env_info, read_json, write_json

PKGS = ["numpy", "cv2", "torch", "torchvision", "onnx", "onnxruntime", "sklearn", "lightgbm", "pandas",
        "matplotlib", "psutil", "pytest", "playwright", "edge_tts", "dotenv", "fastapi"]


def doctor(_):
    info = env_info()
    for p in PKGS:
        try:
            m = importlib.import_module(p)
            info[p] = getattr(m, "__version__", "ok")
        except Exception as e:  # report, don't crash
            info[p] = f"MISSING ({e.__class__.__name__})"
    try:
        import onnxruntime as ort

        info["ort_providers"] = ort.get_available_providers()
    except Exception:
        pass
    import shutil
    import subprocess

    ff = shutil.which("ffmpeg")
    info["ffmpeg"] = subprocess.run([ff, "-version"], capture_output=True, text=True).stdout.split("\n")[0] if ff else "MISSING"
    for k, v in info.items():
        print(f"{k:22s} {v}")
    write_json(OUT / "doctor.json", info)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="adaptedge")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor")

    p = sub.add_parser("extract", help="extract pcb1 from a (partial or full) official VisA tar")
    p.add_argument("--archive", required=True)
    p.add_argument("--root", default=str(DATA / "visa"))

    p = sub.add_parser("prepare")
    p.add_argument("--root", default=str(DATA / "visa"))
    sub.add_parser("verify-data")

    p = sub.add_parser("train")
    p.add_argument("--arch", required=True, choices=["mobilenet", "resnet18"])
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--corrupt-aug", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=0)

    p = sub.add_parser("export")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("quantize")
    p.add_argument("--source", default=str(MODELS / "mobilenet.onnx"))
    p.add_argument("--output", default=str(MODELS / "mobilenet_int8.onnx"))
    sub.add_parser("freeze-registry")

    p = sub.add_parser("profile")
    p.add_argument("--split", default="profile")
    p.add_argument("--output", default=str(OUT / "profile"))
    p.add_argument("--conditions", nargs="*", default=None)
    p.add_argument("--loads", nargs="*", default=["idle", "medium", "heavy"])
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--threads", type=int, default=2)

    p = sub.add_parser("predictors")
    p.add_argument("--measurements", default=str(OUT / "profile" / "measurements.csv"))

    p = sub.add_parser("val-thresholds")
    p.add_argument("--max-auto-pass-defects", type=float, default=0.05)

    p = sub.add_parser("eval")
    p.add_argument("--conditions", nargs="*", default=["clean", "dark40", "blur3", "noise30", "jpeg20",
                                                       "blur2_dark40", "noise30_jpeg40"])
    p.add_argument("--loads", nargs="*", default=["idle", "heavy"])
    p.add_argument("--deadlines", nargs="*", type=float, default=[40.0, 120.0])
    p.add_argument("--limit", type=int, default=None)

    a = ap.parse_args(argv)
    if a.cmd == "doctor":
        return doctor(a)
    if a.cmd == "extract":
        from .data import extract

        print(extract(Path(a.archive), Path(a.root), ["pcb1"]))
    elif a.cmd == "prepare":
        from .data import prepare

        df = prepare(Path(a.root))
        print(df.groupby(["split", "label"]).size())
    elif a.cmd == "verify-data":
        from .data import verify

        print(verify())
    elif a.cmd == "train":
        import torch

        if a.threads:
            torch.set_num_threads(a.threads)
        from .vision import train

        print(train(a.arch, Path(a.out), a.epochs, a.batch, a.lr, a.seed, a.corrupt_aug, device=a.device))
    elif a.cmd == "export":
        from .vision import export_onnx

        print(export_onnx(Path(a.checkpoint), Path(a.output)))
    elif a.cmd == "quantize":
        from .vision import quantize_int8

        print(quantize_int8(Path(a.source), Path(a.output)))
    elif a.cmd == "freeze-registry":
        from .registry import freeze_registry

        print(freeze_registry())
    elif a.cmd == "profile":
        from .corruptions import PROFILE_CONDITIONS
        from .profile import run_profile

        if a.split == "test":
            sys.exit("refusing to profile the sealed test split; use `eval` after freezing the policy")
        print(run_profile(a.split, Path(a.output), a.conditions or PROFILE_CONDITIONS, a.loads, a.repeats, a.limit,
                          a.threads))
    elif a.cmd == "predictors":
        from .predictors import train_predictors

        rep = train_predictors(Path(a.measurements))
        print({k: rep[k] for k in ("outcome_chosen", "learned_beats_action_only", "outcome_class_counts")})
    elif a.cmd == "val-thresholds":
        from .evaluate import POLICY_DIR, calibrate_thresholds, val_probabilities

        vp = val_probabilities()
        th = calibrate_thresholds(vp, a.max_auto_pass_defects)
        write_json(POLICY_DIR / "thresholds.json", th)
        from .vision import balanced_metrics

        rep = {}
        for act, d in vp.groupby("action"):
            m = balanced_metrics(d.label.to_numpy(), d.prob_defect.to_numpy())
            rep[act] = {**m, "exec_ms_median_python_ort_2threads": float(d.exec_ms.median()),
                        "ba_by_condition": {c: balanced_metrics(g.label.to_numpy(), g.prob_defect.to_numpy())["ba"]
                                            for c, g in d.groupby("condition")}}
        write_json(OUT / "models" / "val_report.json", {"split": "val", "note": "all 13 profile conditions, threshold 0.5",
                                                         "actions": rep})
        for act, m in rep.items():
            print(f"{act:16s} BA {m['ba']:.3f} recall {m['recall']:.3f} spec {m['specificity']:.3f} "
                  f"exec {m['exec_ms_median_python_ort_2threads']:.1f} ms")
        print(th)
    elif a.cmd == "eval":
        from .evaluate import run_test_eval
        from .profile import LOADS

        s = run_test_eval(a.conditions, {k: LOADS[k] for k in a.loads}, a.deadlines, limit=a.limit)
        for p, m in s["overall"].items():
            print(f"{p:26s} FA {m['false_accept_rate']:.3f} FR {m['false_reject_rate']:.3f} cov {m['coverage']:.3f} "
                  f"p50 {m['latency_p50_ms']:.1f} p95 {m['latency_p95_ms']:.1f}")


if __name__ == "__main__":
    main()
