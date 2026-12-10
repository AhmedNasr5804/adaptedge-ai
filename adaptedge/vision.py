"""WP2: transfer-learned classifiers, ONNX export with parity check, static QDQ INT8."""
from __future__ import annotations

import csv
import time
from pathlib import Path

import cv2
import numpy as np

from .common import IMAGENET_MEAN, IMAGENET_STD, MODELS, OUT, SEED, now_iso, seed_everything, sha256_file, write_json
from .corruptions import PROFILE_CONDITIONS, apply_condition, apply_random_training_corruption
from .data import load_cached, load_manifest

ARCH_SIZE = {"mobilenet": 224, "resnet18": 384}


def build_model(arch: str, pretrained: bool = True):
    import torch.nn as nn
    import torchvision.models as tvm

    if arch == "mobilenet":
        m = tvm.mobilenet_v3_small(weights=tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, 2)
    elif arch == "resnet18":
        m = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, 2)
    else:
        raise ValueError(arch)
    return m


def _norm_batch(imgs_u8: np.ndarray) -> np.ndarray:
    x = imgs_u8.astype(np.float32) / 255.0
    x = (x - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def _resize(img: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)


def balanced_metrics(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> dict:
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tpr = tp / max(tp + fn, 1)
    tnr = tn / max(tn + fp, 1)
    return {"ba": (tpr + tnr) / 2, "recall": tpr, "specificity": tnr, "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def build_eval_set(split: str, size: int, conditions=PROFILE_CONDITIONS):
    df = load_manifest(split)
    imgs, ys, conds = [], [], []
    for _, r in df.iterrows():
        base = load_cached(r)
        for c in conditions:
            imgs.append(_resize(apply_condition(base, r.image_id, c), size))
            ys.append(int(r.label))
            conds.append(c)
    return np.stack(imgs), np.array(ys), np.array(conds)


def torch_probs(model, imgs_u8: np.ndarray, device, batch: int = 64) -> np.ndarray:
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(imgs_u8), batch):
            x = torch.from_numpy(_norm_batch(imgs_u8[i : i + batch])).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(x)
            out.append(torch.softmax(logits.float(), 1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def train(arch: str, out_dir: Path, epochs: int, batch: int, lr: float, seed: int = SEED, corrupt_aug: bool = False,
          run_name: str | None = None, device: str = "cuda") -> dict:
    import torch
    import torch.nn as nn

    seed_everything(seed)
    torch.backends.cudnn.benchmark = True
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    size = ARCH_SIZE[arch]
    out_dir.mkdir(parents=True, exist_ok=True)
    run_name = run_name or out_dir.name

    tr = load_manifest("train")
    train_imgs = [load_cached(r) for _, r in tr.iterrows()]
    train_y = tr.label.to_numpy()
    n0, n1 = (train_y == 0).sum(), (train_y == 1).sum()
    w = torch.tensor([len(train_y) / (2 * n0), len(train_y) / (2 * n1)], dtype=torch.float32, device=dev)

    t0 = time.time()
    val_x, val_y, val_c = build_eval_set("val", size)
    print(f"[{run_name}] val set {val_x.shape} built in {time.time()-t0:.1f}s", flush=True)

    model = build_model(arch).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps_per_epoch = int(np.ceil(len(train_imgs) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_epoch, pct_start=0.15)
    crit = nn.CrossEntropyLoss(weight=w)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    rng = np.random.default_rng(seed)

    hist, best, best_state = [], None, None
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(train_imgs))
        losses = []
        te = time.time()
        for s in range(steps_per_epoch):
            idx = perm[s * batch : (s + 1) * batch]
            xs = []
            for i in idx:
                im = train_imgs[i]
                if rng.random() < 0.5:
                    im = im[:, ::-1]
                if rng.random() < 0.5:
                    im = im[::-1, :]
                im = np.ascontiguousarray(im)
                if corrupt_aug:
                    im = apply_random_training_corruption(im, rng)
                xs.append(_resize(im, size))
            x = torch.from_numpy(_norm_batch(np.stack(xs))).to(dev)
            y = torch.from_numpy(train_y[idx]).long().to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(float(loss))
        train_loss = float(np.mean(losses))
        if not np.isfinite(train_loss):
            raise RuntimeError("non-finite training loss")
        p = torch_probs(model, val_x, dev)
        per_cond = {c: balanced_metrics(val_y[val_c == c], p[val_c == c])["ba"] for c in PROFILE_CONDITIONS}
        mean_ba = float(np.mean(list(per_cond.values())))
        clean = balanced_metrics(val_y[val_c == "clean"], p[val_c == "clean"])
        eps = 1e-6
        val_loss = float(-np.mean(val_y * np.log(p + eps) + (1 - val_y) * np.log(1 - p + eps)))
        row = {"epoch": ep, "train_loss": train_loss, "val_loss": val_loss, "val_ba_mean13": mean_ba,
               "val_ba_clean": clean["ba"], "val_recall_clean": clean["recall"], "secs": time.time() - te}
        hist.append(row)
        print(f"[{run_name}] ep {ep:02d} loss {train_loss:.4f} val_loss {val_loss:.4f} BA13 {mean_ba:.4f} BAclean {clean['ba']:.4f} ({row['secs']:.1f}s)", flush=True)
        key = (mean_ba, -val_loss)
        if best is None or key > best[0]:
            best = (key, ep)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    import torch as _t

    _t.save({"arch": arch, "size": size, "state_dict": best_state, "epoch": best[1], "seed": seed,
             "corrupt_aug": corrupt_aug}, out_dir / "best.pt")
    with open(out_dir / "history.csv", "w", newline="") as f:
        wri = csv.DictWriter(f, fieldnames=list(hist[0].keys()))
        wri.writeheader()
        wri.writerows(hist)
    best_row = hist[best[1] - 1]
    # per-condition validation report for the selected checkpoint
    model.load_state_dict(best_state)
    p = torch_probs(model, val_x, dev)
    per_cond = {c: balanced_metrics(val_y[val_c == c], p[val_c == c]) for c in PROFILE_CONDITIONS}
    summary = {
        "run": run_name, "arch": arch, "size": size, "seed": seed, "corrupt_aug": corrupt_aug, "epochs": epochs,
        "batch": batch, "lr": lr, "device": str(dev), "best_epoch": best[1],
        "val_ba_mean13": best_row["val_ba_mean13"], "val_ba_clean": best_row["val_ba_clean"],
        "val_recall_clean": best_row["val_recall_clean"], "val_loss": best_row["val_loss"],
        "train_images": len(train_imgs), "train_pos": int(n1), "val_images": int(len(val_y) / len(PROFILE_CONDITIONS)),
        "finished_at": now_iso(), "checkpoint_sha256": sha256_file(out_dir / "best.pt"),
        "selection_rule": "max mean validation balanced accuracy over the 13 profile conditions; tie -> lower val loss",
    }
    write_json(out_dir / "summary.json", {**summary, "per_condition": per_cond})
    runs_csv = OUT / "runs.csv"
    new = not runs_csv.exists()
    with open(runs_csv, "a", newline="") as f:
        wri = csv.DictWriter(f, fieldnames=list(summary.keys()))
        if new:
            wri.writeheader()
        wri.writerow(summary)
    return summary


def load_checkpoint(path: Path):
    import torch

    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build_model(ck["arch"], pretrained=False)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck


def export_onnx(ckpt: Path, out: Path) -> dict:
    import onnx
    import onnxruntime as ort
    import torch

    model, ck = load_checkpoint(ckpt)
    size = ck["size"]
    out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 3, size, size)
    torch.onnx.export(model, dummy, str(out), input_names=["input"], output_names=["logits"], opset_version=17,
                      dynamo=False)
    onnx.checker.check_model(onnx.load(str(out)))

    # parity on real validation inputs (clean + 3 disturbances)
    val_x, _, _ = build_eval_set("val", size, conditions=["clean", "dark40", "blur2", "noise15"])
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    max_abs, ok_all = 0.0, True
    for i in range(0, len(val_x)):
        x = _norm_batch(val_x[i : i + 1])
        with torch.no_grad():
            a = model(torch.from_numpy(x)).numpy()
        b = sess.run(None, {"input": x})[0]
        max_abs = max(max_abs, float(np.abs(a - b).max()))
        ok_all &= bool(np.allclose(a, b, atol=1e-4, rtol=1e-3))
    rep = {"onnx": out.name, "arch": ck["arch"], "size": size, "opset": 17, "input": [1, 3, size, size],
           "parity_samples": int(len(val_x)), "parity_max_abs_diff": max_abs, "parity_pass": ok_all,
           "atol": 1e-4, "rtol": 1e-3, "sha256": sha256_file(out), "checkpoint": ckpt.resolve().relative_to(OUT.parent).as_posix(),
           "checkpoint_epoch": ck["epoch"], "exported_at": now_iso()}
    write_json(out.with_suffix(".json"), rep)
    if not ok_all:
        raise RuntimeError(f"ONNX parity failed: max abs diff {max_abs}")
    return rep


class _CalibReader:
    def __init__(self, arrays):
        self.it = iter([{"input": a} for a in arrays])

    def get_next(self):
        return next(self.it, None)


def quantize_int8(src: Path, out: Path, count: int = 128) -> dict:
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    size = 224
    tr = load_manifest("train")
    rng = np.random.default_rng(SEED)
    pick = tr.iloc[rng.permutation(len(tr))[:count]]
    arrays = []
    for k, (_, r) in enumerate(pick.iterrows()):
        im = load_cached(r)
        if k % 2 == 1:  # half the calibration images carry a deterministic disturbance
            im = apply_condition(im, r.image_id, PROFILE_CONDITIONS[1 + (k // 2) % 12])
        arrays.append(_norm_batch(_resize(im, size)[None]))
    pre = out.with_name(out.stem + "_pre.onnx")
    quant_pre_process(str(src), str(pre))
    quantize_static(str(pre), str(out), _CalibReader(arrays), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax)
    pre.unlink(missing_ok=True)
    rep = {"onnx": out.name, "source": src.name, "format": "QDQ", "per_channel": True, "activations": "QInt8",
           "weights": "QInt8", "calibration_images": count, "calibration_source": "train split, half disturbed",
           "sha256": sha256_file(out), "quantized_at": now_iso()}
    write_json(out.with_suffix(".json"), rep)
    return rep
