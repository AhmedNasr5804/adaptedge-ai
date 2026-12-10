"""Diagnose INT8 accuracy loss on the VALIDATION split and compare static-quantization variants.

Writes outputs/models/int8_variants.json. Test split untouched.
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adaptedge.common import MODELS, now_iso, write_json  # noqa: E402
from adaptedge.corruptions import apply_condition  # noqa: E402
from adaptedge.data import load_cached, load_manifest  # noqa: E402
from adaptedge.vision import _CalibReader, _norm_batch, _resize  # noqa: E402
from adaptedge.vision import quantize_int8  # noqa: E402,F401
from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static  # noqa: E402
from onnxruntime.quantization.shape_inference import quant_pre_process  # noqa: E402

SRC = MODELS / "mobilenet.onnx"
TMP = MODELS / "int8_tmp"; TMP.mkdir(exist_ok=True)
CONDS = ["clean", "dark40", "blur2", "noise15"]


def val_set():
    va = load_manifest("val")
    X, y = [], []
    for _, r in va.iterrows():
        im0 = load_cached(r)
        for c in CONDS:
            im = im0 if c == "clean" else apply_condition(im0, r.image_id, c)
            X.append(_norm_batch(_resize(im, 224)[None])); y.append(int(r.label))
    return X, np.array(y)


def probs(path, X):
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    out = []
    for x in X:
        z = s.run(None, {"input": x})[0][0]
        e = np.exp(z - z.max()); out.append(e[1] / e.sum())
    return np.array(out)


def ba(p, y):
    pred = p >= 0.5
    return float(0.5 * (pred[y == 1].mean() + (~pred[y == 0]).mean()))


def calib(count=128):
    from adaptedge.corruptions import PROFILE_CONDITIONS
    from adaptedge.common import SEED
    tr = load_manifest("train"); rng = np.random.default_rng(SEED)
    pick = tr.iloc[rng.permutation(len(tr))[:count]]
    arr = []
    for k, (_, r) in enumerate(pick.iterrows()):
        im = load_cached(r)
        if k % 2 == 1:
            im = apply_condition(im, r.image_id, PROFILE_CONDITIONS[1 + (k // 2) % 12])
        arr.append(_norm_batch(_resize(im, 224)[None]))
    return arr


if __name__ == "__main__":
    X, y = val_set()
    p32 = probs(SRC, X)
    res = {"fp32": {"ba": ba(p32, y)}}
    print("fp32", res["fp32"])
    pre = TMP / "pre.onnx"; quant_pre_process(str(SRC), str(pre))
    A = calib()
    variants = {
        "s8s8_minmax_all": dict(activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, calibrate_method=CalibrationMethod.MinMax),
        "u8s8_minmax_all": dict(activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, calibrate_method=CalibrationMethod.MinMax),
        "u8s8_minmax_conv_gemm": dict(activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, calibrate_method=CalibrationMethod.MinMax,
                                      op_types_to_quantize=["Conv", "Gemm", "MatMul"]),
        "u8s8_percentile_conv_gemm": dict(activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, calibrate_method=CalibrationMethod.Percentile,
                                          op_types_to_quantize=["Conv", "Gemm", "MatMul"], extra_options={"CalibPercentile": 99.99}),
    }
    for name, kw in variants.items():
        out = TMP / f"{name}.onnx"
        try:
            quantize_static(str(pre), str(out), _CalibReader(list(A)), quant_format=QuantFormat.QDQ, per_channel=True, **kw)
            p = probs(out, X)
            res[name] = {"ba": ba(p, y), "max_abs_prob_diff": float(np.abs(p - p32).max()),
                         "mean_abs_prob_diff": float(np.abs(p - p32).mean()), "bytes": out.stat().st_size}
        except Exception as e:  # noqa: BLE001
            res[name] = {"error": str(e)[:300]}
        print(name, res[name], flush=True)
    write_json(MODELS / "int8_variants.json", {"created_at": now_iso(), "split": "val", "conditions": CONDS, "results": res})
