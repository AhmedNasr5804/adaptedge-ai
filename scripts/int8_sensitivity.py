"""Second INT8 diagnostic (VALIDATION split only): exclude groups of Conv nodes from quantization."""
import sys
from pathlib import Path

import numpy as np
import onnx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from int8_variants import SRC, TMP, ba, calib, probs, val_set  # noqa: E402
from adaptedge.common import MODELS, now_iso, read_json, write_json  # noqa: E402
from adaptedge.vision import _CalibReader  # noqa: E402
from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static  # noqa: E402

pre = TMP / "pre.onnx"
m = onnx.load(str(pre))
convs = [n for n in m.graph.node if n.op_type == "Conv"]
dw = [n.name for n in convs if any(a.name == "group" and a.i > 1 for a in n.attribute)]
se = [n.name for n in convs if "fc" in n.name.lower() or "squeeze" in n.name.lower() or "/avgpool" in n.name.lower()]
first_last = [convs[0].name, convs[-1].name] + [n.name for n in m.graph.node if n.op_type in ("Gemm", "MatMul")]
print("convs", len(convs), "depthwise", len(dw), "se", len(se))
X, y = val_set(); p32 = probs(SRC, X); A = calib()
variants = {"excl_depthwise": dw, "excl_se": se, "excl_first_last": first_last, "excl_dw_se_fl": sorted(set(dw + se + first_last))}
res = {}
for name, excl in variants.items():
    out = TMP / f"{name}.onnx"
    quantize_static(str(pre), str(out), _CalibReader(list(A)), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, calibrate_method=CalibrationMethod.MinMax,
                    nodes_to_exclude=excl)
    p = probs(out, X)
    res[name] = {"excluded": len(excl), "ba": ba(p, y), "mean_abs_prob_diff": float(np.abs(p - p32).mean()), "bytes": out.stat().st_size}
    print(name, res[name], flush=True)
prev = read_json(MODELS / "int8_variants.json")
prev["sensitivity"] = res; prev["sensitivity_at"] = now_iso()
write_json(MODELS / "int8_variants.json", prev)
