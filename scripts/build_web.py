"""Copy frozen artifacts into web/ (models, predictors, policy, demo images, results). No secrets."""
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from adaptedge.common import OUT, read_json, write_json  # noqa: E402
from adaptedge.data import load_manifest  # noqa: E402

WEB = ROOT / "web"


def main():
    (WEB / "models").mkdir(parents=True, exist_ok=True)
    (WEB / "data" / "demo").mkdir(parents=True, exist_ok=True)
    reg = read_json(OUT / "models" / "registry.json")
    for f in {a["model_file"] for a in reg["actions"]}:
        shutil.copy2(OUT / "models" / f, WEB / "models" / f)
    shutil.copy2(OUT / "models" / "registry.json", WEB / "data" / "registry.json")
    # The page runs policy v2 (post-test latency-table fix, validated on the validation split only);
    # the sealed test numbers on the Results tab are for v1. See docs/LIMITATIONS.md item 17.
    ver = os.environ.get("ADAPTEDGE_WEB_POLICY", "v2")
    pred_dir, pol_dir = (OUT / "predictors_v2", OUT / "policy_v2") if ver == "v2" else (OUT / "predictors", OUT / "policy")
    for f in ("outcome.json", "latency.json"):
        shutil.copy2(pred_dir / f, WEB / "data" / f)
    pol = read_json(pol_dir / "policy.json")
    pol["version"] = ver
    pol["policy_sha256"] = read_json(pol_dir / "policy_hash.json")["policy_sha256"]
    pol["version_note"] = ("v2: latency lookup table fixed after the sealed test (log-spaced grid); validated on the validation "
                           "split only. Results-tab test numbers are for v1.") if ver == "v2" else "v1: the policy evaluated on the sealed test split."
    write_json(WEB / "data" / "policy.json", pol)

    # demo set: validation split only (never test), deterministic choice: 7 normal + 3 anomalous by sorted id
    val = load_manifest("val").sort_values("image_id")
    pick = list(val[val.label == 0].image_id[:7]) + list(val[val.label == 1].image_id[:3])
    items = []
    for _, r in val[val.image_id.isin(pick)].iterrows():
        dst = WEB / "data" / "demo" / f"{r.image_id}.png"
        shutil.copy2(ROOT / r.cache_path, dst)
        items.append({"id": r.image_id, "file": dst.name, "label": int(r.label), "split": "val"})
    items.sort(key=lambda d: (d["label"], d["id"]))
    write_json(WEB / "data" / "demo.json", {"items": items, "source": "VisA pcb1, validation split, 512x512",
                                            "license": "CC BY 4.0 (Amazon Science)"})

    res_src = OUT / "eval" / "web_results.json"
    if res_src.exists():
        (WEB / "results").mkdir(exist_ok=True)
        r = read_json(res_src)
        for p in r.get("plots", []):
            shutil.copy2(OUT / "eval" / Path(p["file"]).name, WEB / "results" / Path(p["file"]).name)
        write_json(WEB / "data" / "results.json", r)
    ex = OUT / "llm" / "llm_examples.json"
    if ex.exists():
        shutil.copy2(ex, WEB / "data" / "llm_examples.json")
    for f in ("timings.json", "scenario.json"):
        if (ROOT / "tour" / f).exists():
            (WEB / "tour").mkdir(exist_ok=True)
            shutil.copy2(ROOT / "tour" / f, WEB / "tour" / f)
    # safety: never ship secrets
    for p in WEB.rglob("*"):
        if p.is_file() and p.suffix in (".json", ".js", ".html") and "AIza" in p.read_text(errors="ignore"):
            raise SystemExit(f"possible API key in {p}")
    print("web/ built:", len(items), "demo images")


if __name__ == "__main__":
    main()
