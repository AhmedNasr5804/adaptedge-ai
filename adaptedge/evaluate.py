"""Verifier thresholds (validation split), policy freeze, and WP6 sealed test evaluation."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .agent import Agent, PolicyConfig, config_dict
from .common import MODELS, OUT, SEED, env_info, now_iso, read_json, sha256_file, stable_seed, write_json
from .corruptions import PROFILE_CONDITIONS, apply_condition
from .data import load_cached, load_manifest
from .predictors import PRED_DIR, Predictors
from .registry import ACTION_IDS, Executor, perceive
from .workload import Workload, idle_probe_ms, load_probe

POLICY_DIR = OUT / "policy"
EVAL_DIR = OUT / "eval"


def val_probabilities(threads: int = 2) -> pd.DataFrame:
    """Run all four ONNX actions on val x 13 conditions (CPU ORT). Used for thresholds and the INT8 report."""
    ex = Executor(threads=threads)
    rows = []
    for _, r in load_manifest("val").iterrows():
        base = load_cached(r)
        for c in PROFILE_CONDITIONS:
            img = apply_condition(base, r.image_id, c)
            for a in ACTION_IDS:
                res = ex.run(a, img)
                rows.append({"image_id": r.image_id, "label": int(r.label), "condition": c, "action": a,
                             "prob_defect": res["prob_defect"], "exec_ms": res["exec_ms"]})
    df = pd.DataFrame(rows)
    POLICY_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(POLICY_DIR / "val_probs.csv", index=False)
    return df


def calibrate_thresholds(df: pd.DataFrame, max_auto_pass_defects: float = 0.05) -> dict:
    """Per action: DEFECT if p >= 0.5; PASS if p <= t_pass, where t_pass is the largest value (<= 0.5) whose
    share of validation defects auto-passed is <= max_auto_pass_defects. Between them: AMBIGUOUS."""
    out = {}
    for a in ACTION_IDS:
        d = df[df.action == a]
        pos = np.sort(d[d.label == 1].prob_defect.to_numpy())
        neg = d[d.label == 0].prob_defect.to_numpy()
        grid = np.unique(np.concatenate([[0.0], pos, [0.5]]))
        best = 0.0
        for t in grid[grid <= 0.5]:
            if (pos <= t).mean() <= max_auto_pass_defects:
                best = float(t)
        # a value just below the next positive score keeps the rule strict
        out[a] = {"pass": best, "defect": 0.5,
                  "val_defect_auto_pass_rate": float((pos <= best).mean()),
                  "val_normal_auto_pass_rate": float((neg <= best).mean()),
                  "val_normal_ambiguous_rate": float(((neg > best) & (neg < 0.5)).mean()),
                  "val_recall_at_0_5": float((pos >= 0.5).mean()),
                  "val_specificity_at_0_5": float((neg < 0.5).mean()),
                  "val_n_pos": int(len(pos)), "val_n_neg": int(len(neg))}
    return out


def freeze_policy(cfg: PolicyConfig, policy_dir: Path = POLICY_DIR, pred_dir: Path = PRED_DIR) -> dict:
    policy_dir.mkdir(parents=True, exist_ok=True)
    pol = {"frozen_at": now_iso(), "config": config_dict(cfg),
           "registry_sha256": sha256_file(MODELS / "registry.json"),
           "outcome_predictor_sha256": sha256_file(pred_dir / "outcome.json"),
           "latency_predictor_sha256": sha256_file(pred_dir / "latency.json")}
    write_json(policy_dir / "policy.json", pol)
    pol["policy_sha256"] = sha256_file(policy_dir / "policy.json")
    write_json(policy_dir / "policy_hash.json", {"policy_sha256": pol["policy_sha256"], "at": now_iso()})
    return pol


def load_policy(policy_dir: Path = POLICY_DIR) -> PolicyConfig:
    pol = read_json(policy_dir / "policy.json")
    return PolicyConfig(**pol["config"])


# ----------------------------------------------------------------------------- baselines

def run_fixed(ex, action, img):
    res = ex.run(action, img)
    return ("DEFECT" if res["prob_defect"] >= 0.5 else "PASS"), [action], res["prob_defect"]


def run_cascade(ex, img, t_pass):
    r1 = ex.run("fast_fp32", img)
    p = r1["prob_defect"]
    if p >= 0.5:
        return "DEFECT", ["fast_fp32"], p
    if p <= t_pass:
        return "PASS", ["fast_fp32"], p
    r2 = ex.run("highres_resnet", img)
    return ("DEFECT" if r2["prob_defect"] >= 0.5 else "PASS"), ["fast_fp32", "highres_resnet"], r2["prob_defect"]


# ----------------------------------------------------------------------------- sealed evaluation

def run_test_eval(conditions: list[str], loads: dict, deadlines: list[float], threads: int = 2,
                  limit: int | None = None, split: str = "test", out_dir: Path = EVAL_DIR,
                  policy_dir: Path = POLICY_DIR, pred_dir: Path | None = None) -> dict:
    global EVAL_DIR
    pol_hash = read_json(policy_dir / "policy_hash.json")["policy_sha256"]
    assert sha256_file(policy_dir / "policy.json") == pol_hash, "policy changed after freezing"
    cfg = load_policy(policy_dir)
    EVAL_DIR = out_dir
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    if split == "test":
        marker = EVAL_DIR / "TEST_ACCESS_LOG.json"
        log = read_json(marker) if marker.exists() else []
        log.append({"at": now_iso(), "policy_sha256": pol_hash, "note": "sealed test split accessed for WP6"})
        write_json(marker, log)

    df = load_manifest(split)
    if limit:
        df = df.iloc[:limit]
    samples = []
    for _, r in df.iterrows():
        base = load_cached(r)
        for c in conditions:
            samples.append((r, c, apply_condition(base, r.image_id, c)))
    ex = Executor(threads=threads)
    agent = Agent(Predictors(pred_dir) if pred_dir else Predictors(), ex, cfg)
    agent.idle_probe_ms = idle_probe_ms()
    t_pass_fast = cfg.thresholds["fast_fp32"]["pass"]
    policies = ["always_fast_fp32", "always_fast_int8", "always_enhanced", "always_highres", "cascade_fast_to_highres"] + \
               [f"adaptedge@{int(d)}ms" for d in deadlines]
    rows, traces = [], []
    t_all = time.time()
    rng = np.random.default_rng(stable_seed(SEED, "test-eval"))
    for lv, (workers, duty) in loads.items():
        with Workload(workers, duty):
            tb = time.time()
            for k in rng.permutation(len(samples)):
                r, cond, img = samples[k]
                for pi in rng.permutation(len(policies)):
                    pname = policies[pi]
                    c0, t0 = time.process_time(), time.perf_counter()
                    trace = None
                    if pname.startswith("adaptedge"):
                        dl = float(pname.split("@")[1][:-2])
                        trace = agent.inspect(img, dl)
                        verdict, acts, prob = trace["verdict"], trace["actions_executed"], trace["final_prob"]
                    elif pname == "cascade_fast_to_highres":
                        verdict, acts, prob = run_cascade(ex, img, t_pass_fast)
                    else:
                        a = {"always_fast_fp32": "fast_fp32", "always_fast_int8": "fast_int8",
                             "always_enhanced": "enhanced_fast", "always_highres": "highres_resnet"}[pname]
                        verdict, acts, prob = run_fixed(ex, a, img)
                    ms = (time.perf_counter() - t0) * 1e3
                    cpu = (time.process_time() - c0) * 1e3
                    rows.append({"image_id": r.image_id, "label": int(r.label), "condition": cond, "load_level": lv,
                                 "policy": pname, "verdict": verdict, "actions": "+".join(acts), "n_actions": len(acts),
                                 "final_prob": prob, "latency_ms": ms, "process_cpu_ms": cpu,
                                 "reason_codes": "|".join(trace["reason_codes"]) if trace else ""})
                    if trace is not None:
                        traces.append({"image_id": r.image_id, "label": int(r.label), "condition": cond,
                                       "load_level": lv, "policy": pname, **trace})
            print(f"[eval] load {lv}: {len(samples)} samples x {len(policies)} policies in {time.time()-tb:.0f}s",
                  flush=True)
    ep = pd.DataFrame(rows)
    ep.to_csv(EVAL_DIR / "episodes.csv", index=False)
    with open(EVAL_DIR / "traces.jsonl", "w", encoding="utf-8") as f:
        for t in traces:
            f.write(json.dumps(t, default=float) + "\n")
    deadline_for = {p: (float(p.split("@")[1][:-2]) if "@" in p else None) for p in policies}
    summary = summarize(ep, deadline_for, deadlines)
    meta = {"finished_at": now_iso(), "split": split, "policy_sha256": pol_hash, "conditions": conditions,
            "loads": loads, "deadlines_ms": deadlines, "images": int(len(df)), "defects": int(df.label.sum()),
            "episodes": int(len(ep)), "elapsed_min": (time.time() - t_all) / 60, "threads": threads,
            "env": env_info(), "episodes_sha256": sha256_file(EVAL_DIR / "episodes.csv")}
    write_json(EVAL_DIR / "eval_run.json", meta)
    write_json(EVAL_DIR / "summary.json", summary)
    plots(ep, summary, split)
    return summary


def _metrics(d: pd.DataFrame) -> dict:
    pos, neg = d[d.label == 1], d[d.label == 0]
    auto = d[d.verdict != "REVIEW"]
    return {
        "n": int(len(d)),
        "false_accept_rate": float((pos.verdict == "PASS").mean()) if len(pos) else float("nan"),
        "defect_caught_auto": float((pos.verdict == "DEFECT").mean()) if len(pos) else float("nan"),
        "defect_review_rate": float((pos.verdict == "REVIEW").mean()) if len(pos) else float("nan"),
        "false_reject_rate": float((neg.verdict == "DEFECT").mean()) if len(neg) else float("nan"),
        "coverage": float(len(auto) / len(d)),
        "selective_error": float(((auto.label == 1) & (auto.verdict == "PASS") | (auto.label == 0) & (auto.verdict == "DEFECT")).mean()) if len(auto) else float("nan"),
        "latency_p50_ms": float(d.latency_ms.median()),
        "latency_p95_ms": float(d.latency_ms.quantile(0.95)),
        "latency_mean_ms": float(d.latency_ms.mean()),
        "cpu_ms_mean": float(d.process_cpu_ms.mean()),
    }


def _bootstrap(d: pd.DataFrame, keys, reps: int = 500) -> dict:
    rng = np.random.default_rng(SEED)
    ids = d.image_id.unique()
    by = {i: g for i, g in d.groupby("image_id")}
    vals = {k: [] for k in keys}
    for _ in range(reps):
        pick = rng.choice(ids, size=len(ids), replace=True)
        bd = pd.concat([by[i] for i in pick])
        m = _metrics(bd)
        for k in keys:
            vals[k].append(m[k])
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in vals.items()}


def summarize(ep: pd.DataFrame, deadline_for: dict, deadlines: list[float]) -> dict:
    keys = ["false_accept_rate", "defect_caught_auto", "defect_review_rate", "false_reject_rate", "coverage",
            "latency_p50_ms", "latency_p95_ms", "latency_mean_ms"]
    out = {"overall": {}, "by_load": {}, "by_condition": {}, "deadline_violation": {}, "adaptedge_actions": {}}
    for p, d in ep.groupby("policy"):
        m = _metrics(d)
        m["ci95"] = _bootstrap(d, keys)
        out["overall"][p] = m
        out["by_load"][p] = {lv: _metrics(g) for lv, g in d.groupby("load_level")}
        out["by_condition"][p] = {c: _metrics(g) for c, g in d.groupby("condition")}
        # deadline violations: every policy is judged against each AdaptEdge deadline
        out["deadline_violation"][p] = {f"{int(dl)}ms": float((d.latency_ms > dl).mean()) for dl in deadlines}
        if p.startswith("adaptedge"):
            out["adaptedge_actions"][p] = d.actions.value_counts(normalize=True).round(4).to_dict()
    out["notes"] = ("CI: 95% cluster bootstrap over test source images (500 reps). Disturbed copies and load levels "
                    "are not independent boards. Latency includes all agent overhead (perception, probe, planning).")
    return out


def plots(ep: pd.DataFrame, summary: dict, split: str = "test"):
    tag = "Test split (sealed)" if split == "test" else f"{split.capitalize()} split (NOT test)"
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ov = summary["overall"]
    names = list(ov.keys())
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for n in names:
        m = ov[n]
        ax.errorbar(m["latency_mean_ms"], 100 * m["false_accept_rate"],
                    yerr=[[100 * (m["false_accept_rate"] - m["ci95"]["false_accept_rate"][0])],
                          [100 * (m["ci95"]["false_accept_rate"][1] - m["false_accept_rate"])]],
                    fmt="o", capsize=3, color="#0f766e" if n.startswith("adaptedge") else "#64748b")
        ax.annotate(f"{n}\ncov {100*m['coverage']:.0f}%", (m["latency_mean_ms"], 100 * m["false_accept_rate"]),
                    fontsize=7, xytext=(5, 4), textcoords="offset points")
    ax.set_xlabel("mean end-to-end latency per board (ms, measured)")
    ax.set_ylabel("false-accept rate (% of defective boards auto-PASSed)")
    ax.set_title(f"{tag}: risk vs latency, all conditions and loads", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(EVAL_DIR / "risk_vs_latency.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    loads = sorted(ep.load_level.unique(), key=lambda s: ["idle", "medium", "heavy"].index(s) if s in ["idle", "medium", "heavy"] else 9)
    w = 0.8 / len(names)
    for i, n in enumerate(names):
        vals = [summary["by_load"][n][lv]["latency_p95_ms"] for lv in loads]
        ax.bar(np.arange(len(loads)) + i * w, vals, w, label=n)
    ax.set_xticks(np.arange(len(loads)) + 0.4 - w / 2)
    ax.set_xticklabels(loads)
    ax.set_ylabel("P95 latency (ms)")
    ax.set_title(f"{tag}: P95 latency by CPU load level (real busy-loop workers)", fontsize=10)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(EVAL_DIR / "p95_by_load.png", dpi=130)
    plt.close(fig)

    ad = ep[ep.policy.str.startswith("adaptedge")]
    if len(ad):
        tab = pd.crosstab([ad.policy, ad.load_level], ad.actions.replace("", "(none: REVIEW)"), normalize="index")
        fig, ax = plt.subplots(figsize=(8.5, 4))
        tab.plot(kind="barh", stacked=True, ax=ax, colormap="tab20")
        ax.set_xlabel("share of boards")
        ax.set_title("AdaptEdge: actions executed per deadline and load (test split)", fontsize=10)
        ax.legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        fig.savefig(EVAL_DIR / "adaptedge_actions.png", dpi=130)
        plt.close(fig)
