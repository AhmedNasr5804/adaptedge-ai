"""WP4: learned outcome-risk and latency predictors with grouped CV, sigmoid calibration and baselines.

Outcome target per (state, action): TN / FP / FN / TP of the action's default decision (p >= 0.5).
Pre-action features only: image-quality features (+ action one-hot). Latency features: action one-hot
+ probe_ratio (portable CPU-availability probe). Labels, IDs, condition names, outcomes and timings are
never features (see FORBIDDEN and tests/test_predictors.py).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import OUT, SEED, now_iso, write_json
from .registry import ACTION_IDS

CLASSES = ["TN", "FP", "FN", "TP"]
Q_FEATURES = ["brightness", "contrast", "log_blur", "noise_proxy"]
OUTCOME_FEATURES = Q_FEATURES + [f"a_{a}" for a in ACTION_IDS]
LAT_FEATURES = ["probe_ratio"] + [f"a_{a}" for a in ACTION_IDS]
FORBIDDEN = {"label", "image_id", "condition", "prob_defect", "prediction", "correct", "false_negative",
             "false_positive", "total_ms", "inference_ms", "preprocess_ms", "postprocess_ms", "process_cpu_ms",
             "worker_count", "load_level", "repeat", "split", "group"}
PRED_DIR = OUT / "predictors"


def outcome_class(label, pred):
    return np.where(label == 1, np.where(pred == 1, 3, 2), np.where(pred == 1, 1, 0))


def add_onehot(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for a in ACTION_IDS:
        df[f"a_{a}"] = (df["strategy"] == a).astype(float)
    return df


def grouped_folds(groups: np.ndarray, y_group: dict, k: int = 5, seed: int = SEED):
    """Stratified-by-label grouped folds over source images."""
    from sklearn.model_selection import StratifiedGroupKFold

    sgk = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    yl = np.array([y_group[g] for g in groups])
    return list(sgk.split(np.zeros(len(groups)), yl, groups))


# ----------------------------------------------------------------------------- models

def _lgbm_clf():
    import lightgbm as lgb

    return lgb.LGBMClassifier(objective="multiclass", num_class=4, n_estimators=150, learning_rate=0.05,
                              num_leaves=8, min_child_samples=40, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.9, reg_lambda=1.0, random_state=SEED, verbose=-1)


def _logreg():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


def _interactions(X: pd.DataFrame) -> np.ndarray:
    """Quality features x action one-hot, so a linear model can learn action-specific sensitivity."""
    cols = [X[OUTCOME_FEATURES].to_numpy()]
    for a in ACTION_IDS:
        cols.append(X[Q_FEATURES].to_numpy() * X[[f"a_{a}"]].to_numpy())
    return np.hstack(cols)


class EmpiricalBaseline:
    """Action-only empirical outcome frequencies (with add-one smoothing)."""

    def fit(self, X, y):
        self.p = {}
        for a in ACTION_IDS:
            m = X[f"a_{a}"].to_numpy() == 1
            cnt = np.bincount(y[m], minlength=4) + 1.0
            self.p[a] = cnt / cnt.sum()
        return self

    def predict_proba(self, X):
        out = np.zeros((len(X), 4))
        for a in ACTION_IDS:
            m = X[f"a_{a}"].to_numpy() == 1
            out[m] = self.p[a]
        return out


def _fit_predict(kind, Xtr, ytr, Xte):
    if kind == "baseline":
        return EmpiricalBaseline().fit(Xtr, ytr).predict_proba(Xte)
    if kind == "lgbm":
        m = _lgbm_clf().fit(Xtr[OUTCOME_FEATURES], ytr)
        return _align(m.predict_proba(Xte[OUTCOME_FEATURES]), m.classes_)
    if kind == "logreg":
        m = _logreg().fit(_interactions(Xtr), ytr)
        return _align(m.predict_proba(_interactions(Xte)), m.classes_)
    raise ValueError(kind)


def _align(p, classes):
    out = np.zeros((len(p), 4))
    out[:, classes] = p
    return out


# ----------------------------------------------------------------------------- calibration

class SigmoidCalibrator:
    """One-vs-rest Platt scaling on logit(p_k), then renormalise to sum to one."""

    def fit(self, p, y):
        from sklearn.linear_model import LogisticRegression

        self.coef = []
        for k in range(4):
            z = _logit(p[:, k]).reshape(-1, 1)
            t = (y == k).astype(int)
            if t.min() == t.max():
                self.coef.append((1.0, 0.0))
                continue
            lr = LogisticRegression(C=1e4, max_iter=1000).fit(z, t)
            self.coef.append((float(lr.coef_[0, 0]), float(lr.intercept_[0])))
        return self

    def transform(self, p):
        q = np.column_stack([1 / (1 + np.exp(-(a * _logit(p[:, k]) + b))) for k, (a, b) in enumerate(self.coef)])
        return q / q.sum(1, keepdims=True)


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# ----------------------------------------------------------------------------- metrics

def multiclass_brier(p, y):
    t = np.eye(4)[y]
    return float(((p - t) ** 2).sum(1).mean())


def logloss(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1)).mean())


def ece(prob, event, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    e, rows = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (prob >= lo) & (prob < hi if hi < 1 else prob <= hi)
        if m.sum() == 0:
            continue
        conf, acc = prob[m].mean(), event[m].mean()
        e += m.mean() * abs(conf - acc)
        rows.append({"lo": lo, "hi": hi, "n": int(m.sum()), "mean_pred": float(conf), "observed": float(acc)})
    return float(e), rows


def pinball(y, q, tau):
    u = y - q
    return float(np.mean(np.maximum(tau * u, (tau - 1) * u)))


# ----------------------------------------------------------------------------- training entry point

def train_predictors(meas_path: Path, out_dir: Path = PRED_DIR) -> dict:
    import lightgbm as lgb

    out_dir.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(meas_path)
    assert (m.split == "profile").all(), "predictors may only be fitted on the profile split"
    m = add_onehot(m)
    for f in OUTCOME_FEATURES + LAT_FEATURES:
        assert f not in FORBIDDEN

    # ---------------- outcome model: one row per (image, condition, action); outcomes do not depend on load
    o = m[m.repeat == 0].drop_duplicates(["image_id", "condition", "strategy"]).reset_index(drop=True)
    y = outcome_class(o.label.to_numpy(), o.prediction.to_numpy())
    groups = o.image_id.to_numpy()
    y_group = o.groupby("image_id").label.first().to_dict()
    folds = grouped_folds(groups, y_group)
    for tr, te in folds:
        assert not set(groups[tr]) & set(groups[te]), "group leakage across folds"

    cv = {}
    oof_store = {}
    for kind in ["baseline", "logreg", "lgbm"]:
        oof_raw = np.zeros((len(o), 4))
        oof_cal = np.zeros((len(o), 4))
        for tr, te in folds:
            Xtr, Xte = o.iloc[tr], o.iloc[te]
            oof_raw[te] = _fit_predict(kind, Xtr, y[tr], Xte)
            if kind == "baseline":
                oof_cal[te] = oof_raw[te]
                continue
            # nested grouped CV inside the training fold for the calibration map
            inner = grouped_folds(groups[tr], y_group, k=4)
            inner_raw = np.zeros((len(tr), 4))
            for itr, ite in inner:
                inner_raw[ite] = _fit_predict(kind, Xtr.iloc[itr], y[tr][itr], Xtr.iloc[ite])
            cal = SigmoidCalibrator().fit(inner_raw, y[tr])
            oof_cal[te] = cal.transform(oof_raw[te])
        res = {}
        for tag, p in (("raw", oof_raw), ("calibrated", oof_cal)):
            e_fn, rel_fn = ece(p[:, 2], (y == 2).astype(float))
            e_fp, rel_fp = ece(p[:, 1], (y == 1).astype(float))
            res[tag] = {"logloss": logloss(p, y), "brier": multiclass_brier(p, y), "ece_fn": e_fn, "ece_fp": e_fp,
                        "reliability_fn": rel_fn, "reliability_fp": rel_fp}
        cv[kind] = res
        oof_store[kind] = oof_cal

    best_kind = min(["logreg", "lgbm"], key=lambda k: cv[k]["calibrated"]["logloss"])
    beats = cv[best_kind]["calibrated"]["logloss"] < cv["baseline"]["calibrated"]["logloss"]
    chosen = best_kind if beats else "baseline"

    # final model on all profile rows; calibration map from full OOF raw scores
    export = {"classes": CLASSES, "features": OUTCOME_FEATURES, "kind": chosen}
    if chosen == "baseline":
        b = EmpiricalBaseline().fit(o, y)
        export["baseline"] = {a: b.p[a].tolist() for a in ACTION_IDS}
    else:
        oof_raw = np.zeros((len(o), 4))
        for tr, te in folds:
            oof_raw[te] = _fit_predict(chosen, o.iloc[tr], y[tr], o.iloc[te])
        cal = SigmoidCalibrator().fit(oof_raw, y)
        export["calibration"] = cal.coef
        if chosen == "lgbm":
            clf = _lgbm_clf().fit(o[OUTCOME_FEATURES], y)
            clf.booster_.save_model(str(out_dir / "outcome_lgbm.txt"))
            export["lgbm"] = _dump_trees(clf.booster_)
        else:
            pipe = _logreg().fit(_interactions(o), y)
            sc, lr = pipe.steps[0][1], pipe.steps[1][1]
            export["logreg"] = {"mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(), "coef": lr.coef_.tolist(),
                                "intercept": lr.intercept_.tolist(), "classes": lr.classes_.tolist(),
                                "design": "OUTCOME_FEATURES + Q_FEATURES*onehot(action) in ACTION_IDS order"}
    # conservative margin for the risk upper bound: calibrated ECE of the FN event
    export["risk_margin_fn"] = cv[chosen]["calibrated"]["ece_fn"]
    write_json(out_dir / "outcome.json", export)

    # ---------------- latency quantiles + CPU cost
    lat_rows = m.reset_index(drop=True)
    yl = lat_rows.total_ms.to_numpy()
    lg = lat_rows.image_id.to_numpy()
    lfolds = grouped_folds(lg, y_group)
    lat_cv = {}
    preds = {}
    for tau in (0.5, 0.95):
        oof = np.zeros(len(lat_rows))
        base = np.zeros(len(lat_rows))
        for tr, te in lfolds:
            reg = _lgbm_quantile(tau).fit(lat_rows.iloc[tr][LAT_FEATURES], yl[tr])
            oof[te] = reg.predict(lat_rows.iloc[te][LAT_FEATURES])
            for a in ACTION_IDS:
                mt = (lat_rows.iloc[tr].strategy == a).to_numpy()
                me = (lat_rows.iloc[te].strategy == a).to_numpy()
                base[te[me]] = np.quantile(yl[tr][mt], tau)
        preds[tau] = oof
        lat_cv[f"q{int(tau*100)}"] = {
            "pinball_learned": pinball(yl, oof, tau), "pinball_action_only": pinball(yl, base, tau),
            "coverage_learned": float((yl <= oof).mean()), "coverage_action_only": float((yl <= base).mean()),
            "mae_learned": float(np.abs(yl - oof).mean()), "mae_action_only": float(np.abs(yl - base).mean()),
        }
        per = {}
        for a in ACTION_IDS:
            for lv in sorted(lat_rows.load_level.unique()):
                mm = ((lat_rows.strategy == a) & (lat_rows.load_level == lv)).to_numpy()
                per[f"{a}/{lv}"] = {"coverage": float((yl[mm] <= oof[mm]).mean()), "n": int(mm.sum())}
        lat_cv[f"q{int(tau*100)}"]["by_action_load"] = per
    lat_export = {"features": LAT_FEATURES, "units": "ms", "machine": "profiling host (see profile run.json)"}
    for tau in (0.5, 0.95):
        reg = _lgbm_quantile(tau).fit(lat_rows[LAT_FEATURES], yl)
        lat_export[f"q{int(tau*100)}"] = _dump_trees(reg.booster_)
    idle = lat_rows[lat_rows.load_level == "idle"]
    lat_export["idle_p50_by_action"] = idle.groupby("strategy").total_ms.median().to_dict()
    lat_export["probe_ratio_range"] = [float(lat_rows.probe_ratio.min()), float(lat_rows.probe_ratio.max())]
    # recorded telemetry per load level (used by the web page's clearly labelled "replay recorded load" mode)
    lat_export["probe_ratio_by_load"] = {lv: {"p50": float(g.probe_ratio.median()), "p90": float(g.probe_ratio.quantile(0.9)),
                                              "workers": int(g.worker_count.iloc[0]), "n": int(len(g))}
                                         for lv, g in lat_rows.groupby("load_level")}
    lat_export["total_ms_p50_by_action_load"] = {f"{a}/{lv}": float(g.total_ms.median())
                                                 for (a, lv), g in lat_rows.groupby(["strategy", "load_level"])}
    cpu = m.groupby("strategy").process_cpu_ms.mean().to_dict()
    lat_export["cpu_ms_mean_by_action"] = cpu
    write_json(out_dir / "latency.json", lat_export)

    report = {
        "created_at": now_iso(), "measurements": meas_path.resolve().relative_to(OUT.parent).as_posix(),
        "outcome_rows": int(len(o)), "outcome_groups": int(len(set(groups))),
        "outcome_class_counts": {c: int((y == i).sum()) for i, c in enumerate(CLASSES)},
        "outcome_cv": cv, "outcome_chosen": chosen, "learned_beats_action_only": bool(beats),
        "latency_rows": int(len(lat_rows)), "latency_cv": lat_cv, "cpu_ms_mean_by_action": cpu,
        "cv": "5-fold StratifiedGroupKFold by source image; calibration fitted with nested 4-fold grouped CV",
        "leakage_checks": {"forbidden_features_absent": True, "group_disjoint_folds": True},
    }
    write_json(out_dir / "report.json", report)
    _plots(o, y, oof_store, chosen, out_dir)
    return report


def _lgbm_quantile(tau):
    import lightgbm as lgb

    # LightGBM forbids monotone constraints with the quantile objective; monotonicity in probe_ratio is
    # enforced at prediction time instead (running max, see Predictors.latency_q)
    return lgb.LGBMRegressor(objective="quantile", alpha=tau, n_estimators=200, learning_rate=0.05, num_leaves=16,
                             min_child_samples=30, random_state=SEED, verbose=-1)


def _dump_trees(booster) -> dict:
    d = booster.dump_model()

    def conv(node):
        if "leaf_value" in node:
            return {"v": node["leaf_value"]}
        assert node["decision_type"] == "<="
        return {"f": node["split_feature"], "t": node["threshold"], "l": conv(node["left_child"]),
                "r": conv(node["right_child"]), "d": bool(node.get("default_left", True))}

    return {"num_class": d["num_class"], "trees": [conv(t["tree_structure"]) for t in d["tree_info"]],
            "feature_names": d["feature_names"]}


# ----------------------------------------------------------------------------- runtime inference (shared by agent + tests)

def _tree_eval(node, x):
    while "v" not in node:
        xv = x[node["f"]]
        go_left = node["d"] if (xv is None or (isinstance(xv, float) and np.isnan(xv))) else xv <= node["t"]
        node = node["l"] if go_left else node["r"]
    return node["v"]


def _ensemble(model, x, num_class=1):
    s = np.zeros(num_class)
    for i, t in enumerate(model["trees"]):
        s[i % num_class] += _tree_eval(t, x)
    return s


class Predictors:
    """Runtime predictors. Latency uses precomputed monotone lookup tables; the outcome model uses LightGBM's
    native predictor for speed (bit-compatible with the exported JSON trees used by the browser, see tests)."""

    GRID_N = 48

    def __init__(self, pred_dir: Path = PRED_DIR):
        self.outcome = json.loads((pred_dir / "outcome.json").read_text())
        self.latency = json.loads((pred_dir / "latency.json").read_text())
        self.risk_margin = float(self.outcome.get("risk_margin_fn", 0.0))
        self._booster = None
        if self.outcome["kind"] == "lgbm" and (pred_dir / "outcome_lgbm.txt").exists():
            import lightgbm as lgb

            self._booster = lgb.Booster(model_file=str(pred_dir / "outcome_lgbm.txt"))
        cal = SigmoidCalibrator()
        cal.coef = self.outcome.get("calibration", [(1.0, 0.0)] * 4)
        self._cal = cal
        lo, hi = (float(v) for v in self.latency["probe_ratio_range"])
        # v1 (frozen, test-evaluated): 48-point linear grid, nearest-lower lookup.
        # v2 (post-test fix): log-spaced grid, next-higher (conservative) lookup. See docs/LIMITATIONS.md.
        g = self.latency.get("grid", {"kind": "linear", "n": self.GRID_N, "lookup": "lower"})
        self.grid_lookup = g.get("lookup", "lower")
        if g["kind"] == "log":
            self.grid = np.exp(np.linspace(np.log(lo), np.log(1.5 * hi), int(g["n"])))
        else:
            self.grid = np.linspace(lo, 1.5 * hi, int(g["n"]))
        self.tables = {}
        for a in ACTION_IDS:
            oh = [1.0 if b == a else 0.0 for b in ACTION_IDS]
            t50 = np.maximum.accumulate([_ensemble(self.latency["q50"], [r] + oh)[0] for r in self.grid])
            t95 = np.maximum.accumulate([_ensemble(self.latency["q95"], [r] + oh)[0] for r in self.grid])
            self.tables[a] = (t50, t95)

    def _x(self, q, action):
        return [q[f] for f in Q_FEATURES] + [1.0 if a == action else 0.0 for a in ACTION_IDS]

    def outcome_probs_json(self, q: dict, action: str) -> np.ndarray:
        """Reference path identical to the browser (JSON trees)."""
        o = self.outcome
        if o["kind"] == "baseline":
            return np.array(o["baseline"][action])
        x = self._x(q, action)
        if o["kind"] == "lgbm":
            z = _ensemble(o["lgbm"], x, 4)
            p = np.exp(z - z.max())
            p /= p.sum()
        else:
            lr = o["logreg"]
            xi = list(x) + [q[f] * (1.0 if a == action else 0.0) for a in ACTION_IDS for f in Q_FEATURES]
            xs = (np.array(xi) - np.array(lr["mean"])) / np.array(lr["scale"])
            z = np.array(lr["coef"]) @ xs + np.array(lr["intercept"])
            pz = np.exp(z - z.max())
            pz /= pz.sum()
            p = np.zeros(4)
            p[lr["classes"]] = pz
        return self._cal.transform(p[None])[0]

    def outcome_all(self, q: dict) -> dict:
        if any(not np.isfinite(q[f]) for f in Q_FEATURES):
            raise ValueError("non-finite quality features")
        if self._booster is not None:
            X = np.array([self._x(q, a) for a in ACTION_IDS])
            P = self._cal.transform(self._booster.predict(X))
            return {a: P[i] for i, a in enumerate(ACTION_IDS)}
        return {a: self.outcome_probs_json(q, a) for a in ACTION_IDS}

    def outcome_probs(self, q: dict, action: str) -> np.ndarray:
        return self.outcome_all(q)[action]

    def latency_q(self, action: str, probe_ratio: float) -> tuple[float, float]:
        if not np.isfinite(probe_ratio):
            raise ValueError("non-finite telemetry")
        if self.grid_lookup == "upper":
            i = min(int(np.searchsorted(self.grid, probe_ratio, side="left")), len(self.grid) - 1)
        else:
            i = max(int(np.searchsorted(self.grid, probe_ratio, side="right")) - 1, 0)
        t50, t95 = self.tables[action]
        p50 = max(float(t50[i]), 0.0)
        return p50, max(float(t95[i]), p50)

    def cpu_ms(self, action: str) -> float:
        return float(self.latency["cpu_ms_mean_by_action"][action])


def _plots(o, y, oof_store, chosen, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, k, name in ((axes[0], 2, "FN (missed defect)"), (axes[1], 1, "FP (false reject)")):
        for kind in ("baseline", "logreg", "lgbm"):
            _, rows = ece(oof_store[kind][:, k], (y == k).astype(float))
            ax.plot([r["mean_pred"] for r in rows], [r["observed"] for r in rows], "o-", label=kind)
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        lim = max(0.05, float(np.quantile(oof_store["lgbm"][:, k], 0.99)) * 1.3)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_title(f"Reliability: joint P({name})")
        ax.set_xlabel("predicted (out-of-fold, calibrated)")
        ax.set_ylabel("observed frequency")
        ax.legend(fontsize=8)
    fig.suptitle(f"Profile split, grouped 5-fold CV, n={len(y)} rows. Chosen: {chosen}", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "reliability.png", dpi=120)
    plt.close(fig)
