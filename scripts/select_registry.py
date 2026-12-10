"""Pick the final checkpoint per architecture by validation score only (outputs/runs.csv) and record why."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adaptedge.common import OUT, now_iso, write_json  # noqa: E402

runs = pd.read_csv(OUT / "runs.csv")
sel = {}
for arch, g in runs.groupby("arch"):
    g = g.sort_values(["val_ba_mean13", "val_loss"], ascending=[False, True])
    best = g.iloc[0]
    sel[arch] = {"run": best.run, "checkpoint": f"outputs/runs/{best.run}/best.pt",
                 "val_ba_mean13": float(best.val_ba_mean13), "val_ba_clean": float(best.val_ba_clean),
                 "candidates": g[["run", "val_ba_mean13", "val_ba_clean", "val_loss", "best_epoch"]].to_dict("records")}
write_json(OUT / "models" / "selection.json", {"rule": "max mean validation BA over 13 conditions; tie -> lower val loss",
                                               "selected_at": now_iso(), "selection": sel})
for a, s in sel.items():
    print(a, s["run"], round(s["val_ba_mean13"], 4))
