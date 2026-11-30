"""The selection rule of EVAL_PLAN.md section 3, computed from the stored forecasts.

Usage:  uv run python -m power_price_forecast_agent.selection

* Candidates: every (model, target, setting) the experiment stored.
* Series: the monthly-rolling forecasts of the plan's selection window
  (``selection.start`` to ``selection.end``); unfitted models (seasonal naive,
  Chronos-2) have one forecast per day that serves every scheme.
* Metric: mean pinball loss over the 10 quantiles and every half-hour with a
  price, pooled over half-hours (not averaged by month).
* A candidate with any non-finite forecast on those half-hours is eliminated.
* The primary is the single lowest; the benchmark is the lowest seasonal naive.
  No tie-break and no switching for insignificant gaps (the plan adds none).

The gate checks that this computed primary and benchmark equal the ones written
in the plan's JSON block.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import models as m
from . import prereg, testlock
from . import windows as w
from .features import TARGET, TARGETS
from .metrics import QCOLS, pinball
from .prereg import ROOT

RESULTS = ROOT / "data" / "results"
MODELS = ["seasonal_naive", "lightgbm", "sarimax", "chronos"]
UNFITTED = {"seasonal_naive", "chronos"}
BENCHMARK_MODEL = "seasonal_naive"


def selection_rows(df: pd.DataFrame) -> np.ndarray:
    s = prereg.plan()["selection"]
    return np.flatnonzero(m.in_days(df, s["start"], s["end"]))


def selection_windows() -> list[str]:
    s = prereg.plan()["selection"]
    return [x.name for x in w.rolling() if s["start"] <= x.start <= s["end"]]


def scores(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per candidate: mean pinball on the selection series, or NaN if eliminated."""
    df = testlock.load_table() if df is None else df
    rows = selection_rows(df)
    y = df[TARGET].to_numpy(dtype=float)[rows]
    priced = np.isfinite(y)
    out = []
    for model in MODELS:
        wanted = ["all"] if model in UNFITTED else selection_windows()
        for target in TARGETS:
            raw = pd.read_parquet(RESULTS / "forecasts" / f"{model}__{target}.parquet",
                                  filters=[("window", "in", wanted)])
            raw = raw[raw["row"].isin(rows)]
            for config, g in raw.groupby("config", sort=True):
                g = g.sort_values("row")
                if not np.array_equal(g["row"].to_numpy(), rows):
                    raise ValueError(f"{model} {target} {config}: selection rows missing or repeated")
                q = g[QCOLS].to_numpy(dtype=float)[priced]
                finite = bool(np.isfinite(q).all())
                out.append({"model": model, "target": target, "config": config,
                            "pinball": float(pinball(y[priced], q).mean()) if finite else np.nan,
                            "eliminated": not finite, "half_hours": int(priced.sum())})
    return pd.DataFrame(out).sort_values(["pinball", "model", "target", "config"],
                                         na_position="last").reset_index(drop=True)


def _spec(row) -> dict:
    return {"model": row["model"], "target": row["target"], "config": row["config"]}


def select(table: pd.DataFrame | None = None) -> dict:
    """The primary, the runner-up and the benchmark the plan's rule gives."""
    table = scores() if table is None else table
    ok = table[~table["eliminated"]]
    first, second = ok.iloc[0], ok.iloc[1]
    if first["pinball"] == second["pinball"]:
        raise ValueError(f"exact tie for the primary: {_spec(first)} and {_spec(second)}; "
                         "the plan has no tie-break")
    bench = ok[ok["model"] == BENCHMARK_MODEL].iloc[0]
    gap = float(second["pinball"] - first["pinball"])
    return {"primary": _spec(first), "runner_up": _spec(second), "benchmark": _spec(bench),
            "primary_pinball": float(first["pinball"]), "runner_up_pinball": float(second["pinball"]),
            "gap": gap, "gap_pct": 100 * gap / float(first["pinball"]),
            "eliminated": int(table["eliminated"].sum()), "candidates": len(table)}


def disagreements(chosen: dict, plan: dict | None = None) -> list[str]:
    """How the computed choice differs from the plan's JSON (empty if it agrees)."""
    plan = prereg.plan() if plan is None else plan
    return [f"{role}: plan {plan[role]} but rule gives {chosen[role]}"
            for role in ("primary", "benchmark") if chosen[role] != plan[role]]


def main() -> None:
    table = scores()
    chosen = select(table)
    print(table.head(10).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\n{chosen['candidates']} candidates, {chosen['eliminated']} eliminated")
    for role in ("primary", "runner_up", "benchmark"):
        print(f"{role:10s} {chosen[role]}")
    print(f"gap {chosen['gap']:.4f} ({chosen['gap_pct']:.2f}%)")
    print("\n".join(disagreements(chosen)) or "agrees with EVAL_PLAN.md")


if __name__ == "__main__":
    main()
