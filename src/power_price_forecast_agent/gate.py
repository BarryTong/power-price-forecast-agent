"""The eval gate of EVAL_PLAN.md section 7. Results may be written only if every
check passes.

Usage:  uv run python -m power_price_forecast_agent.gate

Writes ``docs/gate_report.json``. It runs on the development period; the test
period has no runner yet (see EVAL_PLAN.md section 5).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import dataset, models as m, prereg, selection, testlock
from . import windows as w
from .experiment import RESULTS, block_bootstrap
from .features import TARGET
from .metrics import QCOLS, pinball

REPORT = prereg.ROOT / "docs" / "gate_report.json"
PERTURBATION_TESTS = ["tests/test_no_lookahead.py", "tests/test_neso_time.py",
                      "tests/test_timeutils.py"]


def result(name: str, passed: bool, detail: str) -> dict:
    return {"check": name, "passed": bool(passed), "detail": detail}


# ----------------------------------------------------------------- the checks
def check_plan_frozen() -> dict:
    problem = prereg.frozen_problem()
    return result("plan_frozen", problem is None, problem or "committed and unchanged")


def check_perturbation() -> dict:
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", *PERTURBATION_TESTS],
                         cwd=prereg.ROOT, capture_output=True, text=True)
    tail = (run.stdout.strip().splitlines() or [run.stderr.strip()])[-1]
    # A skipped test has checked nothing.
    return result("perturbation", run.returncode == 0 and "skipped" not in tail, tail)


def quantile_problem(q: np.ndarray, tolerance: float) -> str | None:
    if not np.isfinite(q).all():
        return f"{(~np.isfinite(q).all(axis=1)).sum()} rows with non-finite values"
    crossed = (np.diff(q, axis=1) < -tolerance).any(axis=1)
    return f"{crossed.sum()} rows with crossing quantiles" if crossed.any() else None


def check_quantiles(tolerance: float) -> dict:
    files = sorted(RESULTS.glob("forecasts/*.parquet")) + sorted(RESULTS.glob("predictions/*.parquet"))
    bad, rows = [], 0
    for path in files:
        q = pd.read_parquet(path, columns=QCOLS).to_numpy(dtype=float)
        rows += len(q)
        problem = quantile_problem(q, tolerance)
        if problem:
            bad.append(f"{path.name}: {problem}")
    detail = "; ".join(bad) or f"{rows:,} forecast rows in {len(files)} files"
    return result("quantile_monotonicity", files and not bad, detail)


def check_selection(chosen: dict, plan: dict) -> dict:
    """The primary and benchmark in the plan's JSON are the ones its rule picks
    (``selection.py``), not values entered by hand."""
    problems = selection.disagreements(chosen, plan)
    detail = "; ".join(problems) or (
        f"rule picks the plan's primary and benchmark; runner-up {chosen['runner_up']['model']} "
        f"{chosen['runner_up']['target']} {chosen['runner_up']['config']} is "
        f"{chosen['gap']:.4f} behind ({chosen['gap_pct']:.2f}%)")
    return result("selection_matches_plan", not problems, detail)


def bootstrap_difference(y, primary, benchmark, days, settings: dict) -> dict:
    """Primary minus benchmark, daily mean pinball, circular weekly blocks."""
    ok = np.isfinite(y)
    loss = pd.DataFrame({"day": np.asarray(days)[ok],
                         "d": (pinball(y[ok], primary[ok]) - pinball(y[ok], benchmark[ok])).mean(axis=1)})
    daily = loss.groupby("day")["d"].mean().to_numpy()
    if (settings["block_days"], settings["bootstrap_draws"], settings["seed"], settings["level"]) \
            != (7, 10_000, 0, 0.95):
        raise ValueError("block_bootstrap implements 7-day blocks, 10,000 draws, seed 0, 95 %")
    low, high = block_bootstrap(daily)
    return {"difference": float(daily.mean()), "low": low, "high": high}


def check_bootstrap(stats: dict, name: str = "block_bootstrap") -> dict:
    detail = (f"primary minus benchmark pinball {stats['difference']:+.3f}, "
              f"95% interval {stats['low']:+.3f} to {stats['high']:+.3f}")
    return result(name, stats["high"] < 0, detail)


def _grid(model: str, config: str) -> dict:
    values = dict(item.split("=") for item in config.split(";"))
    if model == "lightgbm":
        return {"rounds": [int(values.pop("rounds"))],
                "grid": {"target_mode": [values["target_mode"]],
                         "num_leaves": [int(values["num_leaves"])],
                         "min_data_in_leaf": [int(values["min_data_in_leaf"])]}}
    if model in ("seasonal_naive", "chronos"):
        return {"grid": {k: [int(v)] for k, v in values.items()}}
    raise NotImplementedError(f"no single-setting rerun for {model}")


def selection_rows(df: pd.DataFrame) -> np.ndarray:
    s = prereg.plan()["selection"]
    return np.flatnonzero(m.in_days(df, s["start"], s["end"]))


def selection_windows() -> list:
    s = prereg.plan()["selection"]
    return [x for x in w.rolling() if s["start"] <= x.start <= s["end"]]


def stored(df: pd.DataFrame, spec: dict) -> np.ndarray:
    """Saved monthly-rolling forecasts of one setting over the selection rows."""
    raw = pd.read_parquet(RESULTS / "forecasts" / f"{spec['model']}__{spec['target']}.parquet")
    wanted = ["all"] if spec["model"] in ("seasonal_naive", "chronos") \
        else [x.name for x in selection_windows()]
    rows = selection_rows(df)
    part = raw[(raw["config"] == spec["config"]) & raw["window"].isin(wanted)
               & raw["row"].isin(rows)].sort_values("row")
    if not np.array_equal(part["row"].to_numpy(), rows):
        raise ValueError(f"saved forecasts of {spec['model']} do not cover the selection period")
    return part[QCOLS].to_numpy(dtype=float)


def rerun(df: pd.DataFrame, spec: dict) -> np.ndarray:
    windows = selection_windows()
    out = m.forecast(df, spec["model"], spec["target"], windows,
                     **_grid(spec["model"], spec["config"]))
    full = np.full((len(df), len(QCOLS)), np.nan)
    for x in windows:
        (key,) = [k for k in out if k[0] == x.name]
        full[m.in_days(df, x.start, x.end)] = out[key]
    return full[selection_rows(df)]


def check_timestamps(df, benchmark: np.ndarray) -> list[dict]:
    plan = prereg.plan()
    settings, spec = plan["gate"], plan["primary"]

    def built(delay_minutes: int) -> pd.DataFrame:
        out = dataset.build(publication_delay=pd.Timedelta(minutes=delay_minutes))
        out["settlement_date"] = pd.to_datetime(out["settlement_date"])
        return out.reset_index(drop=True)

    same, late = built(0), built(settings["publication_delay_minutes"])
    columns = [c for c, (role, _) in dataset.COLUMNS.items() if role != "meta"]
    differs = [c for c in columns
               if not np.allclose(same[c].astype(float), df[c].astype(float), equal_nan=True)]
    changed = {c: int((~np.isclose(late[c].astype(float), df[c].astype(float), equal_nan=True)).sum())
               for c in columns}
    changed = {c: n for c, n in changed.items() if n}

    saved = stored(df, spec)
    again = rerun(df, spec)
    gap = float(np.max(np.abs(again - saved)))
    delayed = rerun(late, spec)

    rows = selection_rows(df)
    y = df[TARGET].to_numpy()[rows]
    ok = np.isfinite(y)
    base, slow = pinball(y[ok], saved[ok]).mean(), pinball(y[ok], delayed[ok]).mean()
    change = (slow - base) / base
    days = df["settlement_date"].to_numpy()[rows]
    return [
        result("reproducible", not differs and gap < 0.01,
               f"rebuilt table differs in {differs or 'nothing'}; "
               f"largest rerun forecast difference {gap:.4f}"),
        result("timestamp_sensitivity", abs(change) <= settings["max_relative_pinball_change"],
               f"{settings['publication_delay_minutes']} min later publication: pinball "
               f"{base:.3f} -> {slow:.3f} ({change:+.2%}); half-hours changed: {changed}"),
        check_bootstrap(bootstrap_difference(y, delayed, benchmark, days, settings),
                        "block_bootstrap_delayed"),
    ]


# ------------------------------------------------------- report and guard
def fingerprint() -> str:
    """Hash of everything the checks and the results report depend on."""
    root = prereg.ROOT
    files = [prereg.PLAN, testlock.DEV_TABLE, *root.glob("src/**/*.py"), *root.glob("tests/**/*.py"),
             *root.glob("tests/fixtures/*"), *RESULTS.glob("*.csv"), *RESULTS.glob("*.json"),
             *RESULTS.glob("forecasts/*.parquet"), *RESULTS.glob("predictions/*.parquet")]
    h = hashlib.sha256()
    for path in sorted(set(files)):
        h.update(str(path.relative_to(root)).encode())
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def run() -> dict:
    plan = prereg.plan()
    settings = plan["gate"]
    df = testlock.load_table()
    rows = selection_rows(df)
    y, days = df[TARGET].to_numpy()[rows], df["settlement_date"].to_numpy()[rows]
    benchmark = stored(df, plan["benchmark"])
    chosen = selection.select(selection.scores(df))

    checks = [check_plan_frozen(), check_selection(chosen, plan), check_perturbation(),
              check_quantiles(settings["quantile_tolerance"]),
              check_bootstrap(bootstrap_difference(y, stored(df, plan["primary"]), benchmark,
                                                   days, settings)),
              *check_timestamps(df, benchmark)]
    report = {"run": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "stage": "development", "passed": all(c["passed"] for c in checks),
              "fingerprint": fingerprint(),
              "selection": {"scheme": plan["selection"]["scheme"], **chosen}, "checks": checks}
    REPORT.write_text(json.dumps(report, indent=1) + "\n")
    return report


def require_pass() -> dict:
    """The gate report, only if it passed and nothing has changed since."""
    if not REPORT.exists():
        raise RuntimeError("eval gate has not been run: results may not be written")
    report = json.loads(REPORT.read_text())
    failed = [c["check"] for c in report["checks"] if not c["passed"]]
    if failed or not report["passed"]:
        raise RuntimeError(f"eval gate failed ({', '.join(failed)}): results may not be written")
    problem = prereg.frozen_problem()
    if problem:
        raise RuntimeError(f"{problem}: results may not be written")
    if report["fingerprint"] != fingerprint():
        raise RuntimeError("code, data or forecasts changed since the gate ran: run it again")
    return report


def main() -> None:
    report = run()
    for c in report["checks"]:
        print(f"{'PASS' if c['passed'] else 'FAIL'}  {c['check']}: {c['detail']}")
    print("gate passed" if report["passed"] else "gate FAILED")
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
