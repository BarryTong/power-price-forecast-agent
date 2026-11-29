"""The pre-registered evaluation plan: read its parameters, check it is frozen."""

from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "EVAL_PLAN.md"
ACCESS_LOG = ROOT / "docs" / "test_access_log.jsonl"


def plan() -> dict:
    """The JSON block of EVAL_PLAN.md."""
    blocks = re.findall(r"```json\n(.*?)```", PLAN.read_text(), flags=re.S)
    if len(blocks) != 1:
        raise ValueError("EVAL_PLAN.md must hold exactly one json block")
    return json.loads(blocks[0])


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True,
                          capture_output=True, text=True).stdout


def first_test_access() -> datetime | None:
    if not ACCESS_LOG.exists():
        return None
    times = [datetime.fromisoformat(e["time"])
             for e in map(json.loads, ACCESS_LOG.read_text().splitlines()) if e["granted"]]
    return min(times, default=None)


def frozen_problem() -> str | None:
    """Why the plan cannot be relied on, or None if it is committed, unmodified
    and was last changed before any test data was read."""
    try:
        committed = _git("log", "-1", "--format=%cI", "--", PLAN.name).strip()
        if not committed:
            return "EVAL_PLAN.md has never been committed"
        if _git("status", "--porcelain", "--", PLAN.name).strip():
            return "EVAL_PLAN.md has uncommitted changes"
    except (OSError, subprocess.CalledProcessError) as err:
        return f"git unavailable: {err}"
    accessed = first_test_access()
    if accessed and datetime.fromisoformat(committed) >= accessed:
        return "EVAL_PLAN.md was changed after test data had been read"
    return None
