"""Scores for quantile forecasts. All lower-is-better except coverage."""

from __future__ import annotations

import numpy as np

QUANTILES = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 0.9, 0.95])
QCOLS = [f"q{int(round(q * 100)):02d}" for q in QUANTILES]
MEDIAN = int(np.flatnonzero(QUANTILES == 0.5)[0])

# Midpoint grid used to integrate the CRPS over probability levels.
_TAU = (np.arange(1000) + 0.5) / 1000


def pinball(y: np.ndarray, q: np.ndarray, levels: np.ndarray = QUANTILES) -> np.ndarray:
    """(n, k) pinball loss of quantile forecasts ``q`` (n, k) for outcomes ``y`` (n,)."""
    diff = y[:, None] - q
    return np.maximum(levels * diff, (levels - 1) * diff)


def crps(y: np.ndarray, q: np.ndarray, levels: np.ndarray = QUANTILES) -> np.ndarray:
    """CRPS = 2 x integral of pinball loss over (0, 1).

    The quantile function is linear between the forecast quantiles and flat
    beyond the outer two, so the extreme tails are treated as narrow.
    """
    # Linear interpolation weights from the k levels onto the fine grid.
    weights = np.stack([np.interp(_TAU, levels, row) for row in np.eye(len(levels))], axis=1)
    out = np.empty(len(y))
    for a in range(0, len(y), 4096):
        full = q[a:a + 4096] @ weights.T
        out[a:a + 4096] = 2 * pinball(y[a:a + 4096], full, _TAU).mean(axis=1)
    return out


def score(y: np.ndarray, q: np.ndarray) -> dict[str, float]:
    i = {round(float(level), 2): k for k, level in enumerate(QUANTILES)}
    return {
        "mae": float(np.abs(y - q[:, MEDIAN]).mean()),
        "pinball": float(pinball(y, q).mean()),
        "crps": float(crps(y, q).mean()),
        "coverage_80": float(((y >= q[:, i[0.1]]) & (y <= q[:, i[0.9]])).mean()),
        "coverage_90": float(((y >= q[:, i[0.05]]) & (y <= q[:, i[0.95]])).mean()),
        "n": int(len(y)),
    }
