"""Daily battery dispatch as a MILP, valued at realised prices."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

HOURS = 0.5  # one settlement period


@dataclass(frozen=True)
class Battery:
    power_mw: float = 50.0
    energy_mwh: float = 100.0
    charge_eff: float = 0.95
    discharge_eff: float = 0.95  # round trip 90.25 %
    max_cycles_per_day: float = 1.0
    start_soc: float = 0.5  # fraction; each day starts and ends here


def dispatch(prices: np.ndarray, battery: Battery = Battery(),
             tradable: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Charge and discharge power (MW, grid side) maximising revenue at ``prices``."""
    n = len(prices)
    p = np.where(np.isfinite(prices), prices, 0.0)
    tradable = np.ones(n, bool) if tradable is None else tradable
    eye, zero = np.eye(n), np.zeros((n, n))
    # Variables: charge[n], discharge[n], is_charging[n] (binary), soc[n] (MWh, end of period).
    cost = np.concatenate([p * HOURS, -p * HOURS, np.zeros(2 * n)])
    step = eye - np.eye(n, k=-1)
    balance = np.hstack([-battery.charge_eff * HOURS * eye,
                         HOURS / battery.discharge_eff * eye, zero, step])
    start = battery.start_soc * battery.energy_mwh
    rhs = np.zeros(n)
    rhs[0] = start
    one_way_c = np.hstack([eye, zero, -battery.power_mw * eye, zero])
    one_way_d = np.hstack([zero, eye, battery.power_mw * eye, zero])
    cycles = np.concatenate([np.zeros(n), np.full(n, HOURS / battery.discharge_eff), np.zeros(2 * n)])

    power = np.where(tradable, battery.power_mw, 0.0)
    lower = np.zeros(4 * n)
    upper = np.concatenate([power, power, np.ones(n), np.full(n, battery.energy_mwh)])
    lower[-1] = upper[-1] = start
    integrality = np.concatenate([np.zeros(2 * n), np.ones(n), np.zeros(n)])
    res = milp(cost, integrality=integrality, bounds=Bounds(lower, upper), constraints=[
        LinearConstraint(balance, rhs, rhs),
        LinearConstraint(one_way_c, -np.inf, 0),
        LinearConstraint(one_way_d, -np.inf, battery.power_mw),
        LinearConstraint(cycles, -np.inf, battery.max_cycles_per_day * battery.energy_mwh),
    ], options={"mip_rel_gap": 1e-6, "time_limit": 30})
    if res.x is None:
        raise RuntimeError(f"MILP failed: {res.message}")
    return res.x[:n], res.x[n:2 * n]


def revenue(charge: np.ndarray, discharge: np.ndarray, prices: np.ndarray) -> float:
    """GBP earned by a schedule at ``prices`` (periods without a price trade nothing)."""
    return float(np.nansum((discharge - charge) * prices) * HOURS)
