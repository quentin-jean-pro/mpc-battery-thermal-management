"""Deterministic safety filter applied to *every* command, whatever produced it.

It is intentionally simple enough to be reviewed line by line:
  1. clamp to actuator limits;
  2. one-step look-ahead on the (estimated) state with a temperature margin covering the
     estimation error; if the core limit or the voltage limit would be exceeded, the current
     is reduced by bisection until the prediction is admissible (cooling forced to 100 %);
  3. hard cut-off if the estimated core temperature is already at the limit.
Every intervention is reported so the closed-loop benchmark can count them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from battmpc.model.cell import TC, CellModel


@dataclass
class SafetyConfig:
    t_max: float = 45.0
    v_max: float = 4.20
    i_max: float = 5.0
    t_margin: float = 0.5  # covers the core-estimation error measured on held-out cells
    v_margin: float = 0.005


@dataclass
class SafetyDecision:
    i: float
    u: float
    intervened: bool
    reason: str


class SafetyFilter:
    def __init__(self, model: CellModel, dt: float, cfg: SafetyConfig | None = None):
        self.m, self.dt, self.cfg = model, dt, cfg or SafetyConfig()

    def _admissible(self, x: torch.Tensor, i: float, u: float, ta: float) -> tuple[bool, str]:
        c = self.cfg
        it, ut, tat = (torch.tensor(v, dtype=torch.float64) for v in (i, u, ta))
        with torch.no_grad():
            nxt = self.m.step(x, it, ut, tat, self.dt)
            v_now = float(self.m.terminal_voltage(x, it))
            v_next = float(self.m.terminal_voltage(nxt, it))
        if float(nxt[TC]) > c.t_max - c.t_margin:
            return False, "core temperature"
        if max(v_now, v_next) > c.v_max - c.v_margin:
            return False, "voltage"
        return True, ""

    def filter(self, x_est: np.ndarray, i: float, u: float, t_amb: float) -> SafetyDecision:
        c = self.cfg
        i0 = float(np.clip(i, 0.0, c.i_max))
        u0 = float(np.clip(u, 0.0, 1.0))
        x = torch.as_tensor(x_est[:4], dtype=torch.float64)
        if x_est[TC] >= c.t_max - c.t_margin:
            return SafetyDecision(0.0, 1.0, True, "core at limit: charge suspended")
        ok, why = self._admissible(x, i0, u0, t_amb)
        if ok:
            return SafetyDecision(
                i0, u0, i0 != i or u0 != u, "clamped" if (i0 != i or u0 != u) else ""
            )
        u_safe = 1.0 if why == "core temperature" else u0
        lo, hi = 0.0, i0
        for _ in range(25):  # bisection on the current
            mid = 0.5 * (lo + hi)
            if self._admissible(x, mid, u_safe, t_amb)[0]:
                lo = mid
            else:
                hi = mid
        return SafetyDecision(lo, u_safe, True, why)
