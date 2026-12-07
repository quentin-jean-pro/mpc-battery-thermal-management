"""Reference charging strategies the MPC is compared against."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from battmpc.model.cell import SOC, TC, V1, CellModel, r0_of_t


@dataclass
class CCCV:
    """Constant current, then constant voltage computed from the estimated state.
    No cooling. This is the datasheet strategy."""

    model: CellModel
    i_cc: float
    v_max: float = 4.20
    soc_target: float = 0.80
    name: str = "CC-CV"

    def act(self, x_est: np.ndarray, t_surf_meas: float, t_amb: float) -> tuple[float, float]:
        if x_est[SOC] >= self.soc_target:
            return 0.0, 0.0
        return self._cv_limited(x_est, self.i_cc), 0.0

    def _cv_limited(self, x_est: np.ndarray, i: float) -> float:
        x = torch.as_tensor(x_est[:4], dtype=torch.float64)
        with torch.no_grad():
            ocv = float(self.model.ocv(x[SOC]))
            r0 = float(r0_of_t(self.model.p, x[TC]))
        i_cv = (self.v_max - ocv - x_est[V1]) / r0
        return float(np.clip(min(i, i_cv), 0.0, i))


@dataclass
class RuleBasedBMS(CCCV):
    """What a conventional BMS does: CC-CV plus a casing-temperature thermostat for the
    cooling loop and a linear current derating between two casing thresholds.
    It only sees the *casing* temperature -- the core runs hotter."""

    cool_on: float = 35.0
    cool_off: float = 33.0
    derate_start: float = 40.0
    derate_stop: float = 43.0
    name: str = "Rule-based BMS"

    def __post_init__(self):
        self._cooling = False

    def act(self, x_est: np.ndarray, t_surf_meas: float, t_amb: float) -> tuple[float, float]:
        if x_est[SOC] >= self.soc_target:
            return 0.0, 0.0
        if t_surf_meas >= self.cool_on:
            self._cooling = True
        elif t_surf_meas <= self.cool_off:
            self._cooling = False
        k = np.clip(
            (self.derate_stop - t_surf_meas) / (self.derate_stop - self.derate_start), 0.0, 1.0
        )
        return self._cv_limited(x_est, self.i_cc * k), 1.0 if self._cooling else 0.0
