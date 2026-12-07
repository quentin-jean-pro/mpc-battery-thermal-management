"""Extended Kalman filter: SOC and *core temperature* from current, voltage and casing temperature.

The core thermocouple of the dataset is never fed to the filter -- it is only used to score it.

Optional state augmentation with a slowly varying ambient/boundary bias b (random walk):
the effective ambient seen by the casing is T_a + b. It absorbs cell-to-cell differences in
convective cooling (fixture position, airflow), which an open-loop model cannot know about,
and is observable from the casing temperature response to the measured heat.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from battmpc.model.cell import SOC, TS, CellModel

T = lambda v: torch.as_tensor(v, dtype=torch.float64)  # noqa: E731


@dataclass
class EKFConfig:
    # process noise std per step (dt = 10 s): SOC, V1 [V], T_core [°C], T_surf [°C], bias [°C]
    q_std: tuple[float, ...] = (2e-5, 2e-3, 0.05, 0.03, 0.01)
    # measurement noise std: terminal voltage [V] (10 mV quantisation + model error), casing [°C]
    r_std: tuple[float, float] = (0.008, 0.1)
    # initial uncertainty: SOC, V1, T_core (unknown at start!), T_surf, bias
    p0_std: tuple[float, ...] = (0.05, 0.02, 3.0, 0.2, 1.0)
    # Tested and *not* retained by default: on held-out cells the bias state explains the
    # casing error through the ambient path and pulls the core estimate the wrong way
    # (scripts/estimate.py reports both variants).
    augment_ambient: bool = False


class EKF:
    def __init__(self, model: CellModel, dt: float, cfg: EKFConfig | None = None):
        self.m, self.dt, self.cfg = model, dt, cfg or EKFConfig()
        self.n = 5 if self.cfg.augment_ambient else 4
        self.Q = np.diag(np.square(self.cfg.q_std[: self.n]))
        self.R = np.diag(np.square(self.cfg.r_std))
        self.x = np.zeros(self.n)
        self.P = np.diag(np.square(self.cfg.p0_std[: self.n]))

    def reset(self, soc0: float, t_surf0: float) -> None:
        self.x = np.array([soc0, 0.0, t_surf0, t_surf0, 0.0][: self.n])  # core guessed = casing
        self.P = np.diag(np.square(self.cfg.p0_std[: self.n]))

    # -- models with optional bias state --------------------------------------------------
    def _f(self, xa: torch.Tensor, i, u, ta) -> torch.Tensor:
        x = xa[:4]
        b = xa[4] if self.n == 5 else 0.0
        nxt = self.m.step(x, i, u, ta + b, self.dt)
        return torch.cat([nxt, xa[4:5]]) if self.n == 5 else nxt

    def _h(self, xa: torch.Tensor, i) -> torch.Tensor:
        return torch.stack([self.m.terminal_voltage(xa[:4], i), xa[TS]])

    def step(
        self, i_k: float, u_k: float, ta_k: float, i_next: float, y_next: np.ndarray
    ) -> np.ndarray:
        """Predict over [k, k+1] with input i_k, then correct with y_{k+1} = [V, T_surf]."""
        i, u, ta, i1 = T(i_k), T(u_k), T(ta_k), T(i_next)
        xa = T(self.x)
        f_jac = torch.func.jacfwd(lambda s: self._f(s, i, u, ta))(xa).numpy()
        x_pred = self._f(xa, i, u, ta)
        P = f_jac @ self.P @ f_jac.T + self.Q

        h_jac = torch.func.jacfwd(lambda s: self._h(s, i1))(x_pred).numpy()
        innov = y_next - self._h(x_pred, i1).detach().numpy()
        S = h_jac @ P @ h_jac.T + self.R
        K = P @ h_jac.T @ np.linalg.inv(S)
        self.x = x_pred.detach().numpy() + K @ innov
        I_KH = np.eye(self.n) - K @ h_jac
        self.P = I_KH @ P @ I_KH.T + K @ self.R @ K.T  # Joseph form: stays symmetric PSD
        self.x[SOC] = np.clip(self.x[SOC], -0.05, 1.05)
        return self.x.copy()


def run_ekf(
    model: CellModel,
    dt: float,
    i: np.ndarray,
    v: np.ndarray,
    t_surf: np.ndarray,
    t_amb: float,
    soc0: float,
    cfg: EKFConfig | None = None,
) -> np.ndarray:
    """Filter a whole record; returns the state trajectory (N, n)."""
    ekf = EKF(model, dt, cfg)
    ekf.reset(soc0, t_surf[0])
    xs = [ekf.x.copy()]
    for k in range(len(i) - 1):
        xs.append(ekf.step(i[k], 0.0, t_amb, i[k + 1], np.array([v[k + 1], t_surf[k + 1]])))
    return np.array(xs)
