"""Receding-horizon MPC for thermally constrained fast charging.

Decision vector U = [I_0..I_{N-1}, u_0..u_{N-1}] (charge current, cooling command), solved
with L-BFGS-B:
  * actuator limits are *box constraints*, handled natively by the solver (projection);
  * state limits (core temperature, terminal voltage) are exterior quadratic barriers with
    weights orders of magnitude above the economic terms, plus a soft thermal-ageing band
    below the hard limit;
  * the cooling cost follows the cubic affinity law of pumps/fans (P ∝ u^3), so the
    optimiser prefers sustained moderate cooling to bang-bang operation;
  * exact gradients from the hand-written adjoint of the reduced model
    (battmpc.control.reduced_model) -- one forward + one backward sweep per evaluation;
  * warm start: previous optimal sequence shifted by one step.
Because the barriers are soft, feasibility is *not* guaranteed by the optimiser: the
deterministic safety filter (battmpc.control.safety) checks every command before it is
applied. Optimiser for performance, simple verifiable rule for safety.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from battmpc.control.reduced_model import CostWeights, ReducedModel
from battmpc.model.cell import CellParams
from battmpc.model.ocv import OCVTable


@dataclass
class MPCConfig:
    horizon: int = 40  # steps (40 min look-ahead)
    dt: float = 60.0  # control period [s]
    soc_target: float = 0.80
    i_max: float = 7.5  # 1.5C [A] -- see README "validity envelope"
    t_max: float = 45.0  # hard core-temperature limit [°C]
    t_soft: float = 40.0  # start of the thermal-ageing penalty band [°C]
    v_max: float = 4.20  # charge voltage limit [V]
    p_cool_nom: float = 2.0  # pump/fan electrical power at u = 1, per cell [W]
    w_soc: float = 300.0  # per step and per unit of SOC shortfall (linear)
    w_soft: float = 2.0
    w_hard: float = 1e5
    w_volt: float = 1e7
    w_energy: float = 100.0  # per Wh of cooling energy
    w_du: float = 0.05
    max_iter: int = 100

    def weights(self) -> CostWeights:
        return CostWeights(
            self.soc_target,
            self.t_soft,
            self.t_max,
            self.v_max,
            self.p_cool_nom,
            self.w_soc,
            self.w_soft,
            self.w_hard,
            self.w_volt,
            self.w_energy,
            self.w_du,
        )


@dataclass
class MPCSolution:
    i: np.ndarray
    u: np.ndarray
    cost: float
    iterations: int
    evaluations: int
    solve_ms: float
    converged: bool
    predicted_t_core_max: float
    predicted_v_max: float


class MPC:
    def __init__(self, params: CellParams, ocv: OCVTable, cfg: MPCConfig | None = None):
        self.cfg = cfg or MPCConfig()
        self.model = ReducedModel(params, ocv, self.cfg.dt)
        n = self.cfg.horizon
        self.bounds = [(0.0, self.cfg.i_max)] * n + [(0.0, 1.0)] * n
        self.w = self.cfg.weights()
        self._warm: np.ndarray | None = None

    def objective(self, uvec: np.ndarray, x0: np.ndarray, t_amb: np.ndarray):
        n = self.cfg.horizon
        cost, grad, _, _ = self.model.cost_and_grad(x0, uvec[:n], uvec[n:], t_amb, self.w)
        return cost, grad

    def solve(self, x0: np.ndarray, t_amb_forecast: np.ndarray) -> MPCSolution:
        c, n = self.cfg, self.cfg.horizon
        ta = np.broadcast_to(np.asarray(t_amb_forecast, float), (n,))
        x0 = np.asarray(x0, float)
        if self._warm is None:
            guess = np.concatenate([np.full(n, 0.6 * c.i_max), np.full(n, 0.3)])
        else:  # shift by one step, repeat the last move
            w = self._warm
            guess = np.concatenate([w[1:n], w[n - 1 : n], w[n + 1 :], w[-1:]])
        t0 = time.perf_counter()
        res = minimize(
            self.objective,
            guess,
            args=(x0, ta),
            jac=True,
            method="L-BFGS-B",
            bounds=self.bounds,
            options={"maxiter": c.max_iter, "ftol": 1e-10, "gtol": 1e-7, "maxcor": 10},
        )
        ms = (time.perf_counter() - t0) * 1e3
        self._warm = res.x
        cost, _, tmax, vmax = self.model.cost_and_grad(
            x0, res.x[:n], res.x[n:], ta, self.w, need_grad=False
        )
        return MPCSolution(
            i=res.x[:n],
            u=res.x[n:],
            cost=float(cost),
            iterations=int(res.nit),
            evaluations=int(res.nfev),
            solve_ms=ms,
            converged=bool(res.success),
            predicted_t_core_max=float(tmax),
            predicted_v_max=float(vmax),
        )
