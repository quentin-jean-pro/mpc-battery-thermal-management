"""Closed-loop charging simulation with plant/model mismatch and realistic sensing.

Plant: the cell model with parameters identified on a *different* cell than the controller's.
Sensors: terminal voltage and casing temperature, with noise and the dataset's quantisation
(10 mV, 0.1 °C). The controller only ever sees the EKF estimate, never the true state.
Timing: plant + EKF at 10 s, controller at 60 s (zero-order hold), safety filter on every
control update, for every strategy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import torch

from battmpc.control.mpc import MPC
from battmpc.control.safety import SafetyFilter
from battmpc.estimation.ekf import EKF, EKFConfig
from battmpc.model.cell import SOC, TC, TS, CellModel

SEI_EA_K = 4000.0  # Arrhenius ageing proxy, Ea/R ~ 33 kJ/mol (order of magnitude of SEI growth)


class Controller(Protocol):
    name: str

    def act(self, x_est: np.ndarray, t_surf_meas: float, t_amb: float) -> tuple[float, float]: ...


@dataclass
class MPCController:
    mpc: MPC
    name: str = "MPC"
    solve_ms: list[float] = field(default_factory=list)
    iterations: list[int] = field(default_factory=list)

    def act(self, x_est: np.ndarray, t_surf_meas: float, t_amb: float) -> tuple[float, float]:
        if x_est[SOC] >= self.mpc.cfg.soc_target:
            return 0.0, 0.0
        sol = self.mpc.solve(x_est, np.full(self.mpc.cfg.horizon, t_amb))
        self.solve_ms.append(sol.solve_ms)
        self.iterations.append(sol.iterations)
        return float(sol.i[0]), float(sol.u[0])


@dataclass
class Scenario:
    t_amb: float = 38.0
    soc0: float = 0.10
    t_core0: float = 40.0
    t_surf0: float = 39.0
    soc_target: float = 0.80
    max_time_s: float = 3 * 3600.0
    seed: int = 0


@dataclass
class Trace:
    t: list = field(default_factory=list)
    i: list = field(default_factory=list)
    u: list = field(default_factory=list)
    soc: list = field(default_factory=list)
    t_core: list = field(default_factory=list)
    t_surf: list = field(default_factory=list)
    t_core_est: list = field(default_factory=list)
    v: list = field(default_factory=list)


def simulate(
    controller: Controller,
    plant: CellModel,
    model: CellModel,
    safety: SafetyFilter,
    sc: Scenario,
    dt_plant: float = 10.0,
    dt_ctrl: float = 60.0,
    p_cool_nom: float = 2.0,
) -> tuple[dict, Trace]:
    rng = np.random.default_rng(sc.seed)
    tt = lambda v: torch.as_tensor(v, dtype=torch.float64)  # noqa: E731
    x = tt([sc.soc0, 0.0, sc.t_core0, sc.t_surf0])

    def measure(state, i):
        with torch.no_grad():
            v = float(plant.terminal_voltage(state, tt(i)))
        v_m = np.round((v + rng.normal(0, 0.002)) / 0.01) * 0.01
        ts_m = np.round((float(state[TS]) + rng.normal(0, 0.03)) / 0.1) * 0.1
        return v, v_m, ts_m

    ekf = EKF(model, dt_plant, EKFConfig())
    _, v_m, ts_m = measure(x, 0.0)
    ekf.reset(float(model.ocv.inverse(v_m)), ts_m)  # core unknown: initialised at casing
    tr = Trace()
    steps_per_ctrl = int(round(dt_ctrl / dt_plant))
    i_cmd = u_cmd = 0.0
    interventions, reasons = 0, {}
    t, done_at = 0.0, None
    k = 0
    while t < sc.max_time_s:
        if k % steps_per_ctrl == 0:
            i_req, u_req = controller.act(ekf.x.copy(), ts_m, sc.t_amb)
            dec = safety.filter(ekf.x.copy(), i_req, u_req, sc.t_amb)
            if dec.intervened and dec.reason not in ("", "clamped"):
                interventions += 1
                reasons[dec.reason] = reasons.get(dec.reason, 0) + 1
            i_cmd, u_cmd = dec.i, dec.u
        with torch.no_grad():
            v_true = float(plant.terminal_voltage(x, tt(i_cmd)))
            x_next = plant.step(x, tt(i_cmd), tt(u_cmd), tt(sc.t_amb), dt_plant)
        _, v_m, ts_m = measure(x_next, i_cmd)
        ekf.step(i_cmd, u_cmd, sc.t_amb, i_cmd, np.array([v_m, ts_m]))
        for lst, val in (
            (tr.t, t),
            (tr.i, i_cmd),
            (tr.u, u_cmd),
            (tr.soc, float(x[SOC])),
            (tr.t_core, float(x[TC])),
            (tr.t_surf, float(x[TS])),
            (tr.t_core_est, float(ekf.x[TC])),
            (tr.v, v_true),
        ):
            lst.append(val)
        x = x_next
        t += dt_plant
        k += 1
        if done_at is None and float(x[SOC]) >= sc.soc_target:
            done_at = t
            break

    tc = np.array(tr.t_core)
    ageing = float(np.sum(np.exp(SEI_EA_K * (1 / 298.15 - 1 / (tc + 273.15)))) * dt_plant / 3600)
    metrics = {
        "controller": controller.name,
        "reached_target": done_at is not None,
        "time_to_target_min": round(done_at / 60, 1) if done_at else None,
        "t_core_max_c": round(float(tc.max()), 2),
        "t_surf_max_c": round(float(np.max(tr.t_surf)), 2),
        "time_above_t_max_s": float(np.sum(tc > safety.cfg.t_max) * dt_plant),
        "v_max_v": round(float(np.max(tr.v)), 4),
        "ageing_proxy_h25": round(ageing, 3),
        "cooling_energy_wh": round(
            float(np.sum(p_cool_nom * np.array(tr.u) ** 3) * dt_plant / 3600), 3
        ),
        "safety_interventions": interventions,
        "safety_reasons": reasons,
        "core_estimation_rmse_c": round(
            float(np.sqrt(np.mean((np.array(tr.t_core_est) - tc) ** 2))), 3
        ),
    }
    if isinstance(controller, MPCController) and controller.solve_ms:
        ms = np.array(controller.solve_ms)
        metrics |= {
            "solve_ms_p50": round(float(np.median(ms)), 1),
            "solve_ms_p95": round(float(np.percentile(ms, 95)), 1),
            "solve_ms_max": round(float(ms.max()), 1),
            "iterations_p50": int(np.median(controller.iterations)),
        }
    return metrics, tr
