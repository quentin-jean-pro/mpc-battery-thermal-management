"""Two-node thermal model identification by multiple shooting, with identifiability analysis.

The heat source is not modelled here but *measured*: Q = I (V - OCV(SOC)) (irreversible heat
from the measured overpotential). The thermal network (C_core, C_surf, R_cs, R_sa, T_amb) is
then fitted on windows of a few hours. Each window restarts from its own initial state
(multiple shooting), which keeps gradients well conditioned on long records.

Two observation scenarios are compared on purpose:
  * ``observe_core=True``  -- lab setting, the embedded thermocouple is available;
  * ``observe_core=False`` -- production setting, only the casing is measured. The core
    initial temperature of each window then becomes an extra unknown, and the question is
    whether (C_core, R_cs) remain identifiable from surface data alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

PARAMS = ("c_core", "c_surf", "r_cs", "r_sa")


@dataclass
class ThermalWindow:
    q: np.ndarray  # irreversible heat [W], length N
    t_surf: np.ndarray  # measured casing temperature, length N+1
    t_core: np.ndarray  # measured core temperature, length N+1 (NaN allowed)
    feat: np.ndarray | None = None  # (N, K) reversible-heat regressors I*T*phi_j(SOC)


@dataclass
class ThermalFit:
    params: dict[str, float]
    t_amb: float
    observe_core: bool
    rmse_surf: float
    rmse_core: float | None
    rel_std: dict[str, float]  # 1-sigma relative std (white-noise Fisher bound)
    corr: np.ndarray  # correlation matrix of log-parameters
    cond: float  # condition number of the (marginal) Fisher information
    entropic: list[float] = field(default_factory=list)  # dU/dT at the SOC knots [mV/K]
    free: list[str] = field(default_factory=lambda: list(PARAMS))  # order of `corr`
    loss_history: list[float] = field(default_factory=list)


def _stack(windows: list[ThermalWindow]):
    n = min(len(w.q) for w in windows)
    t = lambda xs: torch.tensor(np.stack(xs), dtype=torch.float64)  # noqa: E731
    q = t([w.q[:n] for w in windows])
    ts = t([w.t_surf[: n + 1] for w in windows])
    tc = t([w.t_core[: n + 1] for w in windows])
    feat = t([w.feat[:n] for w in windows]) if windows[0].feat is not None else None
    return q, ts, tc, feat


def discretize(theta: torch.Tensor, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact ZOH discretisation of the uncooled (LTI) thermal network.

    x = [T_c, T_s], inputs w = [Q, T_a]:  x_{k+1} = Ad x_k + Bd w_k.
    Computed once per parameter vector -- this is what makes long multiple-shooting
    rollouts cheap (the cooled, time-varying case uses ``thermal_step`` instead).
    """
    c_c, c_s, r_cs, r_sa = torch.exp(theta)
    z = torch.zeros((), dtype=torch.float64)
    k_cs = 1.0 / r_cs
    row0 = torch.stack([-k_cs / c_c, k_cs / c_c, 1.0 / c_c, z])
    row1 = torch.stack([k_cs / c_s, -(k_cs + 1.0 / r_sa) / c_s, z, 1.0 / (r_sa * c_s)])
    m = torch.stack(
        [row0, row1, torch.zeros(4, dtype=torch.float64), torch.zeros(4, dtype=torch.float64)]
    )
    e = torch.linalg.matrix_exp(m * dt)
    return e[:2, :2], e[:2, 2:]


def _rollout(
    theta: torch.Tensor,
    t_amb: torch.Tensor,
    tc0: torch.Tensor,
    ts0: torch.Tensor,
    q: torch.Tensor,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    ad, bd = discretize(theta, dt)
    x = torch.stack([tc0, ts0], -1)  # (B, 2)
    drive = q[..., None] * bd[:, 0] + t_amb * bd[:, 1]  # (B, N, 2) input contribution
    xs = [x]
    for k in range(q.shape[1]):
        x = x @ ad.T + drive[:, k]
        xs.append(x)
    traj = torch.stack(xs, 1)
    return traj[..., 0], traj[..., 1]


def fit_thermal(
    windows: list[ThermalWindow],
    dt: float,
    observe_core: bool,
    init: dict[str, float] | None = None,
    t_amb0: float = 25.0,
    max_iter: int = 200,
    sigma_t: float = 0.05,
    fixed: dict[str, float] | None = None,
) -> ThermalFit:
    """Fit the thermal network. ``sigma_t`` is the temperature noise std used to scale the
    Fisher information (0.1 °C quantisation -> ~0.03 °C; 0.05 °C is a conservative value).
    ``fixed`` pins structurally non-identifiable parameters to a physical prior."""
    init = init or {"c_core": 60.0, "c_surf": 15.0, "r_cs": 1.5, "r_sa": 10.0}
    fixed = fixed or {}
    free = [k for k in PARAMS if k not in fixed]
    q, ts_m, tc_m, feat = _stack(windows)
    n_e = 0 if feat is None else feat.shape[-1]
    core_mask = torch.isfinite(tc_m)
    theta_free = torch.tensor(
        [np.log(init[k]) for k in free], dtype=torch.float64, requires_grad=True
    )

    def full(th: torch.Tensor) -> torch.Tensor:
        it = iter(range(len(free)))
        return torch.stack(
            [
                torch.tensor(np.log(fixed[k]), dtype=torch.float64) if k in fixed else th[next(it)]
                for k in PARAMS
            ]
        )

    theta = theta_free
    t_amb = torch.tensor(t_amb0, dtype=torch.float64, requires_grad=True)
    # reversible-heat coefficients in mV/K (well scaled for the optimiser)
    ent = torch.zeros(n_e, dtype=torch.float64, requires_grad=n_e > 0)
    # core initial state: measured in the lab scenario, an unknown per window otherwise
    tc0_meas = torch.where(core_mask[:, 0], tc_m[:, 0], ts_m[:, 0])
    tc0_free = tc0_meas.clone().requires_grad_(not observe_core)

    def q_eff(ent_):
        return q if feat is None else q + feat @ (ent_ * 1e-3)

    def residuals(theta_, t_amb_, tc0_, ent_) -> torch.Tensor:
        tc0 = tc0_ if not observe_core else tc0_meas
        tc_hat, ts_hat = _rollout(full(theta_), t_amb_, tc0, ts_m[:, 0], q_eff(ent_), dt)
        r = [(ts_hat - ts_m).flatten()]
        if observe_core:
            r.append((tc_hat - tc_m)[core_mask])
        return torch.cat(r) / sigma_t

    variables = [theta, t_amb] + ([ent] if n_e else []) + ([tc0_free] if not observe_core else [])
    opt = torch.optim.LBFGS(
        variables,
        lr=1.0,
        max_iter=max_iter,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
        history_size=20,
    )
    history: list[float] = []

    def closure():
        opt.zero_grad()
        loss = 0.5 * residuals(theta, t_amb, tc0_free, ent).pow(2).mean()
        loss.backward()
        history.append(float(loss.detach()))
        return loss

    opt.step(closure)

    # ---- identifiability: Gauss-Newton Fisher information at the optimum ---------------
    flat = torch.cat(
        [theta.detach(), t_amb.detach().reshape(1), ent.detach()]
        + ([tc0_free.detach()] if not observe_core else [])
    )
    n_theta = len(free)

    def res_flat(v: torch.Tensor) -> torch.Tensor:
        e_ = v[n_theta + 1 : n_theta + 1 + n_e]
        tc0_ = v[n_theta + 1 + n_e :] if not observe_core else None
        return residuals(v[:n_theta], v[n_theta], tc0_, e_)

    # few parameters, many residuals -> forward-mode is the cheap direction
    jac = torch.func.jacfwd(res_flat)(flat).detach().numpy()
    fim = jac.T @ jac
    cov_full = np.linalg.pinv(fim)
    cov = cov_full[:n_theta, :n_theta]  # marginal over nuisance parameters
    std = np.sqrt(np.clip(np.diag(cov), 0, None))
    corr = cov / np.outer(std, std)
    marg_info = np.linalg.pinv(cov)
    eig = np.linalg.eigvalsh(marg_info)
    cond = float(eig.max() / max(eig.min(), 1e-300))

    with torch.no_grad():
        tc0 = tc0_free if not observe_core else tc0_meas
        tc_hat, ts_hat = _rollout(full(theta), t_amb, tc0, ts_m[:, 0], q_eff(ent), dt)
        rmse_s = float(torch.sqrt(((ts_hat - ts_m) ** 2).mean()))
        rmse_c = (
            float(torch.sqrt(((tc_hat - tc_m)[core_mask] ** 2).mean())) if core_mask.any() else None
        )

    params = {k: float(v) for k, v in zip(PARAMS, torch.exp(full(theta.detach())), strict=True)}
    rel_std = {k: 0.0 for k in fixed} | {
        k: float(np.expm1(s)) for k, s in zip(free, std, strict=True)
    }
    return ThermalFit(
        params=params,
        t_amb=float(t_amb.detach()),
        observe_core=observe_core,
        rmse_surf=rmse_s,
        rmse_core=rmse_c,
        rel_std=rel_std,
        free=free,
        corr=corr,
        cond=cond,
        entropic=[float(x) for x in ent.detach()],
        loss_history=history,
    )


def simulate_thermal(
    params: dict[str, float],
    t_amb: float,
    q: np.ndarray,
    tc0: float,
    ts0: float,
    dt: float,
    feat: np.ndarray | None = None,
    entropic_mv_k: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Open-loop prediction on a held-out record (validation)."""
    if feat is not None and entropic_mv_k:
        q = q + feat @ (np.asarray(entropic_mv_k) * 1e-3)
    theta = torch.tensor([np.log(params[k]) for k in PARAMS], dtype=torch.float64)
    with torch.no_grad():
        tc, ts = _rollout(
            theta,
            torch.tensor(t_amb, dtype=torch.float64),
            torch.tensor([tc0], dtype=torch.float64),
            torch.tensor([ts0], dtype=torch.float64),
            torch.tensor(q[None, :], dtype=torch.float64),
            dt,
        )
    return tc[0].numpy(), ts[0].numpy()
