"""Electro-thermal grey-box model of a cylindrical Li-ion cell.

Electrical part: one-RC equivalent circuit (R0, R1||C1) on top of an OCV(SOC) table, with an
Arrhenius temperature dependence of R0. Thermal part: two lumped nodes (core / casing):

    C_c dT_c/dt = Q - (T_c - T_s) / R_cs
    C_s dT_s/dt = (T_c - T_s) / R_cs - (T_s - T_a) / R_sa - g_cool u (T_s - T_coolant)

with heat Q = I^2 R0(T_c) + I V_1 + I (T_c + 273.15) dU/dT(SOC). The reversible (entropic)
term is piecewise-linear in SOC and identified from the core-temperature data: it was kept
because it lowers the held-out core-temperature error (see results/identification.json).

Discretisation is exact for a zero-order-hold on (I, u, T_a) over one step:
  * SOC: Coulomb counting,
  * V_1: closed-form exponential,
  * thermal: matrix exponential of the augmented affine system.
It is therefore unconditionally stable for any step size -- the reason this formulation was
preferred over explicit RK4 when using long control steps.

Everything is written in torch (float64) and broadcast over leading batch dimensions, so the
same code is differentiated w.r.t. *parameters* during identification and w.r.t. *inputs*
inside the MPC.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import torch

from battmpc.model.ocv import OCVTable

T_REF_K = 298.15
KELVIN = 273.15


@dataclass
class CellParams:
    capacity_ah: float = 4.85  # usable capacity at the test rate
    r0_ref: float = 0.020  # ohmic resistance at 25 °C [ohm]
    r0_ea_k: float = 2500.0  # Arrhenius activation energy / R [K]
    r1: float = 0.012  # polarisation resistance [ohm]
    tau1: float = 40.0  # polarisation time constant R1*C1 [s]
    c_core: float = 50.0  # core heat capacity [J/K]
    c_surf: float = 15.0  # casing heat capacity [J/K]
    r_cs: float = 2.0  # core -> casing thermal resistance [K/W]
    r_sa: float = 12.0  # casing -> ambient thermal resistance [K/W]
    g_cool: float = 0.5  # casing -> coolant conductance at full cooling (u = 1) [W/K]
    t_coolant_c: float = 25.0  # liquid-loop supply temperature (assumed chiller set-point)
    dudt_knots: list[float] = field(default_factory=lambda: list(np.linspace(0, 1, 6)))
    dudt_mv_k: list[float] = field(default_factory=lambda: [0.0] * 6)  # entropic coeff. [mV/K]

    def to_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def from_json(cls, path: Path) -> CellParams:
        raw = json.loads(Path(path).read_text())
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in known})

    def tensors(self) -> dict[str, torch.Tensor]:
        return {k: torch.as_tensor(v, dtype=torch.float64) for k, v in asdict(self).items()}


def dudt(p: dict[str, torch.Tensor], z: torch.Tensor) -> torch.Tensor:
    """Entropic coefficient [V/K], piecewise-linear in SOC (clamped at the ends)."""
    knots, vals = p["dudt_knots"], p["dudt_mv_k"] * 1e-3
    zc = torch.clamp(z, knots[0], knots[-1])
    idx = torch.clamp(torch.searchsorted(knots, zc.detach().contiguous()) - 1, 0, len(knots) - 2)
    w = (zc - knots[idx]) / (knots[idx + 1] - knots[idx])
    return vals[idx] * (1 - w) + vals[idx + 1] * w


# State layout ---------------------------------------------------------------------------
SOC, V1, TC, TS = 0, 1, 2, 3
N_STATES = 4


def r0_of_t(p: dict[str, torch.Tensor], t_core_c: torch.Tensor) -> torch.Tensor:
    return p["r0_ref"] * torch.exp(p["r0_ea_k"] * (1.0 / (t_core_c + KELVIN) - 1.0 / T_REF_K))


def thermal_step(
    p: dict[str, torch.Tensor],
    tc: torch.Tensor,
    ts: torch.Tensor,
    q: torch.Tensor,
    u: torch.Tensor,
    t_amb: torch.Tensor,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact ZOH step of the 2-node affine thermal system (batched 3x3 matrix exponential).

    The casing exchanges with the ambient through R_sa and, when cooling is on, with a liquid
    loop at T_coolant through a conductance g_cool * u (u in [0, 1] = pump/valve command)."""
    g_cool = p["g_cool"] * u
    g_out = 1.0 / p["r_sa"] + g_cool
    k_cs = 1.0 / p["r_cs"]
    shape = torch.broadcast_shapes(tc.shape, q.shape, u.shape, t_amb.shape)
    m = torch.zeros(*shape, 3, 3, dtype=torch.float64)
    m[..., 0, 0] = -k_cs / p["c_core"]
    m[..., 0, 1] = k_cs / p["c_core"]
    m[..., 1, 0] = k_cs / p["c_surf"]
    m[..., 1, 1] = -(k_cs + g_out) / p["c_surf"]
    m[..., 0, 2] = q / p["c_core"]
    t_cool = p["t_coolant_c"] if "t_coolant_c" in p else t_amb
    m[..., 1, 2] = (t_amb / p["r_sa"] + g_cool * t_cool) / p["c_surf"]
    phi = torch.linalg.matrix_exp(m * dt)
    tc_next = phi[..., 0, 0] * tc + phi[..., 0, 1] * ts + phi[..., 0, 2]
    ts_next = phi[..., 1, 0] * tc + phi[..., 1, 1] * ts + phi[..., 1, 2]
    return tc_next, ts_next


class CellModel:
    """Discrete-time cell model x_{k+1} = f(x_k, i_k, u_k, T_a,k), y_k = h(x_k, i_k)."""

    def __init__(self, params: CellParams | dict[str, torch.Tensor], ocv: OCVTable):
        self.p = params.tensors() if isinstance(params, CellParams) else params
        self.ocv = ocv

    # -- dynamics -------------------------------------------------------------------------
    def step(
        self,
        x: torch.Tensor,
        i: torch.Tensor,
        u: torch.Tensor,
        t_amb: torch.Tensor,
        dt: float,
    ) -> torch.Tensor:
        p = self.p
        z, v1, tc, ts = x[..., SOC], x[..., V1], x[..., TC], x[..., TS]
        q = self.heat(x, i)
        a = torch.exp(-dt / p["tau1"])
        z_next = z + dt * i / (3600.0 * p["capacity_ah"])
        v1_next = a * v1 + p["r1"] * (1.0 - a) * i
        tc_next, ts_next = thermal_step(p, tc, ts, q, u, t_amb, dt)
        return torch.stack([z_next, v1_next, tc_next, ts_next], dim=-1)

    def terminal_voltage(self, x: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
        return self.ocv(x[..., SOC]) + x[..., V1] + r0_of_t(self.p, x[..., TC]) * i

    def heat(self, x: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
        tc = x[..., TC]
        irreversible = i * i * r0_of_t(self.p, tc) + i * x[..., V1]
        reversible = i * (tc + KELVIN) * dudt(self.p, x[..., SOC])
        return irreversible + reversible

    # -- rollouts ------------------------------------------------------------------------
    def simulate(
        self,
        x0: torch.Tensor,
        i: torch.Tensor,
        u: torch.Tensor,
        t_amb: torch.Tensor,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Roll out N steps. Inputs have shape (..., N). Returns states (..., N+1, 4) and
        terminal voltages (..., N) aligned with the inputs."""
        n = i.shape[-1]
        u = torch.broadcast_to(u, i.shape)
        t_amb = torch.broadcast_to(t_amb, i.shape)
        xs = [x0]
        vs = []
        x = x0
        for k in range(n):
            vs.append(self.terminal_voltage(x, i[..., k]))
            x = self.step(x, i[..., k], u[..., k], t_amb[..., k], dt)
            xs.append(x)
        return torch.stack(xs, dim=-2), torch.stack(vs, dim=-1)

    def jacobians(
        self, x: torch.Tensor, i: float, u: float, t_amb: float, dt: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Local linearisation for the EKF: F = df/dx, H = dh/dx and h(x)."""
        x = x.detach().clone().requires_grad_(True)
        it, ut, ta = (torch.as_tensor(v, dtype=torch.float64) for v in (i, u, t_amb))
        f = torch.autograd.functional.jacobian(lambda s: self.step(s, it, ut, ta, dt), x)
        h = torch.autograd.functional.jacobian(lambda s: self.terminal_voltage(s, it), x)
        return f, h, self.terminal_voltage(x, it).detach()
