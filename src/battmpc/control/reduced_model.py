"""Reduced control model with a hand-written adjoint gradient (embedded-grade MPC core).

Model reduction (singular perturbation): the casing node has a time constant
tau_s = C_s / (1/R_cs + 1/R_sa + g u) of a few seconds, two orders of magnitude below the
60 s control period. It is therefore treated as algebraic, which collapses the thermal part
to one scalar linear ODE for the core, discretised exactly:

    G(u)    = 1/R_sa + g u
    R(u)    = R_cs + 1/G(u)                       (core -> environment resistance)
    T_inf   = (T_a/R_sa + g u T_cool) / G(u)      (environment temperature seen by the core)
    lam     = exp(-dt / (C_c R(u)))
    T_c'    = lam T_c + (1 - lam) (T_inf + Q R(u))

Electrical part and heat source are those of battmpc.model.cell (1RC + entropic heat).
The plant keeps the full two-node model, so the reduction error is part of the benchmark.

The cost gradient w.r.t. the 2N inputs is obtained by reverse accumulation through the
rollout (adjoint), O(N) and allocation-free -- ~100x cheaper than generic autodiff here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from battmpc.model.cell import KELVIN, T_REF_K, CellParams
from battmpc.model.ocv import OCVTable

SOC_SMOOTH = 0.01


class PWL:
    """Scalar piecewise-linear function with derivative (extrapolate or clamp at the ends)."""

    def __init__(self, xs, ys, extrapolate: bool):
        self.xs, self.ys = np.asarray(xs, float), np.asarray(ys, float)
        self.slopes = np.diff(self.ys) / np.diff(self.xs)
        self.extrapolate = extrapolate

    def __call__(self, x: float) -> tuple[float, float]:
        xs = self.xs
        if not self.extrapolate and (x <= xs[0] or x >= xs[-1]):
            return (self.ys[0], 0.0) if x <= xs[0] else (self.ys[-1], 0.0)
        j = min(max(int(np.searchsorted(xs, x)) - 1, 0), len(xs) - 2)
        s = self.slopes[j]
        return self.ys[j] + s * (x - xs[j]), s


@dataclass
class CostWeights:
    soc_target: float
    t_soft: float
    t_max: float
    v_max: float
    p_cool_nom: float
    w_soc: float
    w_soft: float
    w_hard: float
    w_volt: float
    w_energy: float
    w_du: float


class ReducedModel:
    def __init__(self, p: CellParams, ocv: OCVTable, dt: float):
        self.p, self.dt = p, dt
        self.ocv = PWL(ocv.soc_np, ocv.ocv_np, extrapolate=True)
        self.ent = PWL(p.dudt_knots, np.asarray(p.dudt_mv_k) * 1e-3, extrapolate=False)
        self.a = math.exp(-dt / p.tau1)
        self.beta = dt / (3600.0 * p.capacity_ah)

    def r0(self, t: float) -> tuple[float, float]:
        p = self.p
        r = p.r0_ref * math.exp(p.r0_ea_k * (1.0 / (t + KELVIN) - 1.0 / T_REF_K))
        return r, -r * p.r0_ea_k / (t + KELVIN) ** 2

    def cost_and_grad(
        self,
        x0: np.ndarray,
        i: np.ndarray,
        u: np.ndarray,
        t_amb: np.ndarray,
        w: CostWeights,
        need_grad: bool = True,
    ):
        p, dt, a, beta = self.p, self.dt, self.a, self.beta
        n = i.size
        g, rsa, rcs, cc, tcool = p.g_cool, p.r_sa, p.r_cs, p.c_core, p.t_coolant_c
        z, v1, tc = float(x0[0]), float(x0[1]), float(x0[2])
        tape = []
        cost = 0.0
        tc_max, v_peak = -1e9, -1e9
        for k in range(n):
            ik, uk, ta = float(i[k]), float(u[k]), float(t_amb[k])
            r0, dr0 = self.r0(tc)
            e, de = self.ent(z)
            ocv, docv = self.ocv(z)
            q = ik * ik * r0 + ik * v1 + ik * (tc + KELVIN) * e
            G = 1.0 / rsa + g * uk
            R = rcs + 1.0 / G
            tinf = (ta / rsa + g * uk * tcool) / G
            lam = math.exp(-dt / (cc * R))
            tn = lam * tc + (1.0 - lam) * (tinf + q * R)
            zn = z + beta * ik
            vn = a * v1 + p.r1 * (1.0 - a) * ik
            vt = ocv + v1 + r0 * ik
            # stage cost
            # linear shortfall keeps a constant incentive up to the target (a quadratic one
            # vanishes near the target and lets thermal terms stall the charge). It is
            # smoothed over 1 % SOC (sqrt form of max(0, -dz)) so L-BFGS-B sees no kink;
            # overshoot is penalised quadratically so the current fades out at the target.
            dz = zn - w.soc_target
            root = math.sqrt(dz * dz + SOC_SMOOTH * SOC_SMOOTH)
            over = max(0.0, dz)
            c_soc = w.w_soc * 0.5 * (root - dz) + w.w_soc * 100.0 * over * over
            hs, hh, hv = max(0.0, tn - w.t_soft), max(0.0, tn - w.t_max), max(0.0, vt - w.v_max)
            c_t = w.w_soft * hs * hs + w.w_hard * hh * hh
            c_v = w.w_volt * hv * hv
            c_u = w.w_energy * w.p_cool_nom * uk**3 * dt / 3600.0
            c_du = w.w_du * (ik - float(i[k - 1])) ** 2 if k else 0.0
            cost += c_soc + c_t + c_v + c_u + c_du
            tc_max, v_peak = max(tc_max, tn), max(v_peak, vt)
            if need_grad:
                tape.append(
                    (ik, uk, z, v1, tc, r0, dr0, e, de, docv, q, G, R, tinf, lam, dz, hs, hh, hv)
                )
            z, v1, tc = zn, vn, tn
        if not need_grad:
            return cost, None, tc_max, v_peak

        gi, gu = np.zeros(n), np.zeros(n)
        lz = lv = lt = 0.0  # adjoints of the state at step k+1
        for k in range(n - 1, -1, -1):
            ik, uk, z, v1, tc, r0, dr0, e, de, docv, q, G, R, tinf, lam, dz, hs, hh, hv = tape[k]
            # add stage-cost sensitivities to the adjoints of (zn, tn) and to vt
            root = math.sqrt(dz * dz + SOC_SMOOTH * SOC_SMOOTH)
            gzn = lz + w.w_soc * 0.5 * (dz / root - 1.0) + 2 * w.w_soc * 100.0 * max(0.0, dz)
            gtn = lt + 2 * w.w_soft * hs + 2 * w.w_hard * hh
            gvn = lv
            gvt = 2 * w.w_volt * hv
            # local derivatives
            om = 1.0 - lam
            dq_dt = ik * ik * dr0 + ik * e
            dq_dz = ik * (tc + KELVIN) * de
            dq_di = 2 * ik * r0 + v1 + (tc + KELVIN) * e
            dtn_dq = om * R
            dlam_dR = lam * dt / (cc * R * R)
            dtn_dR = dlam_dR * (tc - tinf - q * R) + om * q
            dR_du = -g / (G * G)
            dtinf_du = g * (tcool - tinf) / G
            dtn_du = dtn_dR * dR_du + om * dtinf_du
            # inputs
            gi[k] += gzn * beta + gvn * self.p.r1 * (1 - self.a) + gtn * dtn_dq * dq_di + gvt * r0
            gu[k] += gtn * dtn_du + 3 * w.w_energy * w.p_cool_nom * uk * uk * dt / 3600.0
            if k:
                d = 2 * w.w_du * (ik - tape[k - 1][0])
                gi[k] += d
                gi[k - 1] -= d
            # states at step k
            lz = gzn + gtn * dtn_dq * dq_dz + gvt * docv
            lv = gvn * self.a + gtn * dtn_dq * ik + gvt
            lt = gtn * (lam + dtn_dq * dq_dt) + gvt * dr0 * ik
        return cost, np.concatenate([gi, gu]), tc_max, v_peak
