"""OCV extraction and equivalent-circuit identification from the reference performance test.

RPT protocol (per block, 25 °C chamber): C/3 CC-CV charge to 4.2 V, then four SOC levels
reached by C/3 discharge steps; at each level a 2C/30 s discharge pulse, a C/3/180 s charge
pulse, a C/2/30 s discharge pulse and a C/3/45 s charge pulse, each followed by 20 min rest.

* OCV(SOC): mean of the C/3 charge and C/3 discharge curves on a common SOC grid (cancels the
  symmetric overpotential, averages the hysteresis), checked against the relaxed voltages at
  the end of every >= 20 min rest.
* ECM: R0 + n RC branches (n = 1 or 2), fitted on the whole pulse sequence by simulation-error
  minimisation (torch L-BFGS, log-parameters, ordered time constants). n is chosen on a
  held-out cell, not on the training fit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from battmpc.model.ocv import OCVTable

REST, CURRENT, CV = 3.0, 1.0, 2.0
NOMINAL_AH = 5.0  # the cycler programs C-rates against the datasheet capacity


@dataclass
class RPTBlock:
    t: np.ndarray  # [s], 1 s grid
    i: np.ndarray  # [A], + charge
    v: np.ndarray  # [V]
    soc: np.ndarray  # coulomb-counted, 1.0 at the end of the CV phase
    status: np.ndarray
    capacity_ah: float  # C/3 discharge capacity (full -> 2.5 V)


def prepare_rpt_block(df: pd.DataFrame) -> RPTBlock:
    """Resample to 1 s, convert mA/mAh to SI, and coulomb-count SOC from the CV end."""
    d = df.sort_values("t_s")
    t0 = d.t_s.iloc[0]
    sec = np.floor(d.t_s.to_numpy() - t0).astype(int)
    g = d.assign(_s=sec).groupby("_s")
    agg = pd.DataFrame(
        {
            "i": g.current_a.mean() / 1000.0,
            "v": g.voltage_v.mean(),
            "status": g.status.agg(lambda s: s.mode().iloc[0]),
        }
    ).reindex(np.arange(sec.max() + 1))
    agg["i"] = agg["i"].fillna(0.0)
    agg[["v", "status"]] = agg[["v", "status"]].ffill()
    i = agg.i.to_numpy()
    ah = np.concatenate([[0.0], np.cumsum(i[:-1])]) / 3600.0  # charge throughput [Ah]
    status = agg.status.to_numpy()

    # "full" reference = end of the last CV phase (the one preceding the pulse sequence);
    # capacity = charge removed from there to the final low-voltage cutoff (C/3 + pulses)
    cv_idx = np.flatnonzero(status == CV)
    if cv_idx.size == 0:
        raise ValueError("RPT block without a CV phase")
    ref = int(cv_idx[-1])
    capacity = float(ah[ref] - ah[ref:].min())
    soc = 1.0 + (ah - ah[ref]) / capacity
    return RPTBlock(agg.index.to_numpy(float), i, agg.v.to_numpy(), soc, status, capacity)


def _phase_curve(b: RPTBlock, mask: np.ndarray, grid: np.ndarray) -> np.ndarray:
    z, v = b.soc[mask], b.v[mask]
    order = np.argsort(z)
    z, v = z[order], v[order]
    keep = np.concatenate([[True], np.diff(z) > 1e-6])
    return np.interp(grid, z[keep], v[keep], left=np.nan, right=np.nan)


def extract_ocv(b: RPTBlock, n_grid: int = 101) -> tuple[OCVTable, dict]:
    grid = np.linspace(0.0, 1.0, n_grid)
    i_c3 = NOMINAL_AH / 3.0
    near = lambda target: np.abs(np.abs(b.i) - target) < 0.05 * target  # noqa: E731
    chg = _phase_curve(b, (b.status == CURRENT) & (b.i > 0) & near(i_c3) & (b.soc < 0.999), grid)
    # long C/3 discharge steps only (pulses are excluded by the duration filter)
    dmask = (b.status == CURRENT) & (b.i < 0) & near(i_c3)
    runs = np.split(np.flatnonzero(dmask), np.flatnonzero(np.diff(np.flatnonzero(dmask)) > 1) + 1)
    long_runs = np.concatenate([r for r in runs if r.size > 600]) if runs else np.array([], int)
    long_mask = np.zeros_like(dmask)
    long_mask[long_runs] = True
    dch = _phase_curve(b, long_mask, grid)

    raw = 0.5 * (chg + dch)
    valid = np.isfinite(raw)
    # ends: fall back on the single available branch, shifted by the mean half-gap
    half_gap = np.nanmean(0.5 * (chg - dch))
    raw = np.where(
        np.isfinite(raw), raw, np.where(np.isfinite(dch), dch + half_gap, chg - half_gap)
    )
    ok = np.isfinite(raw)
    grid, raw = grid[ok], raw[ok]

    # relaxed voltages: last sample of every rest >= 19 min, away from the SOC ends
    rest = (b.status == REST).astype(int)
    ends = np.flatnonzero(np.diff(rest) == -1)
    starts = np.flatnonzero(np.diff(rest) == 1)
    pts = []
    for e in ends:
        s0 = starts[starts < e]
        if s0.size and e - s0[-1] >= 1140 and 0.02 < b.soc[e] < 0.98:
            pts.append((b.soc[e], b.v[e]))
    pts = np.array(pts)

    # affine recalibration of the averaged curve on the relaxed points (2 parameters for
    # ~15 points: corrects the residual overpotential asymmetry without overfitting)
    base = np.interp(pts[:, 0], grid, raw)
    a = np.vstack([np.ones(len(pts)), pts[:, 0]]).T
    coef, *_ = np.linalg.lstsq(a, pts[:, 1] - base, rcond=None)
    table = OCVTable(grid, raw + coef[0] + coef[1] * grid)
    before = pts[:, 1] - base
    after = pts[:, 1] - table(torch.tensor(pts[:, 0])).numpy()
    diag = {
        "capacity_ah": b.capacity_ah,
        "c3_charge_discharge_gap_mv_median": float(np.nanmedian(chg - dch) * 1000),
        "measured_soc_range": [float(grid[valid[ok]].min()), float(grid[valid[ok]].max())],
        "relaxed_points": int(len(pts)),
        "relaxed_residual_mv_rms_before": float(np.sqrt(np.mean(before**2)) * 1000),
        "relaxed_residual_mv_rms": float(np.sqrt(np.mean(after**2)) * 1000),
        "relaxed_residual_mv_max": float(np.abs(after).max() * 1000),
        "affine_correction_mv": [float(coef[0] * 1000), float(coef[1] * 1000)],
    }
    return table, diag


# ----------------------------------------------------------------------------- ECM fit
@dataclass
class ECMFit:
    n_rc: int
    r0: float
    r: list[float]
    tau: list[float]
    rmse_mv: float
    max_err_mv: float
    offsets_mv: list[float]  # per-window OCV/hysteresis offset absorbed by the fit


def pulse_windows(
    b: RPTBlock, pre_s: int = 20, post_s: int = 1140, soc_range: tuple[float, float] = (0.05, 0.95)
) -> list[tuple[int, int]]:
    """Short current steps (<= 200 s) followed by >= 19 min rest: the classic pulse windows.

    Windows at the very top of charge are excluded: there the voltage limit and the OCV
    extrapolation dominate the error (measured: 18 mV RMS vs 2-7 mV elsewhere), and the
    controller never operates above 80 % SOC anyway."""
    on = (b.status == CURRENT) & (np.abs(b.i) > 0.3)
    idx = np.flatnonzero(on)
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if idx.size else []
    wins = []
    for r in runs:
        if 10 <= r.size <= 200:
            end = r[-1] + post_s
            in_range = soc_range[0] <= b.soc[r[0]] <= soc_range[1]
            if in_range and end < b.i.size and np.all(b.status[r[-1] + 1 : end] == REST):
                wins.append((int(r[0] - pre_s), int(end)))
    return wins


def _unpack(theta: torch.Tensor, n_rc: int):
    r0 = torch.exp(theta[0])
    r = [torch.exp(theta[1 + j]) for j in range(n_rc)]
    # ordered time constants: tau_1 = exp(a), tau_{j+1} = tau_j * (1 + exp(b_j))
    acc = torch.exp(theta[1 + n_rc])
    tau = [acc]
    for j in range(1, n_rc):
        acc = acc * (1 + torch.exp(theta[1 + n_rc + j]))
        tau.append(acc)
    return r0, r, tau


def simulate_ecm(r0, r, tau, ocv: OCVTable, i: torch.Tensor, soc: torch.Tensor, dt: float = 1.0):
    """Batched ECM voltage. i, soc: (W, L). Branches start relaxed (each window begins
    after >= 19 min of rest, i.e. > 10 tau of the fast branch)."""
    branches = [torch.zeros(i.shape[0], dtype=torch.float64) for _ in r]
    a = [torch.exp(-dt / tj) for tj in tau]
    vs = []
    for k in range(i.shape[1]):
        vs.append(ocv(soc[:, k]) + r0 * i[:, k] + sum(branches))
        branches = [
            aj * vj + rj * (1 - aj) * i[:, k] for vj, rj, aj in zip(branches, r, a, strict=True)
        ]
    return torch.stack(vs, 1)


def _batch(b: RPTBlock, wins):
    L = min(e - s for s, e in wins)
    take = lambda x: torch.tensor(np.stack([x[s : s + L] for s, _ in wins]), dtype=torch.float64)  # noqa: E731
    return take(b.i), take(b.soc), take(b.v)


def fit_ecm(
    b: RPTBlock, ocv: OCVTable, wins, n_rc: int = 1, max_iter: int = 200
) -> tuple[ECMFit, torch.Tensor]:
    i, soc, v = _batch(b, wins)
    init = [np.log(0.02)] + [np.log(0.01)] * n_rc + [np.log(10.0)] + [np.log(9.0)] * (n_rc - 1)
    theta = torch.tensor(init, dtype=torch.float64, requires_grad=True)
    off = torch.zeros(len(wins), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS(
        [theta, off],
        max_iter=max_iter,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-10,
        tolerance_change=1e-14,
    )

    def closure():
        opt.zero_grad()
        r0, r, tau = _unpack(theta, n_rc)
        loss = ((simulate_ecm(r0, r, tau, ocv, i, soc) + off[:, None] - v) ** 2).mean() * 1e6
        loss.backward()
        return loss

    opt.step(closure)
    return evaluate_ecm(theta.detach(), n_rc, b, ocv, wins), theta.detach()


def evaluate_ecm(theta: torch.Tensor, n_rc: int, b: RPTBlock, ocv: OCVTable, wins) -> ECMFit:
    """Error on (possibly held-out) windows; only the per-window offsets are re-estimated
    (closed form: mean residual), the dynamic parameters stay fixed."""
    i, soc, v = _batch(b, wins)
    r0, r, tau = _unpack(theta, n_rc)
    with torch.no_grad():
        err = simulate_ecm(r0, r, tau, ocv, i, soc) - v
        off = err.mean(1, keepdim=True)
        err = (err - off).numpy()
    return ECMFit(
        n_rc,
        float(r0),
        [float(x) for x in r],
        [float(x) for x in tau],
        float(np.sqrt(np.mean(err**2)) * 1000),
        float(np.abs(err).max() * 1000),
        [float(-x) * 1000 for x in off.ravel()],
    )
