"""Measured heat source for thermal identification: Q = I (V - OCV(SOC))."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from battmpc.data.m50 import Series, resample_segments
from battmpc.identification.thermal import ThermalWindow, simulate_thermal
from battmpc.model.ocv import OCVTable

ENTROPIC_KNOTS = np.linspace(0.0, 1.0, 6)


def hat_basis(z: np.ndarray, knots: np.ndarray = ENTROPIC_KNOTS) -> np.ndarray:
    """Piecewise-linear (hat) basis on SOC knots, shape (len(z), len(knots))."""
    z = np.clip(z, knots[0], knots[-1])
    eye = np.eye(len(knots))
    return np.stack([np.interp(z, knots, eye[j]) for j in range(len(knots))], axis=-1)


def reversible_features(s: Series, soc: np.ndarray) -> np.ndarray:
    """Q_rev = I * T * dU/dT(SOC); with dU/dT = sum_j e_j phi_j(SOC) this is linear in e."""
    t_k = s.t_surf[:-1] + 273.15 if s.t_surf.size == s.i.size + 1 else s.t_surf + 273.15
    return (s.i * t_k)[:, None] * hat_basis(np.nan_to_num(soc, nan=0.5))


def coulomb_soc(
    s: Series, capacity_ah: float, v_full: float = 4.195, i_taper: float = 0.35
) -> np.ndarray:
    """SOC by Coulomb counting, re-anchored to 1.0 at every end of CV charge
    (V at the limit and current tapered below ~C/14), which removes drift between cycles."""
    ah = np.concatenate([[0.0], np.cumsum(s.i[:-1])]) * s.dt / 3600.0
    anchors = np.flatnonzero((s.v >= v_full) & (s.i > 0) & (s.i < i_taper))
    soc = np.full(s.t.size, np.nan)
    if anchors.size == 0:
        return soc
    # take the last sample of each CV phase as an anchor
    groups = np.split(anchors, np.flatnonzero(np.diff(anchors) > 1) + 1)
    ends = [g[-1] for g in groups]
    for k, a in enumerate(ends):
        # each anchor governs the samples from the previous anchor up to the next one
        lo = 0 if k == 0 else ends[k - 1] + 1
        hi = ends[k + 1] if k + 1 < len(ends) else s.t.size
        soc[lo:hi] = 1.0 + (ah[lo:hi] - ah[a]) / capacity_ah
    return soc


def heat_series(s: Series, ocv: OCVTable, capacity_ah: float) -> np.ndarray:
    z = coulomb_soc(s, capacity_ah)
    u_ocv = ocv(torch.tensor(np.clip(np.nan_to_num(z, nan=0.5), -0.05, 1.05))).numpy()
    q = s.i * (s.v - u_ocv)
    q[~np.isfinite(z)] = np.nan
    return q


def thermal_windows(
    df: pd.DataFrame,
    ocv: OCVTable,
    capacity_ah: float,
    dt: float,
    window_s: float,
    reversible: bool = True,
) -> list[ThermalWindow]:
    """Cut every clean segment into fixed-length windows (multiple shooting)."""
    n = int(window_s / dt)
    out = []
    for s in resample_segments(df, dt):
        q = heat_series(s, ocv, capacity_ah)
        feat = reversible_features(s, coulomb_soc(s, capacity_ah)) if reversible else None
        for a in range(0, len(s) - n - 1, n):
            qa = q[a : a + n]
            ts = s.t_surf[a : a + n + 1]
            if np.isfinite(qa).all() and np.isfinite(ts).all():
                out.append(
                    ThermalWindow(
                        qa, ts, s.t_core[a : a + n + 1], None if feat is None else feat[a : a + n]
                    )
                )
    return out


def validate_open_loop(
    df: pd.DataFrame,
    ocv: OCVTable,
    capacity_ah: float,
    params: dict,
    t_amb: float,
    entropic: list[float] | None,
    dt: float = 10.0,
) -> dict:
    """Free-run simulation over whole held-out segments (hours long), started from the
    measured temperatures only: the hardest, most honest validation of the thermal model."""
    errs_c, errs_s, peak = [], [], []
    for s in resample_segments(df, dt):
        q = heat_series(s, ocv, capacity_ah)
        ok = np.isfinite(q)
        if not ok.all() or not np.isfinite(s.t_surf[0]):
            continue
        feat = reversible_features(s, coulomb_soc(s, capacity_ah)) if entropic else None
        tc0 = s.t_core[0] if np.isfinite(s.t_core[0]) else s.t_surf[0]
        tc, ts = simulate_thermal(
            params,
            t_amb,
            q[:-1],
            tc0,
            s.t_surf[0],
            dt,
            None if feat is None else feat[:-1],
            entropic,
        )
        errs_s.append(ts - s.t_surf)
        m = np.isfinite(s.t_core)
        if m.any():
            errs_c.append((tc - s.t_core)[m])
            peak.append(abs(np.nanmax(tc) - np.nanmax(s.t_core)))
    ec, es = np.concatenate(errs_c) if errs_c else np.array([np.nan]), np.concatenate(errs_s)
    return {
        "segments": len(errs_s),
        "hours": float(es.size * dt / 3600),
        "rmse_core_c": float(np.sqrt(np.nanmean(ec**2))),
        "max_abs_core_c": float(np.nanmax(np.abs(ec))),
        "rmse_surf_c": float(np.sqrt(np.mean(es**2))),
        "peak_core_err_c_mean": float(np.mean(peak)) if peak else None,
    }
