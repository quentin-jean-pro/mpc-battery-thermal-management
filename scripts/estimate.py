"""Score the core-temperature estimators against the embedded thermocouple on held-out cells.

The EKF sees current, terminal voltage and casing temperature only.

    uv run python scripts/estimate.py      (~5 min)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from battmpc.data.m50 import load_cycling, resample_segments
from battmpc.estimation.ekf import EKFConfig, run_ekf
from battmpc.identification.heat import coulomb_soc, reversible_features
from battmpc.identification.thermal import simulate_thermal
from battmpc.model.cell import TC, CellModel, CellParams
from battmpc.model.ocv import OCVTable

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "docs" / "figures"
DT = 10.0
SEGMENTS_PER_CELL = 6
SOC_INIT_ERROR = 0.10


def open_loop(s, z: np.ndarray, ocv: OCVTable, th_params: dict, t_amb: float, lab: dict):
    """Free-run thermal prediction driven by the measured heat at a given SOC trajectory."""
    with torch.no_grad():
        u_ocv = ocv(torch.tensor(np.clip(z, -0.05, 1.05))).numpy()
    q = s.i * (s.v - u_ocv)
    feat = reversible_features(s, z)
    tc, _ = simulate_thermal(
        th_params, t_amb, q[:-1], s.t_surf[0], s.t_surf[0], DT, feat[:-1], lab["dudt_mv_k"]
    )
    return tc


def main() -> None:
    t0 = time.time()
    ident = json.loads((RES / "identification.json").read_text())
    p = CellParams.from_json(RES / "params.json")
    ocv = OCVTable.from_json(RES / "ocv.json")
    model = CellModel(p, ocv)
    lab = ident["thermal_lab"]
    t_amb = lab["t_amb_c"]
    th_params = lab["params"]

    agg: dict[str, list] = {
        k: []
        for k in (
            "open_loop",
            "open_loop_oracle_soc",
            "ekf",
            "ekf_ambient_bias",
            "ekf_soc_init_error",
        )
    }
    soc_err, soc_err_bad_init, seg_hours = [], [], 0.0
    example = None
    for cell in ident["test_cells"]:
        segs = [
            s
            for s in resample_segments(load_cycling(cell), DT)
            if np.isfinite(s.t_core).mean() > 0.99
        ]
        segs = sorted(segs, key=len, reverse=True)[:SEGMENTS_PER_CELL]
        for s in segs:
            seg_hours += len(s) * DT / 3600
            z_ref = coulomb_soc(s, p.capacity_ah)
            # causal SOC initialisation: first voltage corrected for the ohmic + polarisation
            # drop (most records start under a 1C load, where raw V reads ~18 points low)
            z0 = float(ocv.inverse(s.v[0] - s.i[0] * (p.r0_ref + p.r1)))
            z_causal = z0 + np.concatenate([[0.0], np.cumsum(s.i[:-1])]) * DT / 3600 / p.capacity_ah

            # open loop with the EKF's information only (causal) ...
            tc_ol = open_loop(s, z_causal, ocv, th_params, t_amb, lab)
            # ... and with an oracle SOC re-anchored at every end of charge (uses the future):
            # isolates the thermal-model error from the SOC error
            tc_oracle = open_loop(
                s, np.where(np.isfinite(z_ref), z_ref, z_causal), ocv, th_params, t_amb, lab
            )
            x = run_ekf(model, DT, s.i, s.v, s.t_surf, t_amb, z0)
            xb = run_ekf(model, DT, s.i, s.v, s.t_surf, t_amb, z0, EKFConfig(augment_ambient=True))
            xw = run_ekf(model, DT, s.i, s.v, s.t_surf, t_amb, min(z0 + SOC_INIT_ERROR, 1.0))
            for key, est in (
                ("open_loop", tc_ol),
                ("open_loop_oracle_soc", tc_oracle),
                ("ekf", x[:, TC]),
                ("ekf_ambient_bias", xb[:, TC]),
                ("ekf_soc_init_error", xw[:, TC]),
            ):
                agg[key].append(est - s.t_core)
            soc_err.append(x[:, 0] - z_ref)
            soc_err_bad_init.append(xw[:, 0] - z_ref)
            if example is None and cell == ident["test_cells"][0]:
                example = (cell, s, tc_ol, x, xw)

    def stats(errs, skip=30):  # skip the first 5 min of each run (initial convergence)
        e = np.concatenate([x[skip:] for x in errs])
        return {
            "rmse_c": round(float(np.sqrt(np.nanmean(e**2))), 3),
            "p95_abs_c": round(float(np.nanpercentile(np.abs(e), 95)), 3),
            "max_abs_c": round(float(np.nanmax(np.abs(e))), 3),
        }

    out = {
        "inputs_used_by_ekf": ["current", "terminal voltage", "casing temperature"],
        "scored_against": "embedded core thermocouple (never fed to the filter)",
        "held_out_cells": ident["test_cells"],
        "hours_evaluated": round(seg_hours, 1),
        "core_temperature": {k: stats(v) for k, v in agg.items()},
        "soc_rmse_pct": round(
            float(np.sqrt(np.nanmean(np.concatenate([e[30:] for e in soc_err]) ** 2)) * 100), 2
        ),
        "soc_rmse_pct_with_10pt_init_error_after_1h": round(
            float(
                np.sqrt(np.nanmean(np.concatenate([e[360:] for e in soc_err_bad_init]) ** 2)) * 100
            ),
            2,
        ),
        "runtime_s": round(time.time() - t0, 1),
    }
    (RES / "estimation.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))

    cell, s, tc_ol, x, xw = example
    h = (s.t - s.t[0]) / 3600
    fig, axes = plt.subplots(
        2, 1, figsize=(8, 5.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.4]}
    )
    ax = axes[0]
    ax.plot(h, s.t_core, color="k", lw=1.6, label="core, thermocouple (ground truth)")
    ax.plot(h, x[:, TC], color="C3", label="core, EKF (I, V, T_casing only)")
    ax.plot(h, tc_ol, ":", color="C1", label="core, open-loop model")
    ax.plot(h, s.t_surf, color="C0", alpha=0.6, label="casing, measured")
    ax.set(ylabel="Temperature [°C]", title=f"Held-out cell {cell}: core-temperature estimation")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot(
        h,
        (x[:, 0] - coulomb_soc(s, CellParams.from_json(RES / "params.json").capacity_ah)) * 100,
        color="C2",
        label="SOC error, EKF",
    )
    ax.plot(
        h,
        (xw[:, 0] - coulomb_soc(s, CellParams.from_json(RES / "params.json").capacity_ah)) * 100,
        "--",
        color="C2",
        alpha=0.7,
        label=f"SOC error, init +{SOC_INIT_ERROR:.0%}",
    )
    ax.set(xlabel="time [h]", ylabel="SOC err. [%]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "ekf_core_estimation.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
