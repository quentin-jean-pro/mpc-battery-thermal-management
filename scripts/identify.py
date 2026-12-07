"""Identify the electro-thermal model on measured LG M50 data and validate it on held-out cells.

Every number quoted in the README comes from results/identification.json written here.

    uv run python scripts/identify.py            (~5 min on a laptop CPU)
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from battmpc.data.m50 import INSTRUMENTED, load_cycling, load_rpt, resample_segments
from battmpc.identification.electrical import (
    evaluate_ecm,
    extract_ocv,
    fit_ecm,
    prepare_rpt_block,
    pulse_windows,
)
from battmpc.identification.heat import (
    ENTROPIC_KNOTS,
    coulomb_soc,
    heat_series,
    reversible_features,
    thermal_windows,
    validate_open_loop,
)
from battmpc.identification.thermal import PARAMS, fit_thermal, simulate_thermal
from battmpc.model.cell import CellParams

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "docs" / "figures"
TRAIN = "VP010"
DT = 10.0
WINDOW_S = 2 * 3600
# Casing heat capacity is not identifiable from these data (it collapses to 0 and is
# -0.98 correlated with C_core). It is pinned to a physical prior: ~7 g steel can x 0.5 J/(g K).
C_SURF_PRIOR = 4.0
# Not observable in a 25 °C chamber: literature-range assumptions, varied in the sensitivity study.
R0_EA_K = 3000.0
G_COOL = 0.6


def r(x, n=3):
    return None if x is None else round(float(x), n)


def main() -> None:
    t0 = time.time()
    RES.mkdir(exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    out: dict = {
        "dataset": "Warwick LG M50 core-temperature dataset, doi:10.17632/bf6fksxpp2.2 (CC BY 4.0)",
        "train_cell": TRAIN,
        "test_cells": [c for c in INSTRUMENTED if c != TRAIN],
    }

    # ---------------------------------------------------------------- electrical
    blocks = {c: prepare_rpt_block((lambda d: d[d.rpt == 1])(load_rpt(c))) for c in INSTRUMENTED}
    ocvs, ocv_diag = {}, {}
    for c, b in blocks.items():
        ocvs[c], ocv_diag[c] = extract_ocv(b)
    out["ocv"] = {
        c: {k: (r(v) if isinstance(v, float) else v) for k, v in d.items()}
        for c, d in ocv_diag.items()
    }

    wins = {c: pulse_windows(b) for c, b in blocks.items()}
    ecm = {}
    for n_rc in (1, 2):
        fit, theta = fit_ecm(blocks[TRAIN], ocvs[TRAIN], wins[TRAIN], n_rc=n_rc)
        tests = {
            c: evaluate_ecm(theta, n_rc, blocks[c], ocvs[c], wins[c]) for c in out["test_cells"]
        }
        ecm[n_rc] = (fit, theta)
        out[f"ecm_{n_rc}rc"] = {
            "r0_mohm": r(fit.r0 * 1e3),
            "r_mohm": [r(x * 1e3) for x in fit.r],
            "tau_s": [r(x, 1) for x in fit.tau],
            "train_rmse_mv": r(fit.rmse_mv, 2),
            "n_windows": len(wins[TRAIN]),
            "test_rmse_mv": {c: r(t.rmse_mv, 2) for c, t in tests.items()},
        }
    gain = np.mean(
        [
            out["ecm_1rc"]["test_rmse_mv"][c] - out["ecm_2rc"]["test_rmse_mv"][c]
            for c in out["test_cells"]
        ]
    )
    chosen = 2 if gain > 0.5 else 1  # a second branch must buy > 0.5 mV on held-out cells
    out["ecm_selected"] = {
        "n_rc": chosen,
        "held_out_gain_of_2rc_mv": r(gain, 2),
        "rule": "keep 2RC only if it lowers held-out RMSE by > 0.5 mV",
    }
    if chosen != 1:
        raise SystemExit("2RC selected: extend battmpc.model.cell before continuing")
    e1 = ecm[1][0]

    # ---------------------------------------------------------------- thermal
    cyc = {c: load_cycling(c) for c in INSTRUMENTED}
    caps = {c: b.capacity_ah for c, b in blocks.items()}
    fixed = {"c_surf": C_SURF_PRIOR}

    def windows(c, rev):
        return thermal_windows(cyc[c], ocvs[c], caps[c], DT, WINDOW_S, reversible=rev)

    variants = {}
    for name, rev, obs in [
        ("lab_no_entropic", False, True),
        ("lab", True, True),
        ("surface_only", True, False),
    ]:
        f = fit_thermal(windows(TRAIN, rev), DT, observe_core=obs, fixed=fixed, max_iter=200)
        val = {
            c: validate_open_loop(
                cyc[c], ocvs[c], caps[c], f.params, f.t_amb, f.entropic if rev else None
            )
            for c in out["test_cells"]
        }
        variants[name] = f
        out[f"thermal_{name}"] = {
            "params": {k: r(v, 3) for k, v in f.params.items()},
            "t_amb_c": r(f.t_amb, 2),
            "dudt_mv_k": [r(x, 3) for x in f.entropic],
            "train_rmse_surf_c": r(f.rmse_surf),
            "train_rmse_core_c": r(f.rmse_core),
            "fisher_rel_std": {k: r(v, 4) for k, v in f.rel_std.items()},
            "corr_free_params": {"order": f.free, "matrix": np.round(f.corr, 2).tolist()},
            "fisher_condition_number": float(f"{f.cond:.3g}"),
            "held_out_open_loop": {
                c: {k: (r(v) if isinstance(v, float) else v) for k, v in d.items()}
                for c, d in val.items()
            },
        }

    # empirical uncertainty: refit the selected model on each instrumented cell. These
    # per-cell models also serve as "plants" in the closed-loop benchmark, so that the
    # controller (VP010 model) always runs against a *different* cell.
    per_cell = {
        c: fit_thermal(windows(c, True), DT, observe_core=True, fixed=fixed, max_iter=200)
        for c in INSTRUMENTED
    }
    spread = {c: f.params for c, f in per_cell.items()}
    for c, f in per_cell.items():
        e_c, _ = fit_ecm(blocks[c], ocvs[c], wins[c], n_rc=1)
        CellParams(
            capacity_ah=caps[c],
            r0_ref=e_c.r0,
            r0_ea_k=R0_EA_K,
            r1=e_c.r[0],
            tau1=e_c.tau[0],
            c_core=f.params["c_core"],
            c_surf=f.params["c_surf"],
            r_cs=f.params["r_cs"],
            r_sa=f.params["r_sa"],
            g_cool=G_COOL,
            dudt_knots=list(map(float, ENTROPIC_KNOTS)),
            dudt_mv_k=f.entropic,
        ).to_json(RES / f"params_{c}.json")
        ocvs[c].to_json(RES / f"ocv_{c}.json")
    out["thermal_cross_cell_spread"] = {
        k: {
            "values": [r(spread[c][k]) for c in INSTRUMENTED],
            "rel_spread": r(
                np.std([spread[c][k] for c in INSTRUMENTED])
                / np.mean([spread[c][k] for c in INSTRUMENTED])
            ),
        }
        for k in PARAMS
        if k not in fixed
    }

    lab = variants["lab"]
    params = CellParams(
        capacity_ah=caps[TRAIN],
        r0_ref=e1.r0,
        r0_ea_k=R0_EA_K,
        r1=e1.r[0],
        tau1=e1.tau[0],
        c_core=lab.params["c_core"],
        c_surf=lab.params["c_surf"],
        r_cs=lab.params["r_cs"],
        r_sa=lab.params["r_sa"],
        g_cool=G_COOL,
        dudt_knots=list(map(float, ENTROPIC_KNOTS)),
        dudt_mv_k=lab.entropic,
    )
    params.to_json(RES / "params.json")
    ocvs[TRAIN].to_json(RES / "ocv.json")
    out["assumptions"] = {
        "c_surf_prior_j_k": C_SURF_PRIOR,
        "r0_ea_over_r_k": R0_EA_K,
        "g_cool_w_k": G_COOL,
        "note": "c_surf: non-identifiable, physical prior. r0_ea and g_cool: not excited by the "
        "dataset (25 °C chamber, no active cooling), literature-range assumptions.",
    }
    out["cell_params"] = asdict(params)
    out["runtime_s"] = round(time.time() - t0, 1)
    (RES / "identification.json").write_text(json.dumps(out, indent=2))

    _figures(blocks[TRAIN], ocvs[TRAIN], cyc, ocvs, caps, lab, ecm[1][1], wins[TRAIN], out)
    print(json.dumps({k: out[k] for k in ("ecm_selected", "ecm_1rc")}, indent=1))
    print("thermal lab held-out:", out["thermal_lab"]["held_out_open_loop"])
    print(f"done in {out['runtime_s']} s")


def _figures(b, ocv, cyc, ocvs, caps, lab, theta, wins, out):
    from battmpc.identification.electrical import _batch, _unpack, simulate_ecm

    # OCV
    fig, ax = plt.subplots(figsize=(6, 3.6))
    z = np.linspace(0, 1, 200)
    ax.plot(z * 100, ocv(torch.tensor(z)).numpy(), label="OCV (C/3 mean, recalibrated)")
    ax.set(xlabel="SOC [%]", ylabel="Voltage [V]", title=f"{TRAIN}: open-circuit voltage")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "ocv.png", dpi=150)
    plt.close(fig)

    # pulse fit (2C pulse at mid SOC)
    i, soc, v = _batch(b, wins)
    r0, rr, tau = _unpack(theta, 1)
    with torch.no_grad():
        vh = simulate_ecm(r0, rr, tau, ocv, i, soc)
    k = int(np.argmin(np.abs(soc[:, 0].numpy() - 0.5) + 10 * (i.min(1).values.numpy() > -5)))
    vh = vh[k] - (vh[k] - v[k]).mean()
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(v[k].numpy(), label="measured", lw=1.5)
    ax.plot(vh.numpy(), "--", label="1RC model", lw=1.2)
    ax.set(
        xlabel="time [s]",
        ylabel="Voltage [V]",
        title="2C discharge pulse + relaxation (SOC ≈ 50 %)",
    )
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "pulse_fit.png", dpi=150)
    plt.close(fig)

    # held-out thermal: longest fully-instrumented segment of each test cell
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, c in zip(axes, out["test_cells"], strict=True):
        segs = [s for s in resample_segments(cyc[c], DT) if np.isfinite(s.t_core).mean() > 0.99]
        s = max(segs, key=len)
        s = s.slice(0, min(len(s), int(12 * 3600 / DT)))
        q = heat_series(s, ocvs[c], caps[c])
        feat = reversible_features(s, coulomb_soc(s, caps[c]))
        tc, ts = simulate_thermal(
            lab.params, lab.t_amb, q[:-1], s.t_core[0], s.t_surf[0], DT, feat[:-1], lab.entropic
        )
        h = (s.t - s.t[0]) / 3600
        ax.plot(h, s.t_core, color="C3", label="core, measured (thermocouple)")
        ax.plot(h, tc, "--", color="C3", alpha=0.8, label="core, model (open loop)")
        ax.plot(h, s.t_surf, color="C0", label="casing, measured")
        ax.plot(h, ts, "--", color="C0", alpha=0.8, label="casing, model")
        ax.set(xlabel="time [h]", title=f"held-out cell {c}")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Temperature [°C]")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Free-run thermal prediction, model identified on {TRAIN} only", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "thermal_validation.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
