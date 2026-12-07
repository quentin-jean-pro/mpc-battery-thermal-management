"""Closed-loop benchmark: MPC vs datasheet CC-CV vs rule-based BMS, under plant/model mismatch.

* Controller model: identified on cell VP010 (results/params.json).
* Plants: the models identified on cells VP011 and VP012 -- the controller never runs on the
  cell it was identified on.
* Sensors: V and casing temperature only, 10 mV / 0.1 °C quantisation; EKF in the loop.
* Cooling hardware (assumption, not in the dataset): cold plate 0.25 W/K per cell, liquid
  loop at 30 °C (chiller derated by a heatwave), pump power 2 W/cell at full command (∝ u^3).
* Same safety filter for every strategy.

Writes results/benchmark.json, results/benchmark.md and docs/figures/closed_loop_*.png.

    uv run python scripts/benchmark.py          (~10 min)
"""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from battmpc.control.baselines import CCCV, RuleBasedBMS
from battmpc.control.mpc import MPC, MPCConfig
from battmpc.control.safety import SafetyConfig, SafetyFilter
from battmpc.model.cell import CellModel, CellParams
from battmpc.model.ocv import OCVTable
from battmpc.sim.closed_loop import MPCController, Scenario, simulate

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "docs" / "figures"
HARDWARE = {"g_cool": 0.25, "t_coolant_c": 30.0}
I_MAX = 7.5  # 1.5C
PLANTS = ("VP011", "VP012")
AMBIENTS = (25.0, 32.0, 38.0)


def load(name: str) -> tuple[CellParams, OCVTable]:
    p = CellParams.from_json(RES / f"params{name}.json")
    return dataclasses.replace(p, **HARDWARE), OCVTable.from_json(RES / f"ocv{name}.json")


def controllers(p: CellParams, ocv: OCVTable, model: CellModel, cfg: MPCConfig):
    return [
        CCCV(model, 0.7 * 5.0, name="CC-CV 0.7C (datasheet)"),
        RuleBasedBMS(model, I_MAX, name="Rule-based BMS 1.5C"),
        MPCController(MPC(p, ocv, cfg)),
    ]


def main() -> None:
    t0 = time.time()
    p_ctrl, ocv_ctrl = load("")
    model = CellModel(p_ctrl, ocv_ctrl)
    safety = SafetyFilter(model, 60.0, SafetyConfig(i_max=I_MAX))
    rows, traces = [], {}
    for plant_name in PLANTS:
        pp, po = load(f"_{plant_name}")
        plant = CellModel(pp, po)
        for ta in AMBIENTS:
            sc = Scenario(t_amb=ta, t_core0=ta + 2.0, t_surf0=ta + 1.5, seed=int(ta))
            for ctrl in controllers(p_ctrl, ocv_ctrl, model, MPCConfig(i_max=I_MAX)):
                m, tr = simulate(ctrl, plant, model, safety, sc)
                m |= {"plant": plant_name, "t_amb_c": ta}
                rows.append(m)
                traces[(plant_name, ta, ctrl.name)] = tr
                print(
                    f"{plant_name} {ta:.0f}°C {ctrl.name:28s} t80={m['time_to_target_min']} min "
                    f"Tmax={m['t_core_max_c']} ageing={m['ageing_proxy_h25']} "
                    f"cool={m['cooling_energy_wh']} Wh "
                    f"interv={m['safety_interventions']}"
                )

    # multi-objective trade-off: sweep the economic weights of the MPC (hot case)
    pareto = []
    pp, po = load("_VP012")
    plant = CellModel(pp, po)
    for w_soft in (0.5, 2.0, 8.0):
        for w_energy in (20.0, 100.0, 500.0):
            cfg = MPCConfig(i_max=I_MAX, w_soft=w_soft, w_energy=w_energy)
            m, _ = simulate(
                MPCController(MPC(p_ctrl, ocv_ctrl, cfg)),
                plant,
                model,
                safety,
                Scenario(t_amb=38.0, t_core0=40.0, t_surf0=39.5, seed=38),
            )
            pareto.append(
                {
                    "w_soft": w_soft,
                    "w_energy": w_energy,
                    **{
                        k: m[k]
                        for k in (
                            "time_to_target_min",
                            "ageing_proxy_h25",
                            "cooling_energy_wh",
                            "t_core_max_c",
                        )
                    },
                }
            )

    out = {
        "setup": {
            "controller_model": "VP010",
            "plants": list(PLANTS),
            "hardware_assumption": HARDWARE,
            "i_max_a": I_MAX,
            "t_max_core_c": 45.0,
            "soc": "10 % -> 80 %",
            "sensors": "V (10 mV) and casing T (0.1 °C), EKF in the loop",
        },
        "runs": rows,
        "pareto_38c": pareto,
        "runtime_s": round(time.time() - t0, 1),
    }
    (RES / "benchmark.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    _markdown(rows)
    _figures(traces, pareto)
    print(f"done in {out['runtime_s']} s")


def _markdown(rows):
    head = (
        "| Plant | T amb | Strategy | 10→80 % [min] | max T core [°C] | time > 45 °C [s] | "
        "ageing proxy [h@25 °C] | cooling [Wh] | safety interventions | EKF core RMSE [°C] | "
        "MPC solve p50 / p95 [ms] |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    lines = []
    for r in rows:
        solve = f"{r['solve_ms_p50']} / {r['solve_ms_p95']}" if "solve_ms_p50" in r else "-"
        lines.append(
            f"| {r['plant']} | {r['t_amb_c']:.0f} °C | {r['controller']} | "
            f"{r['time_to_target_min']} | {r['t_core_max_c']} | {r['time_above_t_max_s']:.0f} | "
            f"{r['ageing_proxy_h25']} | {r['cooling_energy_wh']} | {r['safety_interventions']} | "
            f"{r['core_estimation_rmse_c']} | {solve} |"
        )
    (RES / "benchmark.md").write_text(head + "\n".join(lines) + "\n")


def _figures(traces, pareto):
    fig, axes = plt.subplots(4, 1, figsize=(8, 10), sharex=True)
    for (plant, ta, name), tr in traces.items():
        if plant != "VP012" or ta != 38.0:
            continue
        h = np.array(tr.t) / 60
        axes[0].plot(h, tr.i, label=name)
        axes[1].plot(h, np.array(tr.u) * 100, label=name)
        axes[2].plot(h, tr.t_core, label=name)
        axes[3].plot(h, np.array(tr.soc) * 100, label=name)
    axes[2].axhline(45, color="k", ls="--", lw=1)
    axes[2].text(1, 45.2, "hard limit (core)", fontsize=8)
    axes[0].set_ylabel("current [A]")
    axes[1].set_ylabel("cooling command [%]")
    axes[2].set_ylabel("true core T [°C]")
    axes[3].set_ylabel("SOC [%]")
    axes[3].set_xlabel("time [min]")
    axes[0].set_title(
        "Heatwave charge (38 °C ambient, 30 °C coolant) -- plant = cell VP012, model = VP010"
    )
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "closed_loop_38c.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    t = [p["time_to_target_min"] for p in pareto]
    a = [p["ageing_proxy_h25"] for p in pareto]
    sc = ax.scatter(t, a, c=[p["cooling_energy_wh"] for p in pareto], cmap="viridis", s=50)
    plt.colorbar(sc, label="cooling energy [Wh]")
    ax.set(
        xlabel="time 10→80 % [min]",
        ylabel="ageing proxy [h @ 25 °C]",
        title="MPC trade-offs (weight sweep, 38 °C)",
    )
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "pareto_38c.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
