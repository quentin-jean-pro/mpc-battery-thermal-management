<!-- Generated file: edit docs/README.template.md, then run `uv run python scripts/render_readme.py`.
     Every number below is pulled from results/*.json; CI fails if this file drifts. -->

# Thermally-constrained fast charging: grey-box identification, core-temperature EKF and MPC

Identify an electro-thermal model of a Li-ion cell **on measured open data**, estimate the
**core temperature from casing-only sensing**, and use both in a **constrained MPC** that
charges faster than a rule-based BMS without exceeding the core-temperature limit — all
validated on cells the model was **not** identified on.

> **Provenance.** During my R&D apprenticeship I worked on grey-box thermal modelling,
> Kalman state estimation and embedded MPC for a confidential application. This repository
> re-implements those *methods* from scratch on a public dataset and a different system
> (a 21700 Li-ion cell). It contains no code, data or parameters from that work.

## Results at a glance

| | |
|---|---|
| Electrical model (1RC, selected on held-out cells) | {{ident.ecm_1rc.test_rmse_mv.VP011}} / {{ident.ecm_1rc.test_rmse_mv.VP012}} mV RMS on pulse tests of two unseen cells |
| Thermal model, free-run over {{ident.thermal_lab.held_out_open_loop.VP012.hours}} h of an unseen cell | core {{ident.thermal_lab.held_out_open_loop.VP012.rmse_core_c}} °C RMS |
| Core temperature from casing + V + I only (EKF), {{est.hours_evaluated}} h on unseen cells | **{{est.core_temperature.ekf.rmse_c}} °C RMS**, p95 {{est.core_temperature.ekf.p95_abs_c}} °C (open-loop model: {{est.core_temperature.open_loop.rmse_c}} °C) |
| Heatwave charge 10→80 % (38 °C), controller ≠ plant cell | MPC {{bench.runs.17.time_to_target_min}} min, rule-based BMS {{bench.runs.16.time_to_target_min}} min, datasheet CC-CV {{bench.runs.15.time_to_target_min}} min; core max {{bench.runs.17.t_core_max_c}} °C (limit 45 °C) |
| Cooling energy, MPC vs rule-based BMS, same charge time | **{{bench.runs.17.cooling_energy_wh}} vs {{bench.runs.16.cooling_energy_wh}} Wh** at 38 °C, **{{bench.runs.14.cooling_energy_wh}} vs {{bench.runs.13.cooling_energy_wh}} Wh** at 32 °C |
| MPC solve time (80 decision variables, pure Python, laptop CPU) | p50 / p95 {{bench.runs.17.solve_ms_p50}} / {{bench.runs.17.solve_ms_p95}} ms in the hot case |

```mermaid
flowchart LR
  D[(Warwick LG M50 data<br/>V, I, T_casing, T_core)] --> ID[Identification<br/>OCV, 1RC, 2-node thermal<br/>+ entropic heat]
  ID --> M[Cell model<br/>exact ZOH, torch]
  M --> EKF[EKF<br/>SOC, T_core from V, I, T_casing]
  M --> R[Reduced model<br/>+ adjoint gradient]
  R --> MPC[MPC<br/>L-BFGS-B, warm start]
  EKF --> MPC
  MPC --> SF[Safety filter<br/>deterministic]
  SF --> P[Plant = another cell's model<br/>+ sensor noise/quantisation]
  P --> EKF
```

## 1. Data

[Gulsoy et al., *Dataset of internal temperature during lithium-ion battery ageing*](https://doi.org/10.17632/bf6fksxpp2.2)
(University of Warwick, CC BY 4.0): LG INR21700-M50 cells, three of them with a
**thermocouple embedded in the core**. Used here: 1C/C/3 cycling (1 Hz) and reference
performance tests with pulses up to 2C (0.1 mV resolution). `scripts/prepare_m50.py`
downloads (SHA-256 checked) and converts the MATLAB tables to parquet. Real-world issues it
handles: cycler clock restarting at every file, a disconnected thermocouple logging
−3276.8 °C, and a temperature logger on its own clock — re-aligned by FFT cross-correlation of
I² with dT/dt, and **dropped rather than guessed** when the correlation is weak.

## 2. Model

* Electrical: OCV(SOC) + R0(T) + one RC branch. R0 follows Arrhenius in temperature.
* Thermal: two nodes (core, casing), heat Q = I²R0 + I·V₁ + I·T·dU/dT(SOC) (irreversible +
  reversible/entropic), casing → ambient and casing → coolant loop.
* Discretisation is **exact** under zero-order hold (matrix exponential), hence unconditionally
  stable for any step; the code is torch so the same model is differentiated w.r.t. parameters
  (identification) and inputs (control).

## 3. Identification (train: cell {{ident.train_cell}}, test: {{ident.test_cells.0}}, {{ident.test_cells.1}})

**OCV**: mean of C/3 charge and discharge, affinely recalibrated on relaxed voltages
({{ident.ocv.VP010.relaxed_residual_mv_rms}} mV RMS after vs {{ident.ocv.VP010.relaxed_residual_mv_rms_before}} mV before).

**Equivalent circuit**: fitted on pulse windows with one free voltage offset per window
(absorbs local OCV error/hysteresis, so R and τ only explain the transient shape).
R0 = {{ident.ecm_1rc.r0_mohm}} mΩ, R1 = {{ident.ecm_1rc.r_mohm.0}} mΩ, τ = {{ident.ecm_1rc.tau_s.0}} s.
A second RC branch was tested and **rejected**: it gains only {{ident.ecm_selected.held_out_gain_of_2rc_mv}} mV on held-out cells.

![pulse](docs/figures/pulse_fit.png)

**Thermal network, by multiple shooting** (2 h windows, L-BFGS on log-parameters), with and
without the core sensor — the question being *what can a production pack, which only measures
the casing, actually identify?*

| | with core thermocouple | casing only |
|---|---|---|
| correlation C_core ↔ R_cs | {{ident.thermal_lab.corr_free_params.matrix.0.1}} | **{{ident.thermal_surface_only.corr_free_params.matrix.0.1}}** |
| Fisher condition number | {{ident.thermal_lab.fisher_condition_number}} | **{{ident.thermal_surface_only.fisher_condition_number}}** |
| identified R_cs [K/W] | {{ident.thermal_lab.params.r_cs}} | {{ident.thermal_surface_only.params.r_cs}} |
| held-out core RMSE, {{ident.test_cells.1}} [°C] | {{ident.thermal_lab.held_out_open_loop.VP012.rmse_core_c}} | {{ident.thermal_surface_only.held_out_open_loop.VP012.rmse_core_c}} |

Casing-only data cannot separate the core heat capacity from the internal resistance — the
core-side parameters are a ridge, not a point. Two further modelling decisions, both
validated on unseen cells rather than on the training fit:

* the casing heat capacity collapses to 0 when free (−0.98 correlated with C_core): it is
  **pinned to a physical prior** ({{ident.assumptions.c_surf_prior_j_k}} J/K, ≈ 7 g steel can);
* adding the **entropic heat** term lowers the held-out max core error from
  {{ident.thermal_lab_no_entropic.held_out_open_loop.VP012.max_abs_core_c}} °C to {{ident.thermal_lab.held_out_open_loop.VP012.max_abs_core_c}} °C ({{ident.test_cells.1}}).

![thermal](docs/figures/thermal_validation.png)

Cell-to-cell spread of the identified parameters (refit on each cell): C_core ±{{ident.thermal_cross_cell_spread.c_core.rel_spread}},
R_cs ±{{ident.thermal_cross_cell_spread.r_cs.rel_spread}}, R_sa ±{{ident.thermal_cross_cell_spread.r_sa.rel_spread}} (relative std). On
{{ident.test_cells.0}} the open-loop model under-predicts during 1C discharge (weaker convective
cooling than the training cell): the motivation for closing the loop with an estimator.

## 4. Core-temperature estimation (EKF)

Inputs: current, terminal voltage, casing temperature. The core thermocouple is **never fed to
the filter**; it is only used to score it ({{est.hours_evaluated}} h on the two unseen cells).

| estimator | RMSE [°C] | p95 abs [°C] | max abs [°C] |
|---|---|---|---|
| open-loop model, causal SOC (same information as the EKF) | {{est.core_temperature.open_loop.rmse_c}} | {{est.core_temperature.open_loop.p95_abs_c}} | {{est.core_temperature.open_loop.max_abs_c}} |
| open-loop model, *oracle* SOC (re-anchored with future end-of-charge) | {{est.core_temperature.open_loop_oracle_soc.rmse_c}} | {{est.core_temperature.open_loop_oracle_soc.p95_abs_c}} | {{est.core_temperature.open_loop_oracle_soc.max_abs_c}} |
| **EKF** | **{{est.core_temperature.ekf.rmse_c}}** | **{{est.core_temperature.ekf.p95_abs_c}}** | **{{est.core_temperature.ekf.max_abs_c}}** |
| EKF + ambient-bias state | {{est.core_temperature.ekf_ambient_bias.rmse_c}} | {{est.core_temperature.ekf_ambient_bias.p95_abs_c}} | {{est.core_temperature.ekf_ambient_bias.max_abs_c}} |
| EKF, SOC initialised 10 pts wrong | {{est.core_temperature.ekf_soc_init_error.rmse_c}} | {{est.core_temperature.ekf_soc_init_error.p95_abs_c}} | {{est.core_temperature.ekf_soc_init_error.max_abs_c}} |

The two open-loop rows separate the error sources: with an oracle SOC the thermal model alone
is decent; with the information actually available online, SOC errors corrupt the heat
estimate and accumulate. The EKF closes both loops (voltage corrects SOC, casing corrects
the core). The augmented ambient-bias state was tested and **not retained**: it explains the casing error
through the ambient path and pulls the core estimate the wrong way. SOC RMSE:
{{est.soc_rmse_pct}} % ({{est.soc_rmse_pct_with_10pt_init_error_after_1h}} % one hour after a 10-point initialisation error).

*Bug found by this evaluation:* one record starts from an empty cell, and the SOC estimate
stayed stuck near 0 % for hours (SOC RMSE 19 % over the suite). Cause: enforcing a monotone
OCV had left the first table segment flat, where voltage carries no information about SOC.
Non-increasing end segments are now extrapolated from their neighbour
(`tests/test_model.py::test_ocv_end_segments_keep_a_slope`).

![ekf](docs/figures/ekf_core_estimation.png)

## 5. Constrained MPC

* Decision variables: charge current and cooling command over 40 × 60 s.
* **L-BFGS-B**: actuator limits as native box constraints; core-temperature and voltage limits
  as quadratic barriers (weights ≫ economic terms); thermal-ageing band from 40 °C; cooling
  power ∝ u³ (pump affinity law) so moderate continuous cooling beats bang-bang; warm start
  by shifting the previous solution.
* **Model reduction**: the casing time constant (a few seconds) is two orders of magnitude
  below the control period, so the casing is treated as algebraic (singular perturbation) —
  one exact scalar ODE for the core. Its gradient is a **hand-written adjoint** (checked against
  finite differences in `tests/test_control.py`), ~100× cheaper than generic autodiff here.
* **Safety filter**: barriers are soft, so a deterministic one-step look-ahead with a margin
  covering the measured estimation error checks *every* command — of every strategy — and
  bisects the current down if needed. Optimiser for performance, simple rule for safety.

**Closed-loop benchmark** — controller model identified on {{bench.setup.controller_model}}, plant = models
identified on {{bench.setup.plants.0}} / {{bench.setup.plants.1}}, EKF in the loop, sensor noise and quantisation,
cold plate {{bench.setup.hardware_assumption.g_cool}} W/K with coolant at {{bench.setup.hardware_assumption.t_coolant_c}} °C (assumption):

{{bench_table}}

What the numbers say — including where the MPC does *not* win:

* **Charge time is set by the hardware, not by the controller.** With the same 1.5C current
  limit and core limit, the MPC and the rule-based BMS both reach 80 % in ~28 min; both are
  twice as fast as the datasheet 0.7C CC-CV, without exceeding 45 °C.
* **The MPC buys the same charge time with much less cooling energy**
  ({{bench.runs.17.cooling_energy_wh}} vs {{bench.runs.16.cooling_energy_wh}} Wh at 38 °C, {{bench.runs.14.cooling_energy_wh}} vs {{bench.runs.13.cooling_energy_wh}} Wh at 32 °C): it anticipates and
  runs the pump at partial load (P ∝ u³), where the thermostat runs it flat-out.
* **The price is a slightly warmer cell**: ageing proxy {{bench.runs.17.ageing_proxy_h25}} vs {{bench.runs.16.ageing_proxy_h25}} at
  38 °C. That trade-off is a weight, not a fixed property (see the sweep below).
* **Design lesson**: a first version penalised (SOC − target)². That incentive vanishes near
  the target, the thermal terms win, and the MPC charged 6 min *slower* than the BMS — one
  weight setting even stalled. Switching to a (smoothed) linear SOC-shortfall cost fixed it.

![closed loop](docs/figures/closed_loop_38c.png)

Weight sweep of the economic terms (38 °C) — the MPC exposes the time / ageing / energy
trade-off explicitly instead of hard-coding it in thresholds:

![pareto](docs/figures/pareto_38c.png)

## Limits and assumptions (read before quoting numbers)

* **Temperature dependence of R0** is not excited by a 25 °C chamber: Ea/R = {{ident.assumptions.r0_ea_over_r_k}} K is a
  literature-range assumption.
* **Charge-direction resistance** is only measured up to C/3 (discharge pulses go to 2C);
  charging at 1.5C relies on a symmetric R0. 1.5C also exceeds the M50 datasheet charge rate:
  this is a thermal-control study, not a charging recommendation for this cell.
* **Cooling hardware** (cold plate, coolant loop, pump power) is not in the dataset: assumed,
  identical for plant and controller.
* The **ageing proxy** is an Arrhenius-weighted time (Ea/R = 4000 K), useful for ranking
  strategies, not a lifetime prediction. Lithium plating is not modelled.
* **Estimation error in closed loop is larger than on real data**: against the VP012 plant
  model the EKF core error reaches ~{{bench.runs.17.core_estimation_rmse_c}} °C RMS, vs {{est.core_temperature.ekf.rmse_c}} °C on the real VP012
  measurements — per-cell refits move along the C_core/R_cs ridge, which exaggerates the
  mismatch. Either way the safety filter's 0.5 °C margin is a choice, not a guarantee; a
  deployment would size it from the estimator covariance.
* **Solve time** is ~{{bench.runs.17.solve_ms_p50}} ms median when the thermal limit is active, but 100–150 ms
  median when nothing binds (flat cost, more L-BFGS iterations) — fine for a 60 s period, and
  the adjoint is plain loops that would port directly to C for an embedded target.
* Results are simulations on identified models of real cells, not hardware-in-the-loop.

## Reproduce

```bash
uv sync --extra data --group dev
uv run --extra data python scripts/prepare_m50.py   # ~2.3 GB download, 7-Zip required
uv run python scripts/identify.py                    # -> results/identification.json, figures
uv run python scripts/estimate.py                    # -> results/estimation.json
uv run python scripts/benchmark.py                   # -> results/benchmark.json
uv run python scripts/render_readme.py               # -> README.md
uv run pytest                                        # unit tests run without the dataset
```

```
src/battmpc/
  data/m50.py                 loading, segmentation, sensor-fault masking
  model/cell.py, ocv.py       electro-thermal model (torch, exact ZOH)
  identification/             OCV + ECM, thermal multiple shooting + identifiability, heat
  estimation/ekf.py           EKF (Joseph form), optional ambient-bias augmentation
  control/                    reduced model + adjoint, MPC, safety filter, baselines
  sim/closed_loop.py          plant/model mismatch, sensors, metrics
```

Dataset: B. Gulsoy, T. A. Vincent, Q. Ngo, M. Faraji Niri, J. Marco, University of Warwick,
doi:10.17632/bf6fksxpp2.2, licensed CC BY 4.0. Code: MIT.
