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
| Electrical model (1RC, selected on held-out cells) | 4.42 / 3.91 mV RMS on pulse tests of two unseen cells |
| Thermal model, free-run over 260.867 h of an unseen cell | core 0.5 °C RMS |
| Core temperature from casing + V + I only (EKF), 49.2 h on unseen cells | **0.231 °C RMS**, p95 0.575 °C (open-loop model: 0.786 °C) |
| Heatwave charge 10→80 % (38 °C), controller ≠ plant cell | MPC 28.0 min, rule-based BMS 27.7 min, datasheet CC-CV 57.7 min; core max 42.99 °C (limit 45 °C) |
| Cooling energy, MPC vs rule-based BMS, same charge time | **0.705 vs 0.922 Wh** at 38 °C, **0.07 vs 0.828 Wh** at 32 °C |
| MPC solve time (80 decision variables, pure Python, laptop CPU) | p50 / p95 42.0 / 68.6 ms in the hot case |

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

## 3. Identification (train: cell VP010, test: VP011, VP012)

**OCV**: mean of C/3 charge and discharge, affinely recalibrated on relaxed voltages
(8.653 mV RMS after vs 21.683 mV before).

**Equivalent circuit**: fitted on pulse windows with one free voltage offset per window
(absorbs local OCV error/hysteresis, so R and τ only explain the transient shape).
R0 = 32.036 mΩ, R1 = 17.335 mΩ, τ = 58.5 s.
A second RC branch was tested and **rejected**: it gains only 0.15 mV on held-out cells.

![pulse](docs/figures/pulse_fit.png)

**Thermal network, by multiple shooting** (2 h windows, L-BFGS on log-parameters), with and
without the core sensor — the question being *what can a production pack, which only measures
the casing, actually identify?*

| | with core thermocouple | casing only |
|---|---|---|
| correlation C_core ↔ R_cs | -0.21 | **-0.99** |
| Fisher condition number | 15.3 | **807000.0** |
| identified R_cs [K/W] | 1.4 | 0.186 |
| held-out core RMSE, VP012 [°C] | 0.5 | 0.701 |

Casing-only data cannot separate the core heat capacity from the internal resistance — the
core-side parameters are a ridge, not a point. Two further modelling decisions, both
validated on unseen cells rather than on the training fit:

* the casing heat capacity collapses to 0 when free (−0.98 correlated with C_core): it is
  **pinned to a physical prior** (4.0 J/K, ≈ 7 g steel can);
* adding the **entropic heat** term lowers the held-out max core error from
  2.691 °C to 1.433 °C (VP012).

![thermal](docs/figures/thermal_validation.png)

Cell-to-cell spread of the identified parameters (refit on each cell): C_core ±0.092,
R_cs ±0.16, R_sa ±0.079 (relative std). On
VP011 the open-loop model under-predicts during 1C discharge (weaker convective
cooling than the training cell): the motivation for closing the loop with an estimator.

## 4. Core-temperature estimation (EKF)

Inputs: current, terminal voltage, casing temperature. The core thermocouple is **never fed to
the filter**; it is only used to score it (49.2 h on the two unseen cells).

| estimator | RMSE [°C] | p95 abs [°C] | max abs [°C] |
|---|---|---|---|
| open-loop model, causal SOC (same information as the EKF) | 0.786 | 1.712 | 4.034 |
| open-loop model, *oracle* SOC (re-anchored with future end-of-charge) | 0.741 | 1.562 | 3.442 |
| **EKF** | **0.231** | **0.575** | **1.321** |
| EKF + ambient-bias state | 0.342 | 0.671 | 1.54 |
| EKF, SOC initialised 10 pts wrong | 0.231 | 0.575 | 1.321 |

The two open-loop rows separate the error sources: with an oracle SOC the thermal model alone
is decent; with the information actually available online, SOC errors corrupt the heat
estimate and accumulate. The EKF closes both loops (voltage corrects SOC, casing corrects
the core). The augmented ambient-bias state was tested and **not retained**: it explains the casing error
through the ambient path and pulls the core estimate the wrong way. SOC RMSE:
1.87 % (1.64 % one hour after a 10-point initialisation error).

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

**Closed-loop benchmark** — controller model identified on VP010, plant = models
identified on VP011 / VP012, EKF in the loop, sensor noise and quantisation,
cold plate 0.25 W/K with coolant at 30.0 °C (assumption):

| Plant | T amb | Strategy | 10→80 % [min] | max T core [°C] | time > 45 °C [s] | ageing proxy [h@25 °C] | cooling [Wh] | safety interventions | EKF core RMSE [°C] | MPC solve p50 / p95 [ms] |
|---|---|---|---|---|---|---|---|---|---|---|
| VP011 | 25 °C | CC-CV 0.7C (datasheet) | 57.3 | 28.79 | 0 | 1.099 | 0.0 | 0 | 0.103 | - |
| VP011 | 25 °C | Rule-based BMS 1.5C | 27.7 | 38.58 | 0 | 0.722 | 0.1 | 5 | 0.393 | - |
| VP011 | 25 °C | MPC | 27.7 | 38.72 | 0 | 0.728 | 0.0 | 4 | 0.338 | 99.6 / 218.8 |
| VP011 | 32 °C | CC-CV 0.7C (datasheet) | 57.3 | 35.33 | 0 | 1.46 | 0.0 | 0 | 0.094 | - |
| VP011 | 32 °C | Rule-based BMS 1.5C | 27.5 | 39.26 | 0 | 0.804 | 0.817 | 4 | 0.598 | - |
| VP011 | 32 °C | MPC | 27.5 | 40.98 | 0 | 0.854 | 0.067 | 3 | 0.479 | 139.2 / 182.9 |
| VP011 | 38 °C | CC-CV 0.7C (datasheet) | 57.3 | 41.01 | 0 | 1.85 | 0.0 | 0 | 0.084 | - |
| VP011 | 38 °C | Rule-based BMS 1.5C | 27.3 | 41.58 | 0 | 0.893 | 0.911 | 4 | 0.728 | - |
| VP011 | 38 °C | MPC | 27.5 | 41.64 | 0 | 0.913 | 0.658 | 3 | 0.702 | 39.8 / 75.6 |
| VP012 | 25 °C | CC-CV 0.7C (datasheet) | 57.7 | 29.16 | 0 | 1.122 | 0.0 | 0 | 0.414 | - |
| VP012 | 25 °C | Rule-based BMS 1.5C | 28.0 | 39.28 | 0 | 0.761 | 0.0 | 5 | 1.307 | - |
| VP012 | 25 °C | MPC | 28.0 | 39.28 | 0 | 0.761 | 0.0 | 4 | 1.307 | 82.9 / 206.9 |
| VP012 | 32 °C | CC-CV 0.7C (datasheet) | 57.7 | 35.75 | 0 | 1.492 | 0.0 | 0 | 0.374 | - |
| VP012 | 32 °C | Rule-based BMS 1.5C | 27.8 | 40.4 | 0 | 0.846 | 0.828 | 4 | 1.387 | - |
| VP012 | 32 °C | MPC | 28.0 | 41.94 | 0 | 0.903 | 0.07 | 3 | 1.298 | 129.8 / 227.2 |
| VP012 | 38 °C | CC-CV 0.7C (datasheet) | 57.7 | 41.48 | 0 | 1.892 | 0.0 | 0 | 0.349 | - |
| VP012 | 38 °C | Rule-based BMS 1.5C | 27.7 | 42.96 | 0 | 0.945 | 0.922 | 4 | 1.378 | - |
| VP012 | 38 °C | MPC | 28.0 | 42.99 | 0 | 0.967 | 0.705 | 3 | 1.347 | 42.0 / 68.6 |

What the numbers say — including where the MPC does *not* win:

* **Charge time is set by the hardware, not by the controller.** With the same 1.5C current
  limit and core limit, the MPC and the rule-based BMS both reach 80 % in ~28 min; both are
  twice as fast as the datasheet 0.7C CC-CV, without exceeding 45 °C.
* **The MPC buys the same charge time with much less cooling energy**
  (0.705 vs 0.922 Wh at 38 °C, 0.07 vs 0.828 Wh at 32 °C): it anticipates and
  runs the pump at partial load (P ∝ u³), where the thermostat runs it flat-out.
* **The price is a slightly warmer cell**: ageing proxy 0.967 vs 0.945 at
  38 °C. That trade-off is a weight, not a fixed property (see the sweep below).
* **Design lesson**: a first version penalised (SOC − target)². That incentive vanishes near
  the target, the thermal terms win, and the MPC charged 6 min *slower* than the BMS — one
  weight setting even stalled. Switching to a (smoothed) linear SOC-shortfall cost fixed it.

![closed loop](docs/figures/closed_loop_38c.png)

Weight sweep of the economic terms (38 °C) — the MPC exposes the time / ageing / energy
trade-off explicitly instead of hard-coding it in thresholds:

![pareto](docs/figures/pareto_38c.png)

## Limits and assumptions (read before quoting numbers)

* **Temperature dependence of R0** is not excited by a 25 °C chamber: Ea/R = 3000.0 K is a
  literature-range assumption.
* **Charge-direction resistance** is only measured up to C/3 (discharge pulses go to 2C);
  charging at 1.5C relies on a symmetric R0. 1.5C also exceeds the M50 datasheet charge rate:
  this is a thermal-control study, not a charging recommendation for this cell.
* **Cooling hardware** (cold plate, coolant loop, pump power) is not in the dataset: assumed,
  identical for plant and controller.
* The **ageing proxy** is an Arrhenius-weighted time (Ea/R = 4000 K), useful for ranking
  strategies, not a lifetime prediction. Lithium plating is not modelled.
* **Estimation error in closed loop is larger than on real data**: against the VP012 plant
  model the EKF core error reaches ~1.347 °C RMS, vs 0.231 °C on the real VP012
  measurements — per-cell refits move along the C_core/R_cs ridge, which exaggerates the
  mismatch. Either way the safety filter's 0.5 °C margin is a choice, not a guarantee; a
  deployment would size it from the estimator covariance.
* **Solve time** is ~42.0 ms median when the thermal limit is active, but 100–150 ms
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
