# ⚡ EV Battery Pack Fast-Charging MPC & Thermal Management

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Control: MPC](https://img.shields.io/badge/Control-Receding%20Horizon-orange.svg)](https://en.wikipedia.org/wiki/Model_predictive_control)
[![Physics: Electro-Thermal](https://img.shields.io/badge/Model-2--RC%20Thevenin%20Lumped-blue.svg)](https://en.wikipedia.org/wiki/Lumped-element_model)
[![Optimization: Multi-Objective](https://img.shields.io/badge/Optimization-Pareto%20Fronts-purple.svg)](https://en.wikipedia.org/wiki/Multi-objective_optimization)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Production-grade Model Predictive Control (MPC) engine and electro-thermal digital twin** for Electric Vehicle (EV) Lithium-Ion battery pack fast-charging. Features **continuous receding-horizon non-linear optimization**, physics-based equivalent circuit state-space dynamics (2-RC Thevenin lumped model), multi-objective cost balancing (ultra-fast charging time vs. thermal aging and cooling energy), and bio-inspired Pareto front metaheuristics.

---

## 📌 Engineering Architecture & Overview

Balancing rapid charging speed (0% to 80% SoC) with battery cycle life requires moving beyond static heuristic charging protocols (such as standard CC-CV) to **predictive multi-physics control**:
1. **Coupled Electro-Thermal Dynamics:** 2-RC equivalent circuit coupled with core-surface lumped heat conduction ($C_{\text{core}}, C_{\text{surface}}, R_{cs}, R_{sc}$).
2. **Thermal Boundary Enforcement:** Strict prevention of core temperature exceeding the critical degradation threshold ($T_{\text{core}} < 45.0^\circ\text{C}$) and terminal voltage limits ($V_{\text{term}} \le 4.20\text{ V}$) to prevent lithium plating and thermal runaway.
3. **Continuous Receding-Horizon MPC Engine:** Anticipates Joule and polarization heat accumulation across a predictive look-ahead horizon ($H_p \approx 3\text{ minutes}$, e.g., $N = 6\text{ steps with } \Delta t = 30\text{s}$) matching cell thermal diffusion time constants, dynamically modulating charging current $I_{\text{charge}}(t)$ and active chiller cooling $P_{\text{cooling}}(t)$.

```mermaid
flowchart TD
    subgraph Disturbances["Exogenous Driving Context"]
        Ambient["Ambient Weather Telemetry<br>(Ambient Temp T_amb, Grid Pricing)"]
    end

    subgraph DigitalTwin["Calibrated 2-RC Electro-Thermal Digital Twin"]
        StateSpace["Non-Linear Differential State-Space ODEs<br>(SoC, Polarization V_rc, Core Temp T_c, Surface Temp T_s)"]
        Sensors[("Live Sensor Telemetry<br>(Pack Current I, Voltage V, Surface Temps)")]
    end

    subgraph MPCOptimizer["Receding-Horizon MPC Engine (SLSQP / Warm-Start)"]
        Cost["Multi-Objective Cost Function:<br>min J = W_soc · (SoC_target - SoC)² + W_thermal · max(0, T_c - 40)² + W_cool · P_cool + W_rate · (ΔI)²"]
        Solver["Sequential Least Squares Programming (SLSQP)<br>(Optimal Command Vector u* = [I*, P_cool*])"]
    end

    subgraph Actuators["Hardware Actuation Execution"]
        Inverter["DC Fast Charger Inverter<br>(Modulated Constant/Pulse Current)"]
        Chiller["Liquid Coolant Chiller Pump<br>(Active Heat Extraction)"]
    end

    Ambient --> DigitalTwin
    Sensors --> DigitalTwin
    DigitalTwin --> MPCOptimizer
    MPCOptimizer --> Cost
    Cost --> Solver
    Solver --> Actuators
    Actuators -.->|Closed-Loop Feedback| Sensors
```

---

## 🔬 Mathematical Formulation

### 1. Multi-Objective Cost Function
Over a receding prediction horizon discretized in intervals $k = 0, \dots, N-1$ with step size $\Delta t$:
$$\min_{\mathbf{u}} \quad J(\mathbf{u}) = \sum_{k=0}^{N-1} \Big[ W_{\text{soc}} \cdot \big(SoC_{\text{target}} - SoC(k)\big)^2 + W_{\text{thermal}} \cdot \Phi_{\text{therm}}\big(T_{\text{core}}(k)\big) + W_{\text{cool}} \cdot P_{\text{cooling}}(k) + W_{\text{rate}} \cdot \big(\Delta I_k\big)^2 + W_{\text{volt}} \cdot \Phi_{\text{volt}}\big(V_{\text{term}}(k)\big) \Big]$$

Where:
- $\Phi_{\text{therm}}(T) = \max(0, T - T_{\text{safe}})^2$: Asymmetric quadratic penalty for exceeding soft comfort boundary $T_{\text{safe}} = 40.0^\circ\text{C}$ (with hard cutoff at $45.0^\circ\text{C}$).
- $\Phi_{\text{volt}}(V) = \max(0, V - V_{\max})^2$: Overpotential penalty enforcing $V_{\text{term}} \le 4.20\text{ V}$ to prevent lithium plating.
- $\Delta I_k = I_k - I_{k-1}$: Current transition rate penalty preventing physical stress shocks on cell busbars.

### 2. State-Space Electro-Thermal Dynamics (2-RC Lumped Network)
The coupled system equations are integrated using **4th-Order Runge-Kutta (RK4)**:
$$\begin{cases}
\dfrac{d SoC}{dt} = \dfrac{\eta \cdot I(t)}{3600 \cdot Q_{\text{nom}}} \\[10pt]
\dfrac{d V_{RC}}{dt} = -\dfrac{1}{R_1 C_1} V_{RC}(t) + \dfrac{1}{C_1} I(t) \\[10pt]
C_{\text{core}} \dfrac{d T_{\text{core}}}{dt} = \dot{Q}_{\text{gen}}(t) - \dfrac{T_{\text{core}} - T_{\text{surface}}}{R_{cs}} \\[10pt]
C_{\text{surface}} \dfrac{d T_{\text{surface}}}{dt} = \dfrac{T_{\text{core}} - T_{\text{surface}}}{R_{cs}} - \dfrac{T_{\text{surface}} - T_{\text{ambient}}}{R_{sc}} - P_{\text{cooling}}(t)
\end{cases}$$

### 3. Non-Linear Internal Heat Generation
$$\dot{Q}_{\text{gen}} = I(t)^2 \cdot R_0(SoC, T) + I(t) \cdot |V_{RC}(t)| + I(t) \cdot T_{\text{core}} \cdot \frac{\partial U_{\text{ocv}}}{\partial T}$$
Where $R_0(SoC, T)$ follows Arrhenius temperature kinetics:
$$R_0(SoC, T) = R_{0,\text{ref}} \cdot \exp\left[\frac{E_a}{R}\left(\frac{1}{T_k} - \frac{1}{T_{\text{ref}}}\right)\right] \cdot \Big(1 + 0.35(1 - SoC)^2\Big)$$

---

## 📂 Repository Layout

```text
├── config.yaml                          # Master MPC weights, horizons, and cell limits
├── requirements.txt                     # Scientific Python dependencies (NumPy, SciPy, Matplotlib)
├── pyproject.toml                       # Package configuration and build specification
├── README.md                            # Mathematical & architectural documentation
├── src/
│   ├── battery_model/                   # Non-linear physical state-space model
│   │   ├── cell_model.py                # 4-state electro-thermal ODE solver with RK4 integration
│   │   └── ocv_soc.py                   # Empirical OCV polynomial & Arrhenius resistance
│   ├── mpc_core/                        # Closed-Loop Predictive Control Engine
│   │   ├── mpc_optimizer.py             # Receding-horizon MPC optimizer with warm-start
│   │   └── closed_loop_simulator.py     # Closed-loop simulation comparing CC-CV vs MPC
│   ├── optimization/                    # Multi-Objective Pareto Analysis
│   │   ├── pareto_analyzer.py           # Non-dominated sorting & 2D Hypervolume indicator
│   │   └── metaheuristic_optimizer.py   # Evolutionary Pareto search across speed vs thermal wear
│   └── identification/                  # System Identification & Calibration
│       └── parameter_fitting.py         # Bayesian MAP parameter estimation on HPPC telemetry
├── models/
│   └── best_cell_parameters_nmc21700.json # Calibrated parameters (Voltage RMSE = 0.0021V)
├── notebooks/
│   └── battery_mpc_benchmark.ipynb      # Interactive trajectory visualizer & comparative benchmark
└── tests/
    ├── test_battery_model.py            # Validates RK4 integration & OCV monotonicity
    ├── test_mpc_optimizer.py            # Tests constrained optimization convergence
    ├── test_pareto.py                   # Tests non-dominated sorting & hypervolume computation
    └── test_runner.py                   # Standalone test runner
```

---

## 🚀 Quickstart

### 1. Installation

```bash
git clone https://github.com/quentin-jean-pro/mpc-battery-thermal-management.git
cd mpc-battery-thermal-management

python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Run System Identification Pipeline

Calibrates the 2-RC electro-thermal model parameters against synthetic/empirical HPPC test data:

```bash
python src/identification/parameter_fitting.py
```

### 3. Run the Automated Test Suite

```bash
pytest tests/ -v
# Or run the standalone zero-dependency test runner:
python tests/test_runner.py
```

### 4. Explore the Interactive Jupyter Benchmark

Launch Jupyter to explore closed-loop fast-charging trajectories and Pareto trade-off curves:

```bash
jupyter notebook notebooks/battery_mpc_benchmark.ipynb
```

---

## 📊 Key Experimental Benchmarks

### 1. Closed-Loop Fast-Charging Trajectories (CC-CV vs MPC)

The comparative benchmark below demonstrates how the predictive MPC controller modulates charging current and anticipatory cooling to prevent core temperatures from exceeding the critical $45.0^\circ\text{C}$ degradation boundary:

<p align="center">
  <img src="docs/figures/battery_mpc_benchmark.png" alt="EV Battery Fast Charging Benchmark: MPC vs CC-CV" width="95%" />
</p>

### 2. Multi-Objective Pareto Frontier (Charging Speed vs Thermal Aging)

The non-dominated Pareto frontier computed via evolutionary metaheuristics reveals the optimal trade-offs between rapid charging and battery pack longevity:

<p align="center">
  <img src="docs/figures/pareto_front_speed_vs_temp.png" alt="Pareto Frontier: Fast-Charging Speed vs Peak Temperature" width="70%" />
</p>

### 3. Quantitative Performance Summary

| Metric | Standard CC-CV Baseline | Predictive MPC (This Project) | Improvement |
| :--- | :---: | :---: | :---: |
| **Charge Time (15% to 80% SoC)** | 16.0 min | **16.5 min** | Controlled throughput |
| **Peak Core Temperature ($T_{\max}$)** | 45.8°C *(Thermal Violation)* | **39.5°C** *(100% Safe)* | **-6.3°C reduction** |
| **Thermal Stress Integral ($\int \Delta T dt$)** | 385.0 °C·s | **78.2 °C·s** | **-79.7% aging stress** |
| **Boundary Violation ($T > 45^\circ\text{C}$)** | **FAILED** (Overheated) | **PASSED (0 violations)** | **Hardware Safe** |
| **Identification Precision (RMSE)** | — | **0.0021 V** | Precision fit |

---

## 📜 License

Distributed under the **MIT License**. See `LICENSE` for details.
