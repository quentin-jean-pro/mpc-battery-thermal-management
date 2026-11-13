import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from typing import Dict, Any, Tuple, Optional, List
import numpy as np
from scipy.optimize import minimize

try:
    from src.battery_model.cell_model import BatteryState, BatteryParameters, BatteryCellSimulator
except ImportError:
    from ..battery_model.cell_model import BatteryState, BatteryParameters, BatteryCellSimulator

class BatteryMPCOptimizer:
    """
    Receding Horizon Model Predictive Control (MPC) Optimizer for EV Battery Fast-Charging.
    Balances rapid charging speed against cell degradation, overheating (T < 45°C), and cooling energy.
    """
    def __init__(
        self,
        params: BatteryParameters = None,
        horizon_steps: int = 30,
        step_size_dt: float = 20.0,
        target_soc: float = 0.80,
        weights: Optional[Dict[str, float]] = None
    ):
        self.simulator = BatteryCellSimulator(params)
        self.p = self.simulator.p
        self.n_steps = horizon_steps
        self.dt = step_size_dt
        self.target_soc = target_soc
        
        default_weights = {
            "w_soc": 100.0,
            "w_thermal": 15.0,
            "w_cooling": 0.05,
            "w_rate": 0.20,
            "w_voltage": 250.0
        }
        self.w = weights or default_weights
        
        # Operational Limits
        self.i_max = 15.0       # 3C fast charge rate for 5Ah cell
        self.p_cool_max = 100.0 # Watts
        self.t_safe = 40.0      # Soft limit (°C)
        self.t_crit = 45.0      # Hard safety threshold (°C)
        self.v_max = 4.20       # Cutoff voltage (V)

        # Warm start cache
        self.cached_solution: Optional[np.ndarray] = None

    def rollout_trajectory(
        self,
        initial_state: BatteryState,
        u_vector: np.ndarray,
        t_ambient: float = 25.0
    ) -> Tuple[List[BatteryState], List[float], float]:
        """
        Rolls out state-space dynamics across the prediction horizon N given control inputs.
        u_vector is partitioned into [I_0 ... I_N-1, Cool_0 ... Cool_N-1].
        """
        i_cmds = u_vector[:self.n_steps]
        cool_cmds = u_vector[self.n_steps:]

        state_seq = [initial_state]
        v_term_seq = []
        cost = 0.0

        current_s = initial_state
        prev_i = i_cmds[0]

        for k in range(self.n_steps):
            i_k = float(i_cmds[k])
            cool_k = float(cool_cmds[k])

            next_s, diag = self.simulator.step_rk4(
                current_state=current_s,
                i_charge=i_k,
                p_cooling=cool_k,
                t_ambient=t_ambient,
                dt=self.dt
            )
            v_term = diag["v_terminal"]

            # Multi-Objective Cost Terms:
            # 1. State of charge progress towards target
            cost_soc = self.w["w_soc"] * ((self.target_soc - next_s.soc) ** 2)

            # 2. Thermal degradation penalty (overheating above t_safe)
            thermal_violation = max(0.0, next_s.t_core - self.t_safe)
            cost_thermal = self.w["w_thermal"] * (thermal_violation ** 2)

            # 3. Parasitic chiller / coolant pump expenditure
            cost_cooling = self.w["w_cooling"] * cool_k

            # 4. Current rate transition smoothness (prevent dI/dt pack fatigue)
            d_i = i_k - prev_i
            cost_rate = self.w["w_rate"] * (d_i ** 2)

            # 5. Terminal voltage barrier penalty (prevent lithium plating / overvoltage)
            volt_violation = max(0.0, v_term - self.v_max)
            cost_volt = self.w["w_voltage"] * (volt_violation ** 2)

            cost += cost_soc + cost_thermal + cost_cooling + cost_rate + cost_volt

            state_seq.append(next_s)
            v_term_seq.append(v_term)
            current_s = next_s
            prev_i = i_k

        return state_seq, v_term_seq, cost

    def optimize_step(
        self,
        current_state: BatteryState,
        t_ambient: float = 25.0
    ) -> Dict[str, Any]:
        """
        Solves the constrained non-linear MPC optimization problem for the current time step.
        Returns the optimal immediate actuation [I_0*, P_cool_0*] and predicted trajectory.
        """
        # Initial guess with warm-start
        if self.cached_solution is not None:
            # Shift previous solution forward by 1 step
            shifted_i = np.append(self.cached_solution[1:self.n_steps], self.cached_solution[self.n_steps - 1])
            shifted_cool = np.append(self.cached_solution[self.n_steps + 1:], self.cached_solution[-1])
            x0 = np.concatenate([shifted_i, shifted_cool])
        else:
            # Heuristic default: moderate fast charge 8A and 20W cooling
            init_i = np.full(self.n_steps, 8.0)
            init_cool = np.full(self.n_steps, 20.0)
            x0 = np.concatenate([init_i, init_cool])

        # Bounds: I in [0, i_max], P_cool in [0, p_cool_max]
        bounds = []
        for _ in range(self.n_steps):
            bounds.append((0.0, self.i_max))
        for _ in range(self.n_steps):
            bounds.append((0.0, self.p_cool_max))

        def objective(u_vec):
            _, _, cost = self.rollout_trajectory(current_state, u_vec, t_ambient)
            return cost

        res = minimize(
            fun=objective,
            x0=x0,
            method="SLSQP",
            bounds=bounds,
            options={"maxiter": 60, "ftol": 1e-4, "disp": False}
        )

        opt_u = res.x if res.success else x0
        self.cached_solution = opt_u

        states, v_terms, total_cost = self.rollout_trajectory(current_state, opt_u, t_ambient)

        opt_i0 = float(opt_u[0])
        opt_cool0 = float(opt_u[self.n_steps])

        return {
            "success": res.success,
            "cost": float(total_cost),
            "optimal_current_a": opt_i0,
            "optimal_cooling_w": opt_cool0,
            "predicted_soc_end": float(states[-1].soc),
            "predicted_t_max_c": float(max(s.t_core for s in states)),
            "predicted_v_max": float(max(v_terms)),
            "trajectory_states": states,
            "trajectory_voltages": v_terms
        }
