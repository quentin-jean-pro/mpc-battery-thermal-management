import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from typing import Tuple, List, Dict, Any
import numpy as np

try:
    from src.battery_model.cell_model import BatteryState, BatteryParameters, BatteryCellSimulator
    from src.optimization.pareto_analyzer import compute_pareto_front, compute_hypervolume_2d
except ImportError:
    from ..battery_model.cell_model import BatteryState, BatteryParameters, BatteryCellSimulator
    from .pareto_analyzer import compute_pareto_front, compute_hypervolume_2d

class MultiObjectiveBatteryOptimizer:
    """
    Bio-inspired Pareto front metaheuristic for battery fast-charging trajectory optimization.
    Finds non-dominated trade-offs between charging speed and thermal stress without gradient requirements.
    """
    def __init__(
        self,
        params: BatteryParameters = None,
        population_size: int = 30,
        num_generations: int = 40,
        n_steps: int = 20,
        dt: float = 20.0
    ):
        self.simulator = BatteryCellSimulator(params)
        self.pop_size = population_size
        self.generations = num_generations
        self.n_steps = n_steps
        self.dt = dt

    def evaluate_individual(
        self,
        chromosome: np.ndarray,
        initial_state: BatteryState,
        target_soc: float = 0.80,
        t_ambient: float = 25.0
    ) -> Tuple[float, float, float]:
        """
        Simulates individual profile and returns 3 objectives to minimize:
        f1: Remaining distance to target SoC (1 - SoC_end)
        f2: Peak core temperature (°C)
        f3: Cooling energy consumption (Joules)
        """
        i_cmds = chromosome[:self.n_steps]
        cool_cmds = chromosome[self.n_steps:]

        curr_state = initial_state
        max_temp = curr_state.t_core
        total_cooling_energy = 0.0

        for k in range(self.n_steps):
            next_s, diag = self.simulator.step_rk4(
                current_state=curr_state,
                i_charge=float(i_cmds[k]),
                p_cooling=float(cool_cmds[k]),
                t_ambient=t_ambient,
                dt=self.dt
            )
            curr_state = next_s
            max_temp = max(max_temp, curr_state.t_core)
            total_cooling_energy += float(cool_cmds[k]) * self.dt

        f1 = float(max(0.0, target_soc - curr_state.soc))
        f2 = float(max_temp)
        f3 = float(total_cooling_energy)

        return f1, f2, f3

    def optimize_pareto(
        self,
        initial_state: BatteryState,
        target_soc: float = 0.80,
        t_ambient: float = 25.0
    ) -> Dict[str, Any]:
        """
        Runs evolutionary Pareto front exploration.
        """
        # Chromosome format: [I_0...I_N-1 (0 to 15A), Cool_0...Cool_N-1 (0 to 100W)]
        dim = 2 * self.n_steps
        pop = np.random.uniform(low=2.0, high=14.0, size=(self.pop_size, dim))
        pop[:, self.n_steps:] = np.random.uniform(low=5.0, high=50.0, size=(self.pop_size, self.n_steps))

        all_candidates = []
        all_objectives = []

        for gen in range(self.generations):
            obj_list = []
            for ind in pop:
                obj = self.evaluate_individual(ind, initial_state, target_soc, t_ambient)
                obj_list.append(obj)
                all_candidates.append(ind)
                all_objectives.append(obj)

            objs = np.array(obj_list)
            # Pareto non-dominated selection
            pareto_mask = compute_pareto_front(objs)
            elite_indices = np.where(pareto_mask)[0]

            if len(elite_indices) < 2:
                elite_indices = np.argsort(objs[:, 0])[:5]

            # Reproduction & Mutation
            new_pop = []
            for _ in range(self.pop_size):
                parent_idx = np.random.choice(elite_indices)
                mutant = pop[parent_idx] + np.random.normal(0, 0.8, size=dim)
                # Clamp bounds
                mutant[:self.n_steps] = np.clip(mutant[:self.n_steps], 0.0, 15.0)
                mutant[self.n_steps:] = np.clip(mutant[self.n_steps:], 0.0, 100.0)
                new_pop.append(mutant)

            pop = np.array(new_pop)

        all_objs = np.array(all_objectives)
        final_pareto_mask = compute_pareto_front(all_objs)
        pareto_solutions = np.array(all_candidates)[final_pareto_mask]
        pareto_objectives = all_objs[final_pareto_mask]

        # Calculate 2D Hypervolume (f1: distance to SoC, f2: peak temperature)
        ref_pt = np.array([0.80, 50.0])
        hv = compute_hypervolume_2d(pareto_objectives[:, :2], ref_pt)

        return {
            "num_pareto_points": len(pareto_solutions),
            "pareto_objectives": pareto_objectives.tolist(),
            "hypervolume_indicator": float(hv),
            "best_speed_point": pareto_objectives[np.argmin(pareto_objectives[:, 0])].tolist(),
            "best_thermal_point": pareto_objectives[np.argmin(pareto_objectives[:, 1])].tolist()
        }
