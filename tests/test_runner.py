import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))

from tests.test_battery_model import test_ocv_soc_monotonicity, test_rk4_charging_dynamics
from tests.test_mpc_optimizer import test_mpc_rollout_cost, test_mpc_step_optimization
from tests.test_pareto import test_dominance_criteria, test_pareto_front_extraction, test_hypervolume_calculation

def run_all_tests():
    print("Testing Battery Model & OCV Dynamics...")
    test_ocv_soc_monotonicity()
    test_rk4_charging_dynamics()
    print("  -> Battery Model: PASSED ✅")

    print("Testing MPC Optimizer & Constrained Receding Horizon...")
    test_mpc_rollout_cost()
    test_mpc_step_optimization()
    print("  -> MPC Optimizer: PASSED ✅")

    print("Testing Pareto Dominance & Hypervolume Indicator...")
    test_dominance_criteria()
    test_pareto_front_extraction()
    test_hypervolume_calculation()
    print("  -> Pareto Multi-Objective: PASSED ✅")

    print("\n🎉 ALL 7 MPC TESTS PASSED SUCCESSFULLY!")

if __name__ == "__main__":
    run_all_tests()

