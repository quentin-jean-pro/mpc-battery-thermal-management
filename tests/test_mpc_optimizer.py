import numpy as np
from src.battery_model.cell_model import BatteryState, BatteryParameters
from src.mpc_core.mpc_optimizer import BatteryMPCOptimizer

def test_mpc_rollout_cost():
    """Rollout cost must be finite and positive."""
    optimizer = BatteryMPCOptimizer(horizon_steps=10, step_size_dt=20.0, target_soc=0.80)
    init_state = BatteryState(soc=0.30, v_rc=0.0, t_core=25.0, t_surface=25.0)
    u_vec = np.concatenate([np.full(10, 8.0), np.full(10, 15.0)])
    
    states, v_terms, cost = optimizer.rollout_trajectory(init_state, u_vec, t_ambient=25.0)
    assert len(states) == 11
    assert len(v_terms) == 10
    assert cost > 0.0

def test_mpc_step_optimization():
    """MPC optimizer returns valid actuation within hardware bounds."""
    optimizer = BatteryMPCOptimizer(horizon_steps=10, step_size_dt=20.0, target_soc=0.80)
    init_state = BatteryState(soc=0.50, v_rc=0.0, t_core=30.0, t_surface=28.0)
    
    res = optimizer.optimize_step(init_state, t_ambient=25.0)
    assert 0.0 <= res["optimal_current_a"] <= 15.0
    assert 0.0 <= res["optimal_cooling_w"] <= 100.0
    assert res["predicted_t_max_c"] < 45.0

