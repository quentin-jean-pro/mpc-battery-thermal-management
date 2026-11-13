from src.battery_model.cell_model import BatteryState, BatteryParameters, BatteryCellSimulator
from src.battery_model.ocv_soc import compute_ocv, compute_r0

def test_ocv_soc_monotonicity():
    """OCV curve must increase strictly with State of Charge."""
    soc_levels = [0.1, 0.3, 0.5, 0.7, 0.9]
    ocvs = [compute_ocv(s) for s in soc_levels]
    for i in range(len(ocvs) - 1):
        assert ocvs[i] < ocvs[i+1], f"OCV should be monotonic: {ocvs[i]} < {ocvs[i+1]}"

def test_rk4_charging_dynamics():
    """Battery SoC and core temperature must rise during high-current charging."""
    sim = BatteryCellSimulator(BatteryParameters(nominal_capacity_ah=5.0))
    initial = BatteryState(soc=0.20, v_rc=0.0, t_core=25.0, t_surface=25.0)
    
    next_s, diag = sim.step_rk4(
        current_state=initial,
        i_charge=10.0, # 10A charging
        p_cooling=0.0, # No cooling
        t_ambient=25.0,
        dt=60.0        # 60s
    )
    
    assert next_s.soc > initial.soc, "SoC must increase after charging"
    assert next_s.t_core > initial.t_core, "Core temp must rise due to Joule heating"
    assert diag["v_terminal"] > diag["ocv"], "Terminal voltage exceeds OCV during charging"

