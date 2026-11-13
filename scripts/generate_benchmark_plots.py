import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Headless backend
import matplotlib.pyplot as plt

from src.battery_model.cell_model import BatteryState, BatteryParameters
from src.mpc_core.closed_loop_simulator import ClosedLoopBenchmark
from src.optimization.pareto_analyzer import compute_pareto_front, compute_hypervolume_2d

def generate_plots():
    out_dir = root_dir / "docs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("⚡ Generating Closed-Loop Benchmark Comparison Plot (Fast & Physical)...")
    benchmark = ClosedLoopBenchmark()
    init_state = BatteryState(soc=0.15, v_rc=0.0, t_core=25.0, t_surface=25.0)

    # 1. Run Benchmark Simulations
    res_cccv = benchmark.run_cc_cv_baseline(init_state, target_soc=0.80, i_cc=12.0, dt=30.0)
    res_mpc = benchmark.run_mpc_strategy(init_state, target_soc=0.80, dt=30.0, w_thermal=30.0, t_soft_limit=39.5)

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axs = plt.subplots(2, 2, figsize=(14, 9), dpi=150)

    t_cc = np.array(res_cccv['history']['time']) / 60.0
    t_mpc = np.array(res_mpc['history']['time']) / 60.0

    # 1. State of Charge (SoC)
    axs[0, 0].plot(t_cc, res_cccv['history']['soc'], color="#e11d48", linestyle="--", linewidth=2.2, label="CC-CV Baseline")
    axs[0, 0].plot(t_mpc, res_mpc['history']['soc'], color="#2563eb", linestyle="-", linewidth=2.4, label="Predictive MPC (Ours)")
    axs[0, 0].axhline(0.80, color="#10b981", linestyle=":", linewidth=1.8, label="Target 80% SoC")
    axs[0, 0].set_title("State of Charge (SoC) Trajectory", fontsize=12, fontweight="bold")
    axs[0, 0].set_xlabel("Charging Time (minutes)")
    axs[0, 0].set_ylabel("SoC [0-1]")
    axs[0, 0].legend(loc="lower right")
    axs[0, 0].grid(True, linestyle="--", alpha=0.5)

    # 2. Core Temperature
    axs[0, 1].plot(t_cc, res_cccv['history']['t_core'], color="#e11d48", linestyle="--", linewidth=2.2, label="CC-CV Baseline")
    axs[0, 1].plot(t_mpc, res_mpc['history']['t_core'], color="#2563eb", linestyle="-", linewidth=2.4, label="Predictive MPC (Ours)")
    axs[0, 1].axhline(40.0, color="#f59e0b", linestyle=":", linewidth=1.5, label="Soft Penalty Threshold (40°C)")
    axs[0, 1].axhline(45.0, color="#dc2626", linestyle="-", linewidth=2.0, label="Hard Critical Cutoff (45°C)")
    axs[0, 1].set_title("Internal Battery Core Temperature (°C)", fontsize=12, fontweight="bold")
    axs[0, 1].set_xlabel("Charging Time (minutes)")
    axs[0, 1].set_ylabel("Core Temperature (°C)")
    axs[0, 1].legend(loc="upper right")
    axs[0, 1].grid(True, linestyle="--", alpha=0.5)

    # 3. Charging Current Profile
    axs[1, 0].plot(t_cc, res_cccv['history']['current'], color="#e11d48", linestyle="--", linewidth=2.2, label="CC-CV Current (A)")
    axs[1, 0].plot(t_mpc, res_mpc['history']['current'], color="#2563eb", linestyle="-", linewidth=2.4, label="MPC Modulated Current (A)")
    axs[1, 0].set_title("Fast-Charging Current Rate (Amperes)", fontsize=12, fontweight="bold")
    axs[1, 0].set_xlabel("Charging Time (minutes)")
    axs[1, 0].set_ylabel("Current (A)")
    axs[1, 0].legend(loc="upper right")
    axs[1, 0].grid(True, linestyle="--", alpha=0.5)

    # 4. Terminal Voltage
    axs[1, 1].plot(t_cc, res_cccv['history']['v_terminal'], color="#e11d48", linestyle="--", linewidth=2.2, label="CC-CV Terminal Voltage")
    axs[1, 1].plot(t_mpc, res_mpc['history']['v_terminal'], color="#2563eb", linestyle="-", linewidth=2.4, label="MPC Terminal Voltage")
    axs[1, 1].axhline(4.20, color="#dc2626", linestyle=":", linewidth=2.0, label="Max Safe Voltage Limit (4.20V)")
    axs[1, 1].set_title("Terminal Cell Voltage (Volts)", fontsize=12, fontweight="bold")
    axs[1, 1].set_xlabel("Charging Time (minutes)")
    axs[1, 1].set_ylabel("Voltage (V)")
    axs[1, 1].legend(loc="lower right")
    axs[1, 1].grid(True, linestyle="--", alpha=0.5)

    plt.suptitle("EV Battery Pack Fast-Charging: Receding-Horizon MPC vs CC-CV Baseline", fontsize=15, fontweight="bold", y=0.98)
    plt.tight_layout()
    comp_path = out_dir / "battery_mpc_benchmark.png"
    plt.savefig(comp_path, bbox_inches="tight")
    plt.close()
    print(f"✅ Benchmark plot saved to '{comp_path}'")

    # 2. Generate Real Pareto Front Plot
    print("🧬 Generating Multi-Objective Pareto Frontier Plot (Speed vs Peak Temperature)...")
    # Sweep configurations: trade-off between charging speed (current limit & thermal weight) and peak thermal wear
    configurations = [
        {"name": "Ultra Fast (Unconstrained)", "t_soft": 46.0, "w_th": 1.0},
        {"name": "Fast 3C", "t_soft": 43.5, "w_th": 5.0},
        {"name": "Fast 2.8C", "t_soft": 42.0, "w_th": 10.0},
        {"name": "Balanced MPC (Nominal)", "t_soft": 39.5, "w_th": 30.0},
        {"name": "Conservative 2C", "t_soft": 37.0, "w_th": 60.0},
        {"name": "Eco Long-Life 1.5C", "t_soft": 34.0, "w_th": 120.0},
        {"name": "Gentle 1.2C", "t_soft": 31.0, "w_th": 250.0},
        {"name": "Slow Cool 1C", "t_soft": 28.5, "w_th": 500.0},
    ]

    pareto_times = []
    pareto_temps = []

    for cfg in configurations:
        res = benchmark.run_mpc_strategy(
            init_state,
            target_soc=0.80,
            dt=30.0,
            w_thermal=cfg["w_th"],
            t_soft_limit=cfg["t_soft"]
        )
        time_min = res["time_to_target_seconds"] / 60.0
        peak_t = res["max_t_core_celsius"]
        pareto_times.append(time_min)
        pareto_temps.append(peak_t)
        print(f"  • {cfg['name']:28s} -> Time: {time_min:4.1f} min | Peak Core T: {peak_t:5.2f}°C")

    # Sort points for plotting
    sorted_idx = np.argsort(pareto_times)
    p_times = np.array(pareto_times)[sorted_idx]
    p_temps = np.array(pareto_temps)[sorted_idx]

    # Compute 2D Hypervolume
    hv_pts = np.column_stack([p_times, p_temps])
    mask = compute_pareto_front(hv_pts)
    pareto_front_pts = hv_pts[mask]
    ref_point = np.array([60.0, 50.0])
    hv = compute_hypervolume_2d(pareto_front_pts, ref_point)
    print(f"  -> Pareto Hypervolume: {hv:.2f}")

    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    ax.plot(p_times, p_temps, color="#6366f1", linestyle="-", linewidth=2.2, alpha=0.8, label="Pareto Optimal Frontier (Non-Dominated)")
    ax.scatter(p_times, p_temps, color="#4338ca", s=90, zorder=5, edgecolors="#ffffff", linewidth=1.5)

    for i, cfg in enumerate(configurations):
        t_m = pareto_times[i]
        t_p = pareto_temps[i]
        label = cfg["name"].split()[0]
        ax.annotate(label, (t_m, t_p), textcoords="offset points", xytext=(8, -4), fontsize=8.5, color="#1e293b", fontweight="semibold")

    ax.axhline(45.0, color="#dc2626", linestyle="--", linewidth=1.8, label="Critical 45°C Thermal Cutoff")
    ax.axhline(40.0, color="#f59e0b", linestyle=":", linewidth=1.5, label="Soft Degradation Boundary (40°C)")

    ax.set_title("Multi-Objective Pareto Front: Fast-Charging Speed vs Peak Core Temperature", fontsize=12, fontweight="bold")
    ax.set_xlabel("Charging Time to 80% SoC [minutes] (Lower is Faster)", fontsize=10)
    ax.set_ylabel("Peak Core Temperature [°C] (Lower is Safer)", fontsize=10)
    ax.set_ylim(24.0, 48.0)
    ax.set_xlim(min(p_times) - 2.0, max(p_times) + 5.0)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", frameon=True)

    pareto_path = out_dir / "pareto_front_speed_vs_temp.png"
    plt.savefig(pareto_path, bbox_inches="tight")
    plt.close()
    print(f"✅ Pareto front plot saved to '{pareto_path}'")

if __name__ == "__main__":
    generate_plots()
