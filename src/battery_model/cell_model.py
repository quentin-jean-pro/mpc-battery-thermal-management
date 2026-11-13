from dataclasses import dataclass
from typing import Tuple, Dict, Any
import numpy as np

from .ocv_soc import compute_ocv, compute_r0, entropic_heat_coefficient

@dataclass
class BatteryState:
    soc: float           # State of Charge [0, 1]
    v_rc: float          # Diffusion RC polarization voltage (V)
    t_core: float        # Battery core temperature (°C)
    t_surface: float     # Battery casing surface temperature (°C)

@dataclass
class BatteryParameters:
    nominal_capacity_ah: float = 5.0
    coulombic_efficiency: float = 0.995
    c_core: float = 62.5          # Heat capacity core (J/K)
    c_surface: float = 18.2       # Heat capacity surface (J/K)
    r_core_surface: float = 1.85  # Thermal resistance core to surface (K/W)
    r_surface_coolant: float = 2.40  # Convective resistance surface to coolant (K/W)
    r0_ref: float = 0.022         # Ohmic resistance (Ohms) at 25°C
    r1: float = 0.015             # Polarization resistance (Ohms)
    c1: float = 1800.0            # Polarization capacitance (Farads)

class BatteryCellSimulator:
    """
    Coupled Electro-Thermal 2-RC Equivalent Circuit State-Space Model for Lithium-Ion Cells.
    Integrates system dynamics using 4th-Order Runge-Kutta (RK4).
    """
    def __init__(self, params: BatteryParameters = None):
        self.p = params or BatteryParameters()

    def state_derivatives(
        self,
        state: BatteryState,
        i_charge: float,
        p_cooling: float,
        t_ambient: float
    ) -> Tuple[float, float, float, float]:
        """
        Computes continuous state derivatives:
        [dSoC/dt, dV_rc/dt, dT_core/dt, dT_surface/dt]
        """
        # 1. State of Charge derivative
        # dSoC/dt = (eta * I) / (3600 * Q_nom)
        d_soc = (self.p.coulombic_efficiency * i_charge) / (3600.0 * self.p.nominal_capacity_ah)

        # 2. Diffusion polarization RC voltage derivative
        # dV_rc/dt = -V_rc / (R1 * C1) + I / C1
        tau = self.p.r1 * self.p.c1
        d_v_rc = -state.v_rc / tau + (i_charge / self.p.c1)

        # 3. Heat generation terms (Joule + Overpotential + Entropic)
        r0 = compute_r0(state.soc, state.t_core, self.p.r0_ref)
        d_ocv_dt = entropic_heat_coefficient(state.soc)
        
        q_joule = (i_charge ** 2) * r0
        q_polarization = i_charge * abs(state.v_rc)
        t_core_kelvin = state.t_core + 273.15
        q_entropic = i_charge * t_core_kelvin * d_ocv_dt
        q_gen_total = max(0.0, q_joule + q_polarization + q_entropic)

        # 4. Thermal conduction and physical dissipation (Conforming to 2nd Law of Thermodynamics)
        # Heat conduction from internal core to cell casing
        q_cond_core_to_surf = (state.t_core - state.t_surface) / self.p.r_core_surface
        
        # Convective dissipation from surface to ambient air/coolant
        q_diss_surf_to_amb = (state.t_surface - t_ambient) / self.p.r_surface_coolant

        # Active cooling (liquid cold plate): effective only when surface is warmer than coolant (t_ambient)
        effective_cooling = min(p_cooling, max(0.0, (state.t_surface - t_ambient) * 2.5))

        # dT_core/dt = (Q_gen - Q_cond) / C_core
        d_t_core = (q_gen_total - q_cond_core_to_surf) / self.p.c_core

        # dT_surface/dt = (Q_cond - Q_diss - P_cooling_effective) / C_surface
        d_t_surface = (q_cond_core_to_surf - q_diss_surf_to_amb - effective_cooling) / self.p.c_surface

        return d_soc, d_v_rc, d_t_core, d_t_surface

    def step_rk4(
        self,
        current_state: BatteryState,
        i_charge: float,
        p_cooling: float,
        t_ambient: float,
        dt: float
    ) -> Tuple[BatteryState, Dict[str, float]]:
        """
        Executes a discrete time-step transition using 4th-Order Runge-Kutta numerical integration.
        """
        # Clamp inputs
        i_charge = max(0.0, float(i_charge))
        p_cooling = max(0.0, float(p_cooling))

        # k1
        k1_soc, k1_v, k1_tc, k1_ts = self.state_derivatives(current_state, i_charge, p_cooling, t_ambient)

        # k2
        s2 = BatteryState(
            soc=current_state.soc + 0.5 * dt * k1_soc,
            v_rc=current_state.v_rc + 0.5 * dt * k1_v,
            t_core=current_state.t_core + 0.5 * dt * k1_tc,
            t_surface=current_state.t_surface + 0.5 * dt * k1_ts
        )
        k2_soc, k2_v, k2_tc, k2_ts = self.state_derivatives(s2, i_charge, p_cooling, t_ambient)

        # k3
        s3 = BatteryState(
            soc=current_state.soc + 0.5 * dt * k2_soc,
            v_rc=current_state.v_rc + 0.5 * dt * k2_v,
            t_core=current_state.t_core + 0.5 * dt * k2_tc,
            t_surface=current_state.t_surface + 0.5 * dt * k2_ts
        )
        k3_soc, k3_v, k3_tc, k3_ts = self.state_derivatives(s3, i_charge, p_cooling, t_ambient)

        # k4
        s4 = BatteryState(
            soc=current_state.soc + dt * k3_soc,
            v_rc=current_state.v_rc + dt * k3_v,
            t_core=current_state.t_core + dt * k3_tc,
            t_surface=current_state.t_surface + dt * k3_ts
        )
        k4_soc, k4_v, k4_tc, k4_ts = self.state_derivatives(s4, i_charge, p_cooling, t_ambient)

        # Final state integration
        next_soc = current_state.soc + (dt / 6.0) * (k1_soc + 2.0*k2_soc + 2.0*k3_soc + k4_soc)
        next_v_rc = current_state.v_rc + (dt / 6.0) * (k1_v + 2.0*k2_v + 2.0*k3_v + k4_v)
        next_t_core = current_state.t_core + (dt / 6.0) * (k1_tc + 2.0*k2_tc + 2.0*k3_tc + k4_tc)
        next_t_surf = current_state.t_surface + (dt / 6.0) * (k1_ts + 2.0*k2_ts + 2.0*k3_ts + k4_ts)

        # Physical clamping
        next_soc = float(np.clip(next_soc, 0.0, 1.0))
        next_state = BatteryState(soc=next_soc, v_rc=next_v_rc, t_core=next_t_core, t_surface=next_t_surf)

        # Compute output diagnostics
        ocv = compute_ocv(next_state.soc)
        r0 = compute_r0(next_state.soc, next_state.t_core, self.p.r0_ref)
        v_terminal = ocv + i_charge * r0 + next_state.v_rc

        diagnostics = {
            "v_terminal": float(v_terminal),
            "ocv": float(ocv),
            "r0": float(r0),
            "q_joule": float((i_charge**2) * r0),
            "p_cooling": float(p_cooling)
        }

        return next_state, diagnostics

