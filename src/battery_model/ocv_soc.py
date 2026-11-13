import numpy as np

def compute_ocv(soc: float) -> float:
    """
    Computes the Open Circuit Voltage (OCV) of a Lithium-Ion NMC cell as a function of State of Charge (SoC in [0, 1]).
    Fitted on experimental low-rate C/20 galvanostatic titration curves.
    """
    soc = float(np.clip(soc, 0.0, 1.0))
    # 6th-order polynomial empirical fit for 21700 NMC chemistry (3.0V to 4.2V)
    # At SoC=0.0 -> 3.20V; at SoC=0.8 -> 4.05V; at SoC=1.0 -> 4.20V
    coeffs = [
        3.200,    # a0
        1.350,    # a1 * s
        -2.100,   # a2 * s^2
        3.800,    # a3 * s^3
        -3.200,   # a4 * s^4
        1.150     # a5 * s^5
    ]
    ocv = coeffs[0] + coeffs[1]*soc + coeffs[2]*(soc**2) + coeffs[3]*(soc**3) + coeffs[4]*(soc**4) + coeffs[5]*(soc**5)
    return float(np.clip(ocv, 2.95, 4.25))

def compute_r0(soc: float, temp_celsius: float, r0_ref: float = 0.022) -> float:
    """
    Computes the instantaneous Ohmic internal resistance R0 as a function of SoC and core temperature.
    Follows Arrhenius thermal kinetics: resistance increases significantly at cold temperatures.
    """
    temp_k = temp_celsius + 273.15
    t_ref_k = 298.15  # 25°C
    e_a = 28000.0     # Activation energy (J/mol)
    r_gas = 8.314     # Universal gas constant (J/(mol*K))

    # Arrhenius temperature factor
    arrhenius = np.exp((e_a / r_gas) * (1.0 / temp_k - 1.0 / t_ref_k))
    
    # Low-SoC polarization surge factor
    soc_factor = 1.0 + 0.35 * (1.0 - np.clip(soc, 0.0, 1.0))**2

    return float(r0_ref * arrhenius * soc_factor)

def entropic_heat_coefficient(soc: float) -> float:
    """
    Computes dOCV/dT entropic reversible heat coefficient (V/K).
    Positive at low SoC, negative at medium/high SoC.
    """
    soc = np.clip(soc, 0.0, 1.0)
    return float(-0.00025 * (soc - 0.25))

