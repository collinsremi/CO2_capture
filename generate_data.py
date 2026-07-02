"""
MEA CO2 CAPTURE — DUMMY DATASET GENERATOR
==========================================
Generates a realistic 300-point dataset based on published MEA system trends.
Replace this CSV with your actual Aspen Plus data when ready — 
the ML and app scripts will work without any other changes.
"""

import numpy as np
import pandas as pd
from scipy.stats.qmc import LatinHypercube

np.random.seed(42)

# ── Latin Hypercube Sampling ──────────────────────────────────────────────────
N = 300
sampler = LatinHypercube(d=5, seed=42)
lhs     = sampler.random(n=N)

# Scale to physical ranges
F_G   = 500  + lhs[:, 0] * 1500   # kmol/hr  [500  – 2000]
y_CO2 = 10   + lhs[:, 1] * 10     # mol%     [10   – 20  ]
T_abs = 30   + lhs[:, 2] * 30     # °C       [30   – 60  ]
C_MEA = 20   + lhs[:, 3] * 20     # wt%      [20   – 40  ]
L_G   = 2    + lhs[:, 4] * 4      # kg/kg    [2    – 6   ]

# ── Normalised variables (centred) ────────────────────────────────────────────
F_n   = (F_G   - 1250) / 750
y_n   = (y_CO2 - 15)   / 5
T_n   = (T_abs - 45)   / 15
C_n   = (C_MEA - 30)   / 10
L_n   = (L_G   - 4)    / 2

# ── Capture Efficiency (%) ────────────────────────────────────────────────────
# Based on sensitivity trends from Arachchige & Melaaen (2012) and
# Lawal et al. (2010): L/G is the dominant driver, followed by MEA conc,
# then temperature (negative), inlet CO2 (negative), flow rate (negative)
eta = (
    75.0
    + 20.0 * L_n
    + 12.0 * C_n
    -  8.0 * T_n
    -  5.0 * y_n
    -  4.0 * F_n
    +  3.0 * L_n * C_n
    -  2.0 * T_n * y_n
    + np.random.normal(0, 1.5, N)
)
eta = np.clip(eta, 30.0, 99.0)

# ── Specific Reboiler Duty (MJ/kg CO2) ───────────────────────────────────────
# Baseline 3.8 MJ/kg from Luis (2016); sensitivities from Li et al. (2016)
Q = (
    3.80
    + 0.35 * L_n
    + 0.18 * C_n
    - 0.12 * T_n
    + 0.15 * y_n
    + 0.10 * (eta - 75) / 25
    + 0.08 * L_n * C_n
    + np.random.normal(0, 0.08, N)
)
Q = np.clip(Q, 2.5, 5.5)

# ── Save ──────────────────────────────────────────────────────────────────────
df = pd.DataFrame({
    "Flue_Gas_Flow_kmolhr":      np.round(F_G,   2),
    "Inlet_CO2_mol%":            np.round(y_CO2, 2),
    "Absorber_Temp_C":           np.round(T_abs, 2),
    "MEA_Concentration_wt%":     np.round(C_MEA, 2),
    "LG_Ratio":                  np.round(L_G,   3),
    "CO2_Capture_Efficiency_%":  np.round(eta,   2),
    "Reboiler_Duty_MJ_kgCO2":   np.round(Q,     4),
})

df.to_csv("/home/claude/CO2_dataset.csv", index=False)
print(f"Dataset generated: {len(df)} rows, {df.shape[1]} columns")
print(df.describe().round(2))
