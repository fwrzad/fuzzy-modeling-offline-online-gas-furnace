"""
save_figures.py
Runs all steps of Part B without opening windows and saves every figure as a
300 dpi PNG file into ./figures (used for the Word report - no screenshots).
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 12, "axes.labelsize": 13, "axes.titlesize": 13,
    "legend.fontsize": 11, "savefig.dpi": 300,
})

import stepB1_function_and_data as s1
import stepB2_fuzzy_system as s2
import stepB3_rls_clean as s3
import stepB4_covariance_P as s4
import stepB5_noisy_data as s5
import stepB6_validation as s6

NAMES = [
    "figB01_function_and_clean_data", "figB02_noisy_data", "figB03_data_stream",
    "figB04_membership_functions", "figB05_fuzzy_basis_functions", "figB06_best_fit_structure",
    "figB07_theta_convergence", "figB08_prediction_error", "figB09_output_during_rls", "figB10_theta_vs_batch_ls",
    "figB11_trace_P", "figB12_P_heatmaps", "figB13_P_diagonal", "figB14_P0_effect",
    "figB15_theta_clean_vs_noisy", "figB16_output_clean_vs_noisy", "figB17_error_clean_vs_noisy",
    "figB18_param_error_clean_vs_noisy", "figB19_trace_P_noise_independent", "figB20_noise_levels",
    "figB21_validation_output", "figB22_validation_error", "figB23_validation_scatter", "figB24_test_rmse_vs_k",
]
os.makedirs("figures", exist_ok=True)
counter = {"i": 0}


def _save():
    plt.savefig(f"figures/{NAMES[counter['i']]}.png", dpi=300, bbox_inches="tight")
    plt.close("all")
    counter["i"] += 1


plt.show = _save
for s in (s1, s2, s3, s4, s5, s6):
    s.run()
print(f"\n{counter['i']} figures saved in ./figures")
