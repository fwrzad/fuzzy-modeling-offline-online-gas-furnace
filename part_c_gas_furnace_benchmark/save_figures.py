"""
save_figures.py
Runs all steps of Part C without opening windows and saves every figure as a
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

import stepC1_data_analysis as s1
import stepC2_fuzzy_structure as s2
import stepC3_offline_gd as s3
import stepC4_online_rls as s4
import stepC5_comparison as s5

NAMES = [
    "figC01_raw_data", "figC02_cross_correlation", "figC03_lag_selection", "figC04_regressor_space",
    "figC05_rule_centres", "figC06_initial_membership_functions", "figC07_basis_functions",
    "figC08_gd_learning_rates", "figC09_membership_before_after", "figC10_offline_prediction",
    "figC11_rls_theta_convergence", "figC12_rls_trace_P", "figC13_online_prediction",
    "figC14_test_comparison", "figC15_error_histograms", "figC16_scatter_pred_vs_meas", "figC17_rmse_summary",
]
os.makedirs("figures", exist_ok=True)
counter = {"i": 0}


def _save():
    plt.savefig(f"figures/{NAMES[counter['i']]}.png", dpi=300, bbox_inches="tight")
    plt.close("all")
    counter["i"] += 1


plt.show = _save
for s in (s1, s2, s3, s4, s5):
    s.run()
print(f"\n{counter['i']} figures saved in ./figures")
