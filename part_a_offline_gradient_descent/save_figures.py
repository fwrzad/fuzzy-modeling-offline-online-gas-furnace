"""
save_figures.py
Runs all steps WITHOUT opening windows and saves every figure as a
high-resolution (300 dpi) PNG file into the folder  ./figures
(used for the Word report - no screenshots needed).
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

import step1_function_and_data as s1
import step2_fuzzy_system as s2
import step3_gradient_descent as s3
import step4_learning_rates as s4
import step5_initial_conditions as s5
import step6_validation as s6

NAMES = [
    "fig01_function_and_data",
    "fig02_initial_membership_functions",
    "fig03_initial_output",
    "fig04_learning_curve",
    "fig05_output_during_training",
    "fig06_trained_membership_functions",
    "fig07_lr_learning_curves",
    "fig08_lr_final_outputs",
    "fig09_ic_initial_outputs",
    "fig10_ic_learning_curves",
    "fig11_ic_final_outputs",
    "fig12_ic1_trained_mfs",
    "fig13_ic2_trained_mfs",
    "fig14_ic3_trained_mfs",
    "fig15_validation_output",
    "fig16_validation_error",
    "fig17_validation_scatter",
    "fig18_train_vs_test_cost",
]
os.makedirs("figures", exist_ok=True)
counter = {"i": 0}


def _save():
    name = NAMES[counter["i"]]
    plt.savefig(f"figures/{name}.png", dpi=300, bbox_inches="tight")
    plt.close("all")
    counter["i"] += 1


plt.show = _save
for s in (s1, s2, s3, s4, s5, s6):
    s.run()
print(f"\n{counter['i']} figures saved in ./figures")
