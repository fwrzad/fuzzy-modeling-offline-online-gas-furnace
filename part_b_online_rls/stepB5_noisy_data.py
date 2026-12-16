"""Step 5: RLS with data corrupted by white noise, compared with the noise-free case."""
import matplotlib.pyplot as plt
import numpy as np
from rls_core import (g, make_data, add_white_noise, rls, batch_ls, fuzzy_output,
                      metrics, X_MIN, X_MAX, M_RULES, rule_colors)

NOISE_STD = 0.3


def run():
    x_tr, y_tr, x_te, y_te = make_data()
    y_noisy = add_white_noise(y_tr, NOISE_STD)
    th_c, P_c, h_c = rls(x_tr, y_tr)
    th_n, P_n, h_n = rls(x_tr, y_noisy)
    xx = np.linspace(X_MIN, X_MAX, 600)
    n = len(x_tr)

    # 1) parameter evolution, clean vs noisy (two stacked panels, same y-axis)
    fig, axes = plt.subplots(2, 1, figsize=(8, 8), sharex=True, sharey=True)
    for ax, h, ttl in ((axes[0], h_c, "(a) Noise-free data"), (axes[1], h_n, "(b) Noisy data")):
        for l in range(M_RULES):
            ax.plot(h["theta"][:, l], lw=1.2, color=rule_colors()[l], label=fr"$\theta_{{{l + 1}}}$")
        ax.set_xscale("symlog", linthresh=10)
        ax.set_title(ttl)
        ax.set_ylabel(r"Estimated consequents  $\theta_l(k)$")
        ax.grid(alpha=0.4, which="both")
    axes[0].legend(ncol=6, fontsize=9, loc="upper left")
    axes[1].set_xlabel("Number of processed samples  k")
    fig.suptitle("Step 5: Parameter convergence of RLS - noise-free vs noisy data")
    fig.tight_layout()
    plt.show()

    # 2) final model output
    plt.figure(figsize=(8, 5))
    plt.plot(xx, g(xx), "k-", lw=3, label="True function g(x)")
    plt.scatter(x_tr, y_noisy, s=10, c="lightgray", label="Noisy training data")
    plt.plot(xx, fuzzy_output(xx, th_c), "b--", lw=2, label="RLS model - noise-free data")
    plt.plot(xx, fuzzy_output(xx, th_n), "r-", lw=1.8, label="RLS model - noisy data")
    plt.xlabel("Input  x")
    plt.ylabel("Output")
    plt.title("Step 5: Final fuzzy model obtained from noise-free and noisy data")
    plt.grid(alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # 3) prediction error
    plt.figure(figsize=(8, 5))
    plt.plot(np.arange(1, n + 1), h_n["err"], lw=0.8, label=f"Noisy data (std = {NOISE_STD})")
    plt.plot(np.arange(1, n + 1), h_c["err"], lw=1.5, label="Noise-free data")
    plt.xlabel("Sample index  k")
    plt.ylabel(r"A-priori prediction error  $y(k)-b^T(k)\theta(k-1)$")
    plt.title("Step 5: Prediction error of RLS")
    plt.grid(alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # 4) parameter error vs noise-free solution
    plt.figure(figsize=(8, 5))
    ref = batch_ls(x_tr, y_tr)
    plt.semilogy(np.linalg.norm(h_c["theta"] - ref, axis=1) + 1e-12, label="Noise-free data")
    plt.semilogy(np.linalg.norm(h_n["theta"] - ref, axis=1), label="Noisy data")
    plt.xlabel("Number of processed samples  k")
    plt.ylabel(r"Parameter error  $\|\theta(k)-\theta_{LS}\|_2$  (log scale)")
    plt.title("Step 5: Distance of the RLS estimate from the noise-free optimum")
    plt.grid(alpha=0.4, which="both")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # 5) trace of P is independent of the output data
    plt.figure(figsize=(8, 5))
    plt.semilogy(h_c["trace"], lw=4, alpha=0.5, label="Noise-free data")
    plt.semilogy(h_n["trace"], "r--", lw=1.5, label="Noisy data")
    plt.xlabel("Number of processed samples  k")
    plt.ylabel(r"trace$(P(k))$  (log scale)")
    plt.title(r"Step 5: trace$(P)$ depends only on the inputs, not on the noise")
    plt.grid(alpha=0.4, which="both")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # 6) effect of the noise level
    levels = [0.0, 0.1, 0.3, 0.6]
    plt.figure(figsize=(8, 5))
    plt.plot(xx, g(xx), "k-", lw=3, label="True function g(x)")
    rows = []
    for s in levels:
        yn = y_tr if s == 0 else add_white_noise(y_tr, s)
        th, _, _ = rls(x_tr, yn)
        m = metrics(x_te, y_te, th)
        rows.append((s, m))
        plt.plot(xx, fuzzy_output(xx, th), "--", label=f"noise std = {s}")
    plt.xlabel("Input  x")
    plt.ylabel("Output")
    plt.title("Step 5: Final RLS model for different noise levels")
    plt.grid(alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Monte-Carlo check: 100 different noise realisations (noise std = NOISE_STD)
    mc = []
    for seed in range(100, 200):
        th, _, _ = rls(x_tr, add_white_noise(y_tr, NOISE_STD, seed=seed))
        mc.append(metrics(x_te, y_te, th)["RMSE"])
    print(f"\nMonte-Carlo (100 noise realisations, std = {NOISE_STD}): "
          f"test RMSE = {np.mean(mc):.4f} +/- {np.std(mc):.4f}  "
          f"(theory  sigma*sqrt(M/N) = {NOISE_STD * np.sqrt(M_RULES / len(x_tr)):.4f})")

    print("\nStep 5 - accuracy on the test data for different noise levels:")
    print(f"{'noise std':>10} {'MSE':>12} {'RMSE':>10} {'MaxAbsErr':>10}")
    for s, m in rows:
        print(f"{s:>10} {m['MSE']:>12.3e} {m['RMSE']:>10.4f} {m['MaxAbsErr']:>10.4f}")


if __name__ == "__main__":
    run()
