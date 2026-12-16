"""Step 3: recursive least squares on noise-free data."""
import matplotlib.pyplot as plt
import numpy as np
from rls_core import (g, make_data, rls, batch_ls, fuzzy_output, centers,
                      X_MIN, X_MAX, M_RULES, rule_colors)

SNAPS = (10, 50, 100, 200)


def run():
    x_tr, y_tr, x_te, y_te = make_data()
    theta, P, hist = rls(x_tr, y_tr)
    th_ls = batch_ls(x_tr, y_tr)
    xx = np.linspace(X_MIN, X_MAX, 600)
    n = len(x_tr)

    # 1) evolution of all parameters
    plt.figure(figsize=(8, 5))
    for l in range(M_RULES):
        plt.plot(np.arange(n + 1), hist["theta"][:, l], color=rule_colors()[l],
                 label=fr"$\theta_{{{l + 1}}}$")
    plt.xlabel("Number of processed samples  k")
    plt.ylabel(r"Estimated consequent  $\theta_l(k)$")
    plt.title("Step 3: Convergence of the RLS parameter estimates (noise-free data)")
    plt.xscale("symlog", linthresh=10)
    plt.grid(alpha=0.4, which="both")
    plt.legend(ncol=4, fontsize=8)
    plt.tight_layout()
    plt.show()

    # 2) prediction error
    plt.figure(figsize=(8, 5))
    plt.semilogy(np.arange(1, n + 1), np.abs(hist["err"]) + 1e-12, lw=1)
    plt.xlabel("Sample index  k")
    plt.ylabel(r"A-priori prediction error  $|y(k)-b^T(k)\theta(k-1)|$  (log scale)")
    plt.title("Step 3: Prediction error of RLS during learning (noise-free data)")
    plt.grid(alpha=0.4, which="both")
    plt.tight_layout()
    plt.show()

    # 3) model output after different numbers of samples
    plt.figure(figsize=(8, 5))
    plt.plot(xx, g(xx), "k-", lw=3, label="True function g(x)")
    for k in SNAPS:
        plt.plot(xx, fuzzy_output(xx, hist["theta"][k]), "--", label=f"After k = {k} samples")
    plt.xlabel("Input  x")
    plt.ylabel("Output")
    plt.title("Step 3: Fuzzy model output as the data arrive (RLS, noise-free)")
    plt.grid(alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # 4) final parameters vs batch LS
    idx = np.arange(1, M_RULES + 1)
    plt.figure(figsize=(8, 5))
    w = 0.38
    plt.bar(idx - w / 2, theta, w, label="RLS (k = 200)")
    plt.bar(idx + w / 2, th_ls, w, label="Batch least squares")
    plt.xlabel("Rule number  l")
    plt.ylabel(r"Consequent parameter  $\theta_l$")
    plt.title("Step 3: Final RLS parameters compared with batch least squares")
    plt.xticks(idx)
    plt.grid(alpha=0.4, axis="y")
    plt.legend()
    plt.tight_layout()
    plt.show()

    print("\nFinal parameters (noise-free data):")
    print(f"{'rule':>4} {'center':>9} {'theta RLS':>11} {'theta LS':>11}")
    for l in range(M_RULES):
        print(f"{l + 1:>4} {centers()[l]:>9.3f} {theta[l]:>11.4f} {th_ls[l]:>11.4f}")
    print(f"max |theta_RLS - theta_LS| = {np.max(np.abs(theta - th_ls)):.2e}")


if __name__ == "__main__":
    run()
