"""Step 2: structure of the fuzzy system (linear in the parameters)."""
import matplotlib.pyplot as plt
import numpy as np
from rls_core import (g, X_MIN, X_MAX, M_RULES, SIGMA_MF, centers,
                      memberships, fuzzy_basis, batch_ls, fuzzy_output, make_data, rule_colors)


def run():
    xx = np.linspace(X_MIN, X_MAX, 600)

    plt.figure(figsize=(8, 5))
    z = memberships(xx)
    for l in range(M_RULES):
        plt.plot(xx, z[:, l], color=rule_colors()[l], label=f"Rule {l + 1}")
    plt.xlabel("Input  x")
    plt.ylabel(r"Membership degree  $z^l(x)$")
    plt.title(f"Step 2: Gaussian membership functions (M={M_RULES}, sigma={SIGMA_MF})")
    plt.grid(alpha=0.4)
    plt.legend(ncol=6, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 5))
    b = fuzzy_basis(xx)
    for l in range(M_RULES):
        plt.plot(xx, b[:, l], color=rule_colors()[l], label=f"Rule {l + 1}")
    plt.plot(xx, b.sum(axis=1), "k--", lw=1.5, label="Sum of all basis functions")
    plt.xlabel("Input  x")
    plt.ylabel(r"Fuzzy basis function  $b_l(x)$")
    plt.title("Step 2: Fuzzy basis functions (partition of unity)")
    plt.grid(alpha=0.4)
    plt.legend(ncol=6, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    plt.tight_layout()
    plt.show()

    # best achievable approximation with this structure (batch least squares, noise-free)
    x_tr, y_tr, _, _ = make_data()
    th = batch_ls(x_tr, y_tr)
    plt.figure(figsize=(8, 5))
    plt.plot(xx, g(xx), "k-", lw=2, label="True function g(x)")
    plt.plot(xx, fuzzy_output(xx, th), "r--", lw=2, label="Best fit of this fuzzy structure (batch LS)")
    plt.scatter(centers(), th, c="tab:blue", zorder=3, label=r"Optimal consequents $\theta_l$")
    plt.xlabel("Input  x")
    plt.ylabel("Output")
    plt.title("Step 2: Approximation capability of the chosen structure")
    plt.grid(alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()

    structure_study()


def structure_study():
    """Console table used to choose M (number of rules) and sigma (width) - noise-free RLS."""
    import rls_core as rc
    x_tr, y_tr, x_te, y_te = rc.make_data()
    m0, s0 = rc.M_RULES, rc.SIGMA_MF
    print("\nChoice of the structure - test RMSE of RLS (noise-free) / condition number of B:")
    print(f"{'M':>4} {'sigma':>7} {'test RMSE':>11} {'cond(B)':>9}")
    for m in (9, 11, 13):
        for sg in (0.35, 0.45, 0.6, 0.8):
            rc.M_RULES, rc.SIGMA_MF = m, sg
            th, _, _ = rc.rls(x_tr, y_tr)
            print(f"{m:>4} {sg:>7} {rc.metrics(x_te, y_te, th)['RMSE']:>11.4f} "
                  f"{np.linalg.cond(rc.fuzzy_basis(x_tr)):>9.2f}")
    rc.M_RULES, rc.SIGMA_MF = m0, s0


if __name__ == "__main__":
    run()
