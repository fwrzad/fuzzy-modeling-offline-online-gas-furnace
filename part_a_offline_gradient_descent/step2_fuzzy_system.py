"""Step 2: structure of the fuzzy system and its initial (untrained) behaviour."""
import matplotlib.pyplot as plt
import numpy as np
from fuzzy_core import (g, X_MIN, X_MAX, M_RULES, init_params,
                        memberships, fuzzy_output)


def plot_mfs(params, title):
    ybar, xc, sigma = params
    xx = np.linspace(X_MIN, X_MAX, 500)
    z = memberships(xx, xc, sigma)
    plt.figure(figsize=(8, 5))
    for l in range(len(xc)):
        plt.plot(xx, z[:, l], label=f"Rule {l + 1}")
    plt.xlabel("Input  x")
    plt.ylabel(r"Membership degree  $\mu_{A^l}(x)$")
    plt.title(title)
    plt.grid(alpha=0.4)
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.show()


def run():
    params = init_params(1)
    plot_mfs(params, f"Step 2: Initial Gaussian membership functions (M={M_RULES} rules, IC-1)")

    xx = np.linspace(X_MIN, X_MAX, 500)
    f0, _, _ = fuzzy_output(xx, *params)
    plt.figure(figsize=(8, 5))
    plt.plot(xx, g(xx), "k-", lw=2, label="True function g(x)")
    plt.plot(xx, f0, "r--", lw=2, label="Initial fuzzy system output f(x)")
    plt.xlabel("Input  x")
    plt.ylabel("Output")
    plt.title("Step 2: Output of the fuzzy system before training")
    plt.grid(alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run()
