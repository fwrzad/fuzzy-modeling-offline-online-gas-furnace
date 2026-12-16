"""Step 1: nonlinear function, input domain and input-output data."""
import matplotlib.pyplot as plt
import numpy as np
from fuzzy_core import g, make_data, X_MIN, X_MAX


def run():
    x_tr, y_tr, x_te, y_te = make_data()
    xx = np.linspace(X_MIN, X_MAX, 500)

    plt.figure(figsize=(8, 5))
    plt.plot(xx, g(xx), "k-", lw=2, label=r"True function $g(x)=\sin(x)+x^2$")
    plt.scatter(x_tr, y_tr, s=14, c="tab:blue", label=f"Training data (N={len(x_tr)})")
    plt.scatter(x_te, y_te, s=18, c="tab:red", marker="x", label=f"Test data (N={len(x_te)})")
    plt.xlabel("Input  x")
    plt.ylabel("Output  y = g(x)")
    plt.title("Step 1: Nonlinear function and collected input-output data")
    plt.grid(alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run()
