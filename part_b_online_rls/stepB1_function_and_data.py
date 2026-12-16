"""Step 1: new nonlinear function, input domain and noise-free / noisy data."""
import matplotlib.pyplot as plt
import numpy as np
from rls_core import g, make_data, add_white_noise, X_MIN, X_MAX

NOISE_STD = 0.3


def run():
    x_tr, y_tr, x_te, y_te = make_data()
    y_noisy = add_white_noise(y_tr, NOISE_STD)
    xx = np.linspace(X_MIN, X_MAX, 600)

    plt.figure(figsize=(8, 5))
    plt.plot(xx, g(xx), "k-", lw=2, label=r"True function $g(x)=e^{x/2}+\cos(2x)$")
    plt.scatter(x_tr, y_tr, s=14, c="tab:blue", label=f"Noise-free training data (N={len(x_tr)})")
    plt.scatter(x_te, y_te, s=18, c="tab:red", marker="x", label=f"Test data (N={len(x_te)})")
    plt.xlabel("Input  x")
    plt.ylabel("Output  y = g(x)")
    plt.title("Step 1: Nonlinear function and noise-free input-output data")
    plt.grid(alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(xx, g(xx), "k-", lw=2, label="True function g(x)")
    plt.scatter(x_tr, y_noisy, s=14, c="tab:orange",
                label=fr"Noisy data  $y=g(x)+v$,  $v\sim N(0,{NOISE_STD}^2)$")
    plt.xlabel("Input  x")
    plt.ylabel("Measured output  y")
    plt.title("Step 1: Training data corrupted by white Gaussian noise")
    plt.grid(alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(np.arange(1, len(x_tr) + 1), x_tr, ".-", lw=0.6, ms=4)
    plt.xlabel("Sample index  k  (order of arrival)")
    plt.ylabel("Input  x(k)")
    plt.title("Step 1: Online data stream - inputs arrive one by one in random order")
    plt.grid(alpha=0.4)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run()
