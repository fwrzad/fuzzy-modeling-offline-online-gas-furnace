"""Step 5: effect of different initial conditions."""
import matplotlib.pyplot as plt
import numpy as np
from fuzzy_core import g, make_data, init_params, train, fuzzy_output, metrics, X_MIN, X_MAX
from step2_fuzzy_system import plot_mfs

ALPHA = 0.5
EPOCHS = 5000
NAMES = {1: "IC-1: uniform centers, ybar=0, sigma=0.8",
         2: "IC-2: uniform centers, random ybar, sigma=0.5",
         3: "IC-3: random centers, random ybar, random sigma"}


def run():
    x_tr, y_tr, x_te, y_te = make_data()
    xx = np.linspace(X_MIN, X_MAX, 500)
    results = {}
    for k in (1, 2, 3):
        p0 = init_params(k)
        results[k] = (p0,) + train(x_tr, y_tr, p0, ALPHA, EPOCHS, x_te, y_te)

    # initial outputs
    plt.figure(figsize=(8, 5))
    plt.plot(xx, g(xx), "k-", lw=3, label="True function g(x)")
    for k in (1, 2, 3):
        f, _, _ = fuzzy_output(xx, *results[k][0])
        plt.plot(xx, f, "--", label=NAMES[k])
    plt.xlabel("Input  x")
    plt.ylabel("Output")
    plt.title("Step 5: Fuzzy system output BEFORE training for the 3 initial conditions")
    plt.grid(alpha=0.4)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.show()

    # learning curves
    plt.figure(figsize=(8, 5))
    for k in (1, 2, 3):
        plt.semilogy(results[k][2]["train"], label=NAMES[k])
    plt.xlabel("Epoch")
    plt.ylabel("Training cost J (log scale)")
    plt.title(f"Step 5: Learning curves for different initial conditions (alpha={ALPHA})")
    plt.grid(alpha=0.4, which="both")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.show()

    # final outputs
    plt.figure(figsize=(8, 5))
    plt.plot(xx, g(xx), "k-", lw=3, label="True function g(x)")
    for k in (1, 2, 3):
        f, _, _ = fuzzy_output(xx, *results[k][1])
        plt.plot(xx, f, "--", label=NAMES[k])
    plt.xlabel("Input  x")
    plt.ylabel("Output")
    plt.title(f"Step 5: Fuzzy system output AFTER {EPOCHS} epochs")
    plt.grid(alpha=0.4)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.show()

    # membership functions after training for each IC
    for k in (1, 2, 3):
        plot_mfs(results[k][1], f"Step 5: Membership functions after training ({NAMES[k]})")

    print("\nStep 5 results (training data):")
    print(f"{'IC':>4} {'MSE':>12} {'RMSE':>10} {'MaxAbsErr':>10}")
    for k in (1, 2, 3):
        m = metrics(x_tr, y_tr, results[k][1])
        print(f"{k:>4} {m['MSE']:>12.3e} {m['RMSE']:>10.4f} {m['MaxAbsErr']:>10.4f}")


if __name__ == "__main__":
    run()
