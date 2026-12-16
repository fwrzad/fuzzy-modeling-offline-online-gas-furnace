"""Step 4: effect of different learning rates (alpha)."""
import matplotlib.pyplot as plt
import numpy as np
from fuzzy_core import g, make_data, init_params, train, fuzzy_output, metrics, X_MIN, X_MAX

ALPHAS = [0.05, 0.2, 0.5, 2.0]
EPOCHS = 5000


def run():
    x_tr, y_tr, x_te, y_te = make_data()
    results = {}
    for a in ALPHAS:
        results[a] = train(x_tr, y_tr, init_params(1), a, EPOCHS, x_te, y_te)

    plt.figure(figsize=(8, 5))
    for a in ALPHAS:
        plt.semilogy(results[a][1]["train"], label=f"alpha = {a}")
    plt.xlabel("Epoch")
    plt.ylabel("Training cost J (log scale)")
    plt.title("Step 4: Learning curves for different learning rates (IC-1)")
    plt.grid(alpha=0.4, which="both")
    plt.legend()
    plt.tight_layout()
    plt.show()

    xx = np.linspace(X_MIN, X_MAX, 500)
    plt.figure(figsize=(8, 5))
    plt.plot(xx, g(xx), "k-", lw=3, label="True function g(x)")
    for a in ALPHAS:
        f, _, _ = fuzzy_output(xx, *results[a][0])
        plt.plot(xx, f, "--", label=f"alpha = {a}")
    plt.xlabel("Input  x")
    plt.ylabel("Output")
    plt.title(f"Step 4: Final fuzzy output after {EPOCHS} epochs for different alpha")
    plt.grid(alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()

    print("\nStep 4 results (training data):")
    print(f"{'alpha':>8} {'MSE':>12} {'RMSE':>10} {'MaxAbsErr':>10}")
    for a in ALPHAS:
        m = metrics(x_tr, y_tr, results[a][0])
        print(f"{a:>8} {m['MSE']:>12.3e} {m['RMSE']:>10.4f} {m['MaxAbsErr']:>10.4f}")


if __name__ == "__main__":
    run()
