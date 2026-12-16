"""Step 6: validation with data NOT used in training (test data)."""
import matplotlib.pyplot as plt
import numpy as np
from fuzzy_core import g, make_data, init_params, train, fuzzy_output, metrics, X_MIN, X_MAX

ALPHA = 0.5
EPOCHS = 5000


def run():
    x_tr, y_tr, x_te, y_te = make_data()
    params, hist = train(x_tr, y_tr, init_params(1), ALPHA, EPOCHS, x_te, y_te)
    xx = np.linspace(X_MIN, X_MAX, 500)
    f_te, _, _ = fuzzy_output(x_te, *params)

    plt.figure(figsize=(8, 5))
    plt.plot(xx, g(xx), "k-", lw=2, label="True function g(x)")
    plt.plot(xx, fuzzy_output(xx, *params)[0], "r--", lw=2, label="Fuzzy model f(x)")
    plt.scatter(x_te, y_te, c="tab:blue", s=22, label="Test data (unseen)")
    plt.xlabel("Input  x")
    plt.ylabel("Output")
    plt.title("Step 6: Validation of the trained fuzzy model on test data")
    plt.grid(alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.stem(x_te, f_te - y_te, basefmt=" ")
    plt.xlabel("Test input  x")
    plt.ylabel("Modeling error  f(x) - g(x)")
    plt.title("Step 6: Modeling error on test data")
    plt.grid(alpha=0.4)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(6, 6))
    plt.scatter(y_te, f_te, s=22)
    lim = [min(y_te.min(), f_te.min()), max(y_te.max(), f_te.max())]
    plt.plot(lim, lim, "k--", label="Ideal (f = g)")
    plt.xlabel("True output  g(x)")
    plt.ylabel("Fuzzy model output  f(x)")
    plt.title("Step 6: Model output vs true output (test data)")
    plt.grid(alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.semilogy(hist["train"], label="Training cost")
    plt.semilogy(hist["test"], "--", label="Test cost")
    plt.xlabel("Epoch")
    plt.ylabel("Cost J (log scale)")
    plt.title("Step 6: Training cost vs test cost")
    plt.grid(alpha=0.4, which="both")
    plt.legend()
    plt.tight_layout()
    plt.show()

    print("\nStep 6 accuracy:")
    for name, (x, y) in {"Training": (x_tr, y_tr), "Test": (x_te, y_te)}.items():
        m = metrics(x, y, params)
        print(f"{name:>9}:  MSE = {m['MSE']:.3e}   RMSE = {m['RMSE']:.4f}   MaxAbsErr = {m['MaxAbsErr']:.4f}")


if __name__ == "__main__":
    run()
