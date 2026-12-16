"""Step 3: offline (batch) gradient-descent training of the fuzzy system."""
import matplotlib.pyplot as plt
import numpy as np
from fuzzy_core import g, make_data, init_params, train, fuzzy_output, X_MIN, X_MAX
from step2_fuzzy_system import plot_mfs

ALPHA = 0.5
EPOCHS = 5000


def run():
    x_tr, y_tr, x_te, y_te = make_data()
    p0 = init_params(1)
    params, hist = train(x_tr, y_tr, p0, ALPHA, EPOCHS, x_te, y_te)

    # 1) learning curve
    plt.figure(figsize=(8, 5))
    plt.semilogy(hist["train"], label="Training cost J")
    plt.xlabel("Epoch (iteration of offline gradient descent)")
    plt.ylabel(r"Cost  $J=\frac{1}{2N}\sum (f(x_p)-y_p)^2$   (log scale)")
    plt.title(f"Step 3: Learning curve  (alpha = {ALPHA}, IC-1)")
    plt.grid(alpha=0.4, which="both")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # 2) output of the system during training
    xx = np.linspace(X_MIN, X_MAX, 500)
    plt.figure(figsize=(8, 5))
    plt.plot(xx, g(xx), "k-", lw=3, label="True function g(x)")
    for k, p in sorted(hist["snap"].items()):
        f, _, _ = fuzzy_output(xx, *p)
        plt.plot(xx, f, "--", label=f"Epoch {k}")
    plt.xlabel("Input  x")
    plt.ylabel("Output")
    plt.title("Step 3: Fuzzy system output at different epochs of training")
    plt.grid(alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # 3) membership functions after training
    plot_mfs(params, "Step 3: Membership functions AFTER training")

    # 4) final parameters
    ybar, xc, sigma = params
    print("\nFinal parameters after training:")
    print(f"{'rule':>4} {'ybar':>10} {'center':>10} {'sigma':>10}")
    for l in range(len(xc)):
        print(f"{l + 1:>4} {ybar[l]:>10.4f} {xc[l]:>10.4f} {sigma[l]:>10.4f}")
    return params


if __name__ == "__main__":
    run()
