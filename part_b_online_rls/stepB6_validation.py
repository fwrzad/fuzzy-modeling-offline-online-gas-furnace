"""Step 6: validation with data NOT used in training."""
import matplotlib.pyplot as plt
import numpy as np
from rls_core import (g, make_data, add_white_noise, rls, batch_ls, fuzzy_output,
                      metrics, X_MIN, X_MAX)

NOISE_STD = 0.3


def run():
    x_tr, y_tr, x_te, y_te = make_data()
    y_noisy = add_white_noise(y_tr, NOISE_STD)
    th_c, _, h_c = rls(x_tr, y_tr)
    th_n, _, h_n = rls(x_tr, y_noisy)
    xx = np.linspace(X_MIN, X_MAX, 600)

    plt.figure(figsize=(8, 5))
    plt.plot(xx, g(xx), "k-", lw=2, label="True function g(x)")
    plt.plot(xx, fuzzy_output(xx, th_c), "b--", lw=2, label="RLS model - noise-free training")
    plt.plot(xx, fuzzy_output(xx, th_n), "r-.", lw=2, label="RLS model - noisy training")
    plt.scatter(x_te, y_te, c="tab:green", s=20, label="Test data (unseen)")
    plt.xlabel("Input  x")
    plt.ylabel("Output")
    plt.title("Step 6: Validation of the RLS fuzzy models on unseen test data")
    plt.grid(alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(x_te, fuzzy_output(x_te, th_c) - y_te, "o-", ms=3, lw=0.8, label="Noise-free training")
    plt.plot(x_te, fuzzy_output(x_te, th_n) - y_te, "s-", ms=3, lw=0.8, label="Noisy training")
    plt.axhline(0, color="k", lw=0.8)
    plt.xlabel("Test input  x")
    plt.ylabel("Modeling error  f(x) - g(x)")
    plt.title("Step 6: Modeling error on the test data")
    plt.grid(alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(6, 6))
    plt.scatter(y_te, fuzzy_output(x_te, th_c), s=20, label="Noise-free training")
    plt.scatter(y_te, fuzzy_output(x_te, th_n), s=20, marker="s", label="Noisy training")
    lim = [y_te.min(), y_te.max()]
    plt.plot(lim, lim, "k--", label="Ideal (f = g)")
    plt.xlabel("True output  g(x)")
    plt.ylabel("Fuzzy model output  f(x)")
    plt.title("Step 6: Model output vs true output (test data)")
    plt.grid(alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # test error while learning (online)
    ks = np.arange(0, len(x_tr) + 1)
    e_c = [metrics(x_te, y_te, h_c["theta"][k])["RMSE"] for k in ks]
    e_n = [metrics(x_te, y_te, h_n["theta"][k])["RMSE"] for k in ks]
    plt.figure(figsize=(8, 5))
    plt.semilogy(ks, e_c, label="Noise-free training")
    plt.semilogy(ks, e_n, label="Noisy training")
    plt.xlabel("Number of processed samples  k")
    plt.ylabel("Test RMSE  (log scale)")
    plt.title("Step 6: Test error versus the number of training samples")
    plt.grid(alpha=0.4, which="both")
    plt.legend()
    plt.tight_layout()
    plt.show()

    print("\nStep 6 accuracy:")
    print(f"{'model':>28} {'set':>9} {'MSE':>11} {'RMSE':>9} {'MaxAbsErr':>10}")
    for name, th in (("RLS, noise-free training", th_c), ("RLS, noisy training", th_n),
                     ("Batch LS, noisy training", batch_ls(x_tr, y_noisy))):
        for sname, (x, y) in {"train": (x_tr, y_tr), "test": (x_te, y_te)}.items():
            m = metrics(x, y, th)
            print(f"{name:>28} {sname:>9} {m['MSE']:>11.3e} {m['RMSE']:>9.4f} {m['MaxAbsErr']:>10.4f}")


if __name__ == "__main__":
    run()
