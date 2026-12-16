"""Step C3 - OFFLINE modelling: batch gradient descent on theta, centres c and widths sigma."""
import numpy as np
import matplotlib.pyplot as plt
import gf_core as g
from stepC2_fuzzy_structure import initial_model

LRS = [0.1, 0.5, 2.0]
EPOCHS = 3000
BEST_LR = 0.5


def train_all():
    d, C, S, th0 = initial_model(); n = d["n"]
    Xtr, ttr, Xte, tte = d["Xn"][:n], d["tn"][:n], d["Xn"][n:], d["tn"][n:]
    out = {}
    for lr in LRS:
        t0 = g.timer()
        th, C2, S2, h = g.gd_train(Xtr, ttr, th0, C, S, lr, EPOCHS, Xte, tte)
        out[lr] = dict(theta=th, C=C2, S=S2, hist=h, time=g.timer() - t0)
    return d, C, S, th0, out


def run():
    d, C, S, th0, out = train_all(); n = d["n"]; rng = d["rng"]; M = len(C); cols = g.rule_colors(M)
    for lr in LRS:
        h = out[lr]["hist"]
        print(f"lr={lr}:  final train RMSE {np.sqrt(2*h['J'][-1])*rng:.3f}  test RMSE {np.sqrt(2*h['Jv'][-1])*rng:.3f}  time {out[lr]['time']:.2f}s")

    # Fig C08 - learning curves for 3 learning rates
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for lr, c in zip(LRS, ["#6baed6", "#2171b5", "#08306b"]):
        ax.semilogy(np.arange(1, EPOCHS + 1), out[lr]["hist"]["J"], color=c, lw=1.8, label=f"Training, $\\alpha$={lr}")
        ax.semilogy(np.arange(1, EPOCHS + 1), out[lr]["hist"]["Jv"], color=c, lw=1.2, ls="--", label=f"Test, $\\alpha$={lr}")
    ax.set_xlabel("Epoch (full-batch iteration)"); ax.set_ylabel("Cost $J=\\frac{1}{2N}\\sum e^2$ (normalised)")
    ax.set_title("Offline gradient descent: cost for different learning rates"); ax.legend(ncol=2); ax.grid(alpha=.3, which="both")
    fig.tight_layout(); plt.show()

    # Fig C09 - membership functions before/after training (selected lr)
    r = out[BEST_LR]; x = np.linspace(-0.1, 1.1, 400)
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5), sharey=True)
    for i, nm in enumerate(["$x_1 = y(k-1)$", "$x_2 = u(k-4)$"]):
        for l in range(M):
            ax[0, i].plot(x, np.exp(-((x - C[l, i]) / S[l, i]) ** 2), color=cols[l], lw=1.6)
            ax[1, i].plot(x, np.exp(-((x - r["C"][l, i]) / r["S"][l, i]) ** 2), color=cols[l], lw=1.6)
        ax[0, i].set_title(f"Before training: {nm}"); ax[1, i].set_title(f"After gradient descent: {nm}")
        ax[1, i].set_xlabel(f"Normalised {nm}")
    for a in ax[:, 0]: a.set_ylabel("Membership degree")
    for a in ax.ravel(): a.grid(alpha=.3)
    fig.tight_layout(); plt.show()

    # Fig C10 - one-step prediction (train + test)
    B = g.basis(d["Xn"], r["C"], r["S"]); yhat = g.to_orig(B @ r["theta"], d)
    fig, ax = plt.subplots(2, 1, figsize=(9.5, 7), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    ax[0].plot(d["k"] + 1, d["t"], color=g.COL["data"], lw=1.6, label="Measured CO$_2$")
    ax[0].plot(d["k"] + 1, yhat, color=g.COL["gd"], lw=1.4, ls="--", label="Offline fuzzy model (GD)")
    ax[1].plot(d["k"] + 1, yhat - d["t"], color=g.COL["gd"], lw=1.2)
    for a in ax: a.axvline(d["k"][n] + 1, color="k", ls=":", lw=1.2); a.grid(alpha=.3)
    ax[0].text(d["k"][n] + 2, d["t"].min() + .2, "test →"); ax[0].text(d["k"][n] - 2, d["t"].min() + .2, "← train", ha="right")
    ax[0].set_ylabel("CO$_2$ (%)"); ax[0].set_title(f"Offline (GD, $\\alpha$={BEST_LR}) one-step-ahead prediction"); ax[0].legend(loc="upper left")
    ax[1].set_ylabel("Error (CO$_2$ %)"); ax[1].set_xlabel("Sample index k")
    fig.tight_layout(); plt.show()


if __name__ == "__main__":
    run()
