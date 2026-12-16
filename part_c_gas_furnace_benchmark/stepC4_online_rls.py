"""Step C4 - ONLINE modelling: recursive least squares on the consequent parameters theta."""
import numpy as np
import matplotlib.pyplot as plt
import gf_core as g
from stepC2_fuzzy_structure import initial_model


def run_rls_stream():
    """Genuinely online: predict y(k) with theta(k-1), then update, over the whole record (train and test)."""
    d, C, S, th0 = initial_model()
    B = g.basis(d["Xn"], C, S)
    t0 = g.timer(); r = g.rls(B, d["tn"]); dt = g.timer() - t0
    return d, C, S, B, r, dt


def run():
    d, C, S, B, r, dt = run_rls_stream(); n = d["n"]; rng = d["rng"]; M = len(C); cols = g.rule_colors(M)
    k = d["k"] + 1
    # frozen model: RLS on training part only, then theta fixed
    r_tr = g.rls(B[:n], d["tn"][:n]); frozen = B[n:] @ r_tr["theta"]
    print(f"RLS total time for {len(k)} samples: {dt*1000:.1f} ms")
    print("Final theta (RLS, stream):", np.round(r["theta"], 3))
    print(f"Frozen-theta test RMSE: {np.sqrt(np.mean((frozen-d['tn'][n:])**2))*rng:.3f}")
    print(f"Streaming (predict-then-update) test RMSE: {np.sqrt(np.mean(r['err'][n:]**2))*rng:.3f}")

    fig, ax = plt.subplots(figsize=(9, 5))
    for l in range(M): ax.plot(k, r["TH"][:, l], color=cols[l], lw=1.5, label=f"$\\theta_{{{l+1}}}$")
    ax.axvline(k[n], color="k", ls=":"); ax.set_ylim(-0.5, 1.5)
    ax.set_xlabel("Sample index k"); ax.set_ylabel("Consequent parameter $\\theta_l(k)$ (normalised)")
    ax.set_title("RLS: convergence of the consequent parameters"); ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(.5, -.15)); ax.grid(alpha=.3)
    fig.tight_layout(); plt.show()                                                           # C11

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.semilogy(k, r["trP"], color=g.COL["rls"], lw=1.8)
    ax.set_xlabel("Sample index k"); ax.set_ylabel("trace $P(k)$")
    ax.set_title("RLS: decay of the covariance trace (parameter uncertainty)"); ax.grid(alpha=.3, which="both")
    fig.tight_layout(); plt.show()                                                           # C12

    yhat = g.to_orig(r["pred"], d)
    fig, ax = plt.subplots(2, 1, figsize=(9.5, 7), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    ax[0].plot(k, d["t"], color=g.COL["data"], lw=1.6, label="Measured CO$_2$")
    ax[0].plot(k, yhat, color=g.COL["rls"], lw=1.4, ls="--", label="Online fuzzy model (RLS), a-priori prediction")
    ax[1].plot(k, yhat - d["t"], color=g.COL["rls"], lw=1.2)
    for a in ax: a.axvline(k[n], color="k", ls=":", lw=1.2); a.grid(alpha=.3)
    ax[0].set_ylabel("CO$_2$ (%)"); ax[0].set_title("Online (RLS) one-step-ahead prediction, predict-then-update"); ax[0].legend(loc="lower left")
    ax[1].set_ylim(-3, 2); ax[1].text(k[0] + 3, -2.7, "initial transient (error \u2248 -7.8) is clipped", fontsize=10)
    ax[1].set_ylabel("Error (CO$_2$ %)"); ax[1].set_xlabel("Sample index k")
    fig.tight_layout(); plt.show()                                                           # C13


if __name__ == "__main__":
    run()
