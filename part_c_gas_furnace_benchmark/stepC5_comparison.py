"""Step C5 - comparison of the offline (GD) and online (RLS) fuzzy models, plus a linear ARX baseline."""
import numpy as np
import matplotlib.pyplot as plt
import gf_core as g
from stepC3_offline_gd import train_all, BEST_LR
from stepC4_online_rls import run_rls_stream


def run():
    d, C, S, th0, out = train_all(); n = d["n"]; rng = d["rng"]
    _, _, _, B, r, dt = run_rls_stream()
    gd = out[BEST_LR]
    yg = g.to_orig(g.predict(d["Xn"], gd["theta"], gd["C"], gd["S"]), d)
    # RLS used in the same way as GD (trained on the training part, frozen on test)
    r_tr = g.rls(B[:n], d["tn"][:n]); yr_frozen = g.to_orig(B @ r_tr["theta"], d)
    yr_stream = g.to_orig(r["pred"], d)
    # linear ARX baseline (least squares on training part)
    A = np.column_stack([d["X"], np.ones(len(d["t"]))]); th = np.linalg.lstsq(A[:n], d["t"][:n], rcond=None)[0]; yl = A @ th
    t = d["t"]

    rows = {"Offline fuzzy (GD)": yg, "Online fuzzy (RLS, frozen)": yr_frozen,
            "Online fuzzy (RLS, streaming)": yr_stream, "Linear ARX (LS)": yl}
    tab = {}
    print(f"{'Model':32s} {'RMSE tr':>8s} {'RMSE te':>8s} {'MAE te':>8s} {'R2 te':>8s}")
    for nm, yh in rows.items():
        mt, mv = g.metrics(t[:n], yh[:n]), g.metrics(t[n:], yh[n:]); tab[nm] = (mt, mv)
        print(f"{nm:32s} {mt['RMSE']:8.3f} {mv['RMSE']:8.3f} {mv['MAE']:8.3f} {mv['R2']:8.3f}")
    print(f"Computation time:  GD {gd['time']:.2f} s ({3000} epochs)   RLS {dt*1000:.1f} ms ({len(t)} samples)")
    print(f"Parameters:  GD {len(C)*5}  RLS {len(C)}  ARX 3")

    k = d["k"] + 1
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    sl = slice(n, None)
    ax.plot(k[sl], t[sl], color=g.COL["data"], lw=2, label="Measured CO$_2$")
    ax.plot(k[sl], yg[sl], color=g.COL["gd"], lw=1.5, ls="--", label="Offline fuzzy (GD)")
    ax.plot(k[sl], yr_frozen[sl], color=g.COL["rls"], lw=1.5, ls="-.", label="Online fuzzy (RLS, frozen $\\theta$)")
    ax.plot(k[sl], yr_stream[sl], color="#9467bd", lw=1.3, ls=":", label="Online fuzzy (RLS, streaming)")
    ax.set_xlabel("Sample index k (test region)"); ax.set_ylabel("CO$_2$ (%)")
    ax.set_title("Test-region one-step prediction: offline vs online"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); plt.show()                                                           # C14

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for a, yh, c, nm in [(ax[0], yg, g.COL["gd"], "Offline (GD)"), (ax[1], yr_stream, g.COL["rls"], "Online (RLS, streaming)")]:
        a.hist(yh[n:] - t[n:], bins=18, color=c, alpha=.8, edgecolor="k"); a.axvline(0, color="k", lw=1)
        a.set_xlabel("Prediction error on test set (CO$_2$ %)"); a.set_title(nm); a.grid(alpha=.3)
    ax[0].set_ylabel("Number of samples"); fig.tight_layout(); plt.show()                    # C15

    lim = [t.min() - .5, t.max() + .5]
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.2), sharex=True, sharey=True)
    for a, yh, c, nm in [(ax[0], yg, g.COL["gd"], "Offline (GD)"), (ax[1], yr_stream, g.COL["rls"], "Online (RLS, streaming)")]:
        a.plot(lim, lim, "k--", lw=1); a.scatter(t[:n], yh[:n], s=14, color="0.65", label="Train")
        a.scatter(t[n:], yh[n:], s=22, color=c, label="Test"); a.set_xlabel("Measured CO$_2$ (%)"); a.set_title(nm)
        a.legend(); a.grid(alpha=.3); a.set_aspect("equal")
    ax[0].set_ylabel("Predicted CO$_2$ (%)"); fig.tight_layout(); plt.show()                 # C16

    names = list(rows); w = .38; x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w / 2, [tab[n_][0]["RMSE"] for n_ in names], w, label="Training", color="#9ecae1")
    ax.bar(x + w / 2, [tab[n_][1]["RMSE"] for n_ in names], w, label="Test", color="#3182bd")
    ax.set_xticks(x); ax.set_xticklabels([n_.replace(" (", "\n(") for n_ in names]); ax.set_ylabel("RMSE (CO$_2$ %)")
    ax.set_title("Accuracy summary (one-step-ahead prediction)"); ax.legend(); ax.grid(alpha=.3, axis="y")
    fig.tight_layout(); plt.show()                                                           # C17


if __name__ == "__main__":
    run()
