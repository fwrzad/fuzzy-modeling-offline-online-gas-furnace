"""Step C1 - the gas-furnace data: time series, cross-correlation and regressor (lag) selection."""
import numpy as np
import matplotlib.pyplot as plt
import gf_core as g


def arx_test_rmse(u, y, y_lag, u_lag, frac=g.TRAIN_FRAC):
    L = 8                                           # common sample set for every lag
    k = np.arange(L, len(y)); t = y[k]; n = int(round(frac * len(t)))
    A = np.column_stack([y[k - y_lag], u[k - u_lag], np.ones(len(k))])
    th = np.linalg.lstsq(A[:n], t[:n], rcond=None)[0]
    e = A @ th - t
    return np.sqrt(np.mean(e[:n] ** 2)), np.sqrt(np.mean(e[n:] ** 2))


def run():
    u, y = g.load_data()
    N = len(y); T = 9.0 * np.arange(N)
    print(f"Samples: {N}, sampling interval 9 s, record length {T[-1]:.0f} s")
    print(f"u: mean {u.mean():.3f} std {u.std():.3f} min {u.min():.3f} max {u.max():.3f}")
    print(f"y: mean {y.mean():.3f} std {y.std():.3f} min {y.min():.3f} max {y.max():.3f}")

    # Fig C01 - raw data
    fig, ax = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
    ax[0].plot(np.arange(1, N + 1), u, color=g.COL["u"], lw=1.4)
    ax[0].set_ylabel("Input u(k): gas rate (scaled)"); ax[0].set_title("Box-Jenkins gas furnace: input (gas flow rate)")
    ax[1].plot(np.arange(1, N + 1), y, color=g.COL["data"], lw=1.4)
    ax[1].set_ylabel("Output y(k): CO$_2$ (%)"); ax[1].set_xlabel("Sample index k (sampling interval = 9 s)")
    ax[1].set_title("Output (CO$_2$ concentration in exhaust gas)")
    for a in ax: a.grid(alpha=.3)
    fig.tight_layout(); plt.show()

    # Fig C02 - cross-correlation -> delay
    lags = np.arange(0, 13)
    cc = [np.corrcoef(y[d:], u[:N - d])[0, 1] for d in lags]
    best = lags[int(np.argmax(np.abs(cc)))]
    print("corr(y(k),u(k-d)):", " ".join(f"d={d}:{c:+.3f}" for d, c in zip(lags, cc)))
    print(f"Strongest correlation at d = {best} samples ({9*best} s)")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.stem(lags, cc, basefmt=" ")
    ax.axhline(0, color="k", lw=.8)
    ax.set_xlabel("Input delay d (samples, 1 sample = 9 s)"); ax.set_ylabel(r"Correlation  $\rho(y(k),u(k-d))$")
    ax.set_title("Cross-correlation between gas rate and CO$_2$ (delay identification)"); ax.grid(alpha=.3)
    fig.tight_layout(); plt.show()

    # Fig C03 - choice of u-lag with a linear ARX screening model y(k)=a*y(k-1)+b*u(k-d)+c
    ds = np.arange(0, 9)
    res = np.array([arx_test_rmse(u, y, 1, d) for d in ds])
    for d, r in zip(ds, res):
        print(f"  linear ARX  y(k-1), u(k-{d}):  train RMSE {r[0]:.3f}   test RMSE {r[1]:.3f}")
    fig, ax = plt.subplots(figsize=(8, 4.8)); w = .38
    ax.bar(ds - w / 2, res[:, 0], w, label="Training RMSE", color="#9ecae1")
    ax.bar(ds + w / 2, res[:, 1], w, label="Test RMSE", color="#3182bd")
    ax.set_xlabel("Input lag d in regressor u(k-d)"); ax.set_ylabel("One-step RMSE (CO$_2$ %)")
    ax.set_title("Regressor screening with a linear ARX model  y(k)=a y(k-1)+b u(k-d)+c")
    ax.legend(); ax.grid(alpha=.3, axis="y"); fig.tight_layout(); plt.show()

    # Fig C04 - regressor space and chronological split
    d = g.prepare(); n = d["n"]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.scatter(d["X"][:n, 0], d["X"][:n, 1], c=d["t"][:n], cmap="viridis", s=22, label="Training samples")
    ax.scatter(d["X"][n:, 0], d["X"][n:, 1], c=d["t"][n:], cmap="viridis", s=36, marker="s", edgecolor="k", label="Test samples")
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(d["t"].min(), d["t"].max()))
    fig.colorbar(sm, ax=ax, label="Target y(k) (CO$_2$ %)")
    ax.set_xlabel("Regressor $x_1 = y(k-1)$ (CO$_2$ %)"); ax.set_ylabel("Regressor $x_2 = u(k-4)$ (gas rate)")
    ax.set_title(f"Regressor space: {n} training / {len(d['t'])-n} test samples"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); plt.show()


if __name__ == "__main__":
    run()
