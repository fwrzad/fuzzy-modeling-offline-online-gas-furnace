"""Step C2 - fuzzy structure: k-means rule centres, Gaussian membership functions, basis functions."""
import numpy as np
import matplotlib.pyplot as plt
import gf_core as g


def initial_model():
    d = g.prepare(); n = d["n"]
    C, S = g.kmeans_init(d["Xn"][:n])
    theta0 = d["tn"][:n].mean() * np.ones(len(C))
    return d, C, S, theta0


def run():
    d, C, S, th0 = initial_model(); n = d["n"]; M = len(C); cols = g.rule_colors(M)
    print(f"{M} rules, {2*M*2+M} adjustable parameters offline (theta, c, sigma); {M} parameters online (theta)")
    for l in range(M):
        print(f"  rule {l+1}: c=({C[l,0]:.3f},{C[l,1]:.3f})  sigma=({S[l,0]:.3f},{S[l,1]:.3f})")

    # Fig C05 - rule centres in the regressor plane with 1-sigma ellipses
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.scatter(d["Xn"][:n, 0], d["Xn"][:n, 1], s=12, color="0.7", label="Training data")
    th = np.linspace(0, 2 * np.pi, 200)
    for l in range(M):
        ax.plot(C[l, 0] + S[l, 0] * np.cos(th), C[l, 1] + S[l, 1] * np.sin(th), color=cols[l], lw=1.8)
        ax.plot(C[l, 0], C[l, 1], "o", color=cols[l], ms=8, mec="k", label=f"Rule {l+1}")
    ax.set_xlabel("Normalised $x_1 = y(k-1)$"); ax.set_ylabel("Normalised $x_2 = u(k-4)$")
    ax.set_title("Rule centres (k-means) and widths $\\sigma$ in the regressor plane")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, -.12)); ax.grid(alpha=.3)
    fig.tight_layout(); plt.show()

    # Fig C06 - 1-D membership functions of each input
    fig, ax = plt.subplots(2, 1, figsize=(8, 8))
    x = np.linspace(-0.1, 1.1, 400)
    for i, nm in enumerate(["$x_1 = y(k-1)$", "$x_2 = u(k-4)$"]):
        for l in range(M):
            ax[i].plot(x, np.exp(-((x - C[l, i]) / S[l, i]) ** 2), color=cols[l], lw=1.8, label=f"Rule {l+1}")
        ax[i].set_xlabel(f"Normalised {nm}"); ax[i].set_ylabel("Membership degree"); ax[i].grid(alpha=.3)
        ax[i].set_title(f"Initial Gaussian membership functions for input {nm}")
    ax[0].legend(ncol=6, loc="upper center", bbox_to_anchor=(.5, -.2))
    fig.tight_layout(); plt.show()

    # Fig C07 - fuzzy basis functions along the actual data trajectory
    B = g.basis(d["Xn"], C, S)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for l in range(M):
        ax.plot(d["k"] + 1, B[:, l], color=cols[l], lw=1.3, label=f"$b_{{{l+1}}}$")
    ax.axvline(d["k"][n] + 1, color="k", ls="--", lw=1); ax.text(d["k"][n] + 2, .93, "test region")
    ax.set_xlabel("Sample index k"); ax.set_ylabel("Fuzzy basis function $b_l(x(k))$")
    ax.set_title("Fuzzy basis functions along the data record"); ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(.5, -.18)); ax.grid(alpha=.3)
    fig.tight_layout(); plt.show()


if __name__ == "__main__":
    run()
