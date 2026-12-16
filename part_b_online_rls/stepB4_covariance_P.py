"""Step 4: covariance matrix P and trace(P)."""
import matplotlib.pyplot as plt
import numpy as np
from rls_core import make_data, rls, fuzzy_basis, M_RULES, rule_colors

SNAPS = (0, 10, 50, 200)


def run():
    x_tr, y_tr, _, _ = make_data()
    theta, P, hist = rls(x_tr, y_tr, snapshots=SNAPS)
    n = len(x_tr)

    # 1) trace of P
    plt.figure(figsize=(8, 5))
    plt.semilogy(np.arange(n + 1), hist["trace"], lw=2)
    plt.xlabel("Number of processed samples  k")
    plt.ylabel(r"trace$(P(k))$  (log scale)")
    plt.title(r"Step 4: Evolution of trace$(P)$ - $P(0)=10^3 I$")
    plt.grid(alpha=0.4, which="both")
    plt.tight_layout()
    plt.show()

    # 2) heat-maps of P
    fig, axes = plt.subplots(2, 2, figsize=(8, 7.5))
    for ax, k in zip(axes.ravel(), SNAPS):
        Pk = hist["P_snap"][k]
        v = np.max(np.abs(Pk))
        im = ax.imshow(Pk, cmap="coolwarm", vmin=-v, vmax=v)
        ax.set_title(f"P after k = {k} samples")
        ax.set_xlabel("Column index  j")
        ax.set_ylabel("Row index  i")
        ax.set_xticks(range(0, M_RULES, 2)); ax.set_xticklabels(range(1, M_RULES + 1, 2))
        ax.set_yticks(range(0, M_RULES, 2)); ax.set_yticklabels(range(1, M_RULES + 1, 2))
        fig.colorbar(im, ax=ax, label="Value of  $P_{ij}$")
    fig.suptitle("Step 4: Covariance matrix P at different stages of learning")
    fig.tight_layout()
    plt.show()

    # 3) diagonal elements
    plt.figure(figsize=(8, 5))
    B = fuzzy_basis(x_tr)
    Pk = 1e3 * np.eye(M_RULES)
    diag = [np.diag(Pk).copy()]
    for k in range(n):
        b = B[k]; Pb = Pk @ b
        Pk = Pk - np.outer(Pb, Pb) / (1.0 + b @ Pb)
        diag.append(np.diag(Pk).copy())
    diag = np.array(diag)
    for l in range(M_RULES):
        plt.semilogy(diag[:, l], color=rule_colors()[l], label=fr"$P_{{{l + 1}{l + 1}}}$")
    plt.xlabel("Number of processed samples  k")
    plt.ylabel(r"Diagonal element  $P_{ll}(k)$  (log scale)")
    plt.title("Step 4: Diagonal elements of P (variance of each parameter estimate)")
    plt.grid(alpha=0.4, which="both")
    plt.legend(ncol=4, fontsize=8)
    plt.tight_layout()
    plt.show()

    # 4) effect of the initial value P(0)
    plt.figure(figsize=(8, 5))
    for p0 in (1.0, 1e2, 1e3, 1e5):
        _, _, h = rls(x_tr, y_tr, p0=p0)
        plt.semilogy(h["trace"], label=fr"$P(0)={p0:g}\,I$")
    plt.xlabel("Number of processed samples  k")
    plt.ylabel(r"trace$(P(k))$  (log scale)")
    plt.title(r"Step 4: Effect of the initial covariance $P(0)$ on trace$(P)$")
    plt.grid(alpha=0.4, which="both")
    plt.legend()
    plt.tight_layout()
    plt.show()

    print("\ntrace(P) at selected samples:")
    for k in (0, 10, 50, 100, 200):
        print(f"  k = {k:>3}:  trace(P) = {hist['trace'][k]:.4e}")
    print(f"\nSymmetry check  max|P - P^T| = {np.max(np.abs(P - P.T)):.2e}")
    print(f"Smallest eigenvalue of P(200) = {np.linalg.eigvalsh(P).min():.3e}  (must be > 0)")


if __name__ == "__main__":
    run()
