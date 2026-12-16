"""
rls_core.py
Common module of Part B: nonlinear function, data generation, fuzzy basis
functions and the recursive least-squares (RLS) algorithm.

Fuzzy system : singleton fuzzifier + product inference + center-average defuzzifier
Membership   : Gaussian, FIXED centers and widths (only the consequents are estimated)
Model        : f(x) = theta^T b(x)   (linear in the parameter vector theta)
"""
import numpy as np

X_MIN, X_MAX = -3.0, 3.0      # input domain
M_RULES = 11                  # number of fuzzy rules
SIGMA_MF = 0.6                # width of every Gaussian membership function
P0_VALUE = 1.0e3              # initial covariance P(0) = P0_VALUE * I


# ---------------------------------------------------------------- function
def g(x):
    """Target nonlinear function: g(x) = exp(x/2) + cos(2x)"""
    return np.exp(x / 2.0) + np.cos(2.0 * x)


def make_data(n_train=200, n_test=100, seed=1):
    """Training inputs in RANDOM order (data arrive one by one) and test inputs."""
    rng = np.random.default_rng(seed)
    x_tr = rng.uniform(X_MIN, X_MAX, n_train)      # not sorted -> online data stream
    x_te = np.sort(rng.uniform(X_MIN, X_MAX, n_test))
    return x_tr, g(x_tr), x_te, g(x_te)


def add_white_noise(y, noise_std, seed=7):
    """y_noisy = y + v,  v ~ N(0, noise_std^2) white Gaussian noise."""
    rng = np.random.default_rng(seed)
    return y + rng.normal(0.0, noise_std, size=np.shape(y))


# ------------------------------------------------------- fuzzy basis functions
def centers():
    return np.linspace(X_MIN, X_MAX, M_RULES)


def rule_colors():
    """One distinct colour per rule (used in all plots that show one line per rule)."""
    import matplotlib.pyplot as plt
    return plt.cm.turbo(np.linspace(0.05, 0.95, M_RULES))


def memberships(x):
    """z[p, l] = exp(-((x_p - c_l)/sigma)^2)"""
    x = np.atleast_1d(x)
    return np.exp(-((x[:, None] - centers()[None, :]) / SIGMA_MF) ** 2)


def fuzzy_basis(x):
    """b[p, l] = z_l(x_p) / sum_m z_m(x_p)   (fuzzy basis functions)"""
    z = memberships(x)
    return z / z.sum(axis=1, keepdims=True)


def fuzzy_output(x, theta):
    """f(x) = theta^T b(x)"""
    return fuzzy_basis(x) @ theta


# ------------------------------------------------------------------- RLS
def rls(x, y, p0=P0_VALUE, theta0=None, snapshots=(0, 10, 50, 200)):
    """
    Recursive least squares:
        K(k)     = P(k-1) b(k) / (1 + b(k)^T P(k-1) b(k))
        theta(k) = theta(k-1) + K(k) [ y(k) - b(k)^T theta(k-1) ]
        P(k)     = P(k-1) - K(k) b(k)^T P(k-1)
    Returns final theta, P and a dictionary of histories.
    """
    B = fuzzy_basis(x)
    n, m = B.shape
    theta = np.zeros(m) if theta0 is None else np.array(theta0, float)
    P = p0 * np.eye(m)
    hist = {"theta": np.zeros((n + 1, m)), "trace": np.zeros(n + 1),
            "err": np.zeros(n), "P_snap": {}}
    hist["theta"][0] = theta
    hist["trace"][0] = np.trace(P)
    if 0 in snapshots:
        hist["P_snap"][0] = P.copy()
    for k in range(n):
        b = B[k]
        Pb = P @ b
        K = Pb / (1.0 + b @ Pb)
        e = y[k] - b @ theta                 # a-priori prediction error
        theta = theta + K * e
        P = P - np.outer(K, Pb)              # = P - P b b^T P / (1 + b^T P b)
        P = 0.5 * (P + P.T)                  # keep P symmetric numerically
        hist["theta"][k + 1] = theta
        hist["trace"][k + 1] = np.trace(P)
        hist["err"][k] = e
        if (k + 1) in snapshots:
            hist["P_snap"][k + 1] = P.copy()
    return theta, P, hist


def batch_ls(x, y):
    """Ordinary (batch) least squares solution, used as a reference."""
    B = fuzzy_basis(x)
    return np.linalg.lstsq(B, y, rcond=None)[0]


def metrics(x, y, theta):
    e = fuzzy_output(x, theta) - y
    return {"MSE": float(np.mean(e ** 2)), "RMSE": float(np.sqrt(np.mean(e ** 2))),
            "MaxAbsErr": float(np.max(np.abs(e)))}
