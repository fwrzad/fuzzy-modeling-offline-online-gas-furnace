"""
fuzzy_core.py
Common module of the project: nonlinear function, data generation,
fuzzy system and gradients.
Fuzzy system: singleton fuzzifier + product inference + center-average defuzzifier
Membership functions: Gaussian
"""
import numpy as np

X_MIN, X_MAX = -2.0, 2.0     # domain of the input
M_RULES = 7                  # number of fuzzy rules
SIGMA_MIN = 0.05             # lower bound for sigma (numerical safety)


# ---------------------------------------------------------------- function
def g(x):
    """Target nonlinear function: g(x) = sin(x) + x^2"""
    return np.sin(x) + x ** 2


def make_data(n_train=200, n_test=100, seed=0):
    """Training pairs and (separate) test pairs, uniformly random in [X_MIN, X_MAX]."""
    rng = np.random.default_rng(seed)
    x_tr = np.sort(rng.uniform(X_MIN, X_MAX, n_train))
    x_te = np.sort(rng.uniform(X_MIN, X_MAX, n_test))
    return x_tr, g(x_tr), x_te, g(x_te)


# ------------------------------------------------------------ fuzzy system
def memberships(x, xc, sigma):
    """z[p, l] = exp(-((x_p - xc_l)/sigma_l)^2)"""
    return np.exp(-((x[:, None] - xc[None, :]) / sigma[None, :]) ** 2)


def fuzzy_output(x, ybar, xc, sigma):
    """f(x) = sum(ybar_l z_l) / sum(z_l)"""
    z = memberships(x, xc, sigma)
    b = np.maximum(z.sum(axis=1), 1e-12)
    a = z @ ybar
    return a / b, z, b


def gradients(x, y, ybar, xc, sigma):
    """Batch (offline) gradients of J = (1/2N) * sum (f(x_p)-y_p)^2"""
    f, z, b = fuzzy_output(x, ybar, xc, sigma)
    e = f - y
    common = (e / b)[:, None] * z                      # e * z_l / b
    diff = x[:, None] - xc[None, :]
    k = common * (ybar[None, :] - f[:, None])          # e * z_l * (ybar_l - f) / b
    g_y = common.mean(axis=0)
    g_x = (k * 2 * diff / sigma[None, :] ** 2).mean(axis=0)
    g_s = (k * 2 * diff ** 2 / sigma[None, :] ** 3).mean(axis=0)
    return g_y, g_x, g_s, 0.5 * np.mean(e ** 2)


# --------------------------------------------------------- initialisation
def init_params(kind, m=M_RULES, seed=0):
    """Three different initial conditions."""
    rng = np.random.default_rng(seed)
    centers = np.linspace(X_MIN, X_MAX, m)
    if kind == 1:      # IC-1: uniform centers, ybar = 0, sigma = 0.8
        return np.zeros(m), centers.copy(), np.full(m, 0.8)
    if kind == 2:      # IC-2: uniform centers, random ybar, sigma = 0.5
        return rng.uniform(0, 4, m), centers.copy(), np.full(m, 0.5)
    if kind == 3:      # IC-3: random centers, random ybar, random sigma
        return (rng.uniform(0, 4, m),
                np.sort(rng.uniform(X_MIN, X_MAX, m)),
                rng.uniform(0.3, 1.2, m))
    raise ValueError("kind must be 1, 2 or 3")


# --------------------------------------------------------------- training
def train(x_tr, y_tr, params, alpha, epochs=3000, x_te=None, y_te=None):
    """Offline (batch) gradient descent. Returns final params + histories."""
    ybar, xc, sigma = [p.copy() for p in params]
    hist = {"train": [], "test": [], "snap": {}}
    snap_epochs = {0, epochs // 10, epochs // 2, epochs}
    for k in range(epochs + 1):
        g_y, g_x, g_s, J = gradients(x_tr, y_tr, ybar, xc, sigma)
        hist["train"].append(J)
        if x_te is not None:
            f_te, _, _ = fuzzy_output(x_te, ybar, xc, sigma)
            hist["test"].append(0.5 * np.mean((f_te - y_te) ** 2))
        if k in snap_epochs:
            hist["snap"][k] = (ybar.copy(), xc.copy(), sigma.copy())
        if k == epochs:
            break
        ybar -= alpha * g_y
        xc -= alpha * g_x
        sigma = np.maximum(sigma - alpha * g_s, SIGMA_MIN)
    return (ybar, xc, sigma), hist


def metrics(x, y, params):
    f, _, _ = fuzzy_output(x, *params)
    e = f - y
    return {"MSE": np.mean(e ** 2), "RMSE": np.sqrt(np.mean(e ** 2)),
            "MaxAbsErr": np.max(np.abs(e))}
