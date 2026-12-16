"""
gf_core.py  -  shared tools for Part C (Box-Jenkins gas furnace).
Fuzzy system: singleton fuzzifier, product inference, Gaussian MFs, centre-average defuzzifier
    f(x) = sum_l theta_l z_l(x) / sum_m z_m(x),   z_l(x) = exp(-sum_i ((x_i-c_il)/s_il)^2)
Regressor vector (NARX model):  x(k) = [ y(k-1), u(k-4) ]  ->  y(k) = f(x(k))
"""
import os, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "gas-furnace.csv")

Y_LAG, U_LAG = 1, 4          # regressors y(k-1), u(k-4)
TRAIN_FRAC = 0.70            # chronological split
M_RULES = 6                  # number of fuzzy rules
SIGMA_FACTOR = 1.0           # initial width = factor * distance to nearest centre
P0_VALUE = 1e3              # RLS initial covariance P(0) = p0 * I
SEED = 0

COL = {"gd": "#1f77b4", "rls": "#d62728", "data": "0.15", "lin": "#2ca02c", "u": "#ff7f0e"}


def rule_colors(m):
    import matplotlib.pyplot as plt
    return plt.cm.turbo(np.linspace(0.05, 0.95, m))


# ------------------------------------------------------------------ data
def load_data():
    df = pd.read_csv(CSV, skipinitialspace=True)
    return df["InputGasRate"].to_numpy(float), df["CO2"].to_numpy(float)


def make_regressors(u, y, y_lag=Y_LAG, u_lag=U_LAG):
    L = max(y_lag, u_lag)
    k = np.arange(L, len(y))
    X = np.column_stack([y[k - y_lag], u[k - u_lag]])
    return X, y[k], k            # k = 0-based sample index of the target


def prepare(frac=TRAIN_FRAC):
    """Returns dict with raw and min-max-normalised train/test sets (statistics from TRAIN only)."""
    u, y = load_data()
    X, t, k = make_regressors(u, y)
    n = int(round(frac * len(t)))
    xmin, xmax = X[:n].min(0), X[:n].max(0)
    tmin, tmax = t[:n].min(), t[:n].max()
    Xn = (X - xmin) / (xmax - xmin)
    tn = (t - tmin) / (tmax - tmin)
    return dict(u=u, y=y, X=X, t=t, k=k, n=n, Xn=Xn, tn=tn, xmin=xmin, xmax=xmax,
                tmin=tmin, tmax=tmax, rng=tmax - tmin)


# ------------------------------------------------------------------ fuzzy model
def kmeans_init(Xtr, m=M_RULES, factor=SIGMA_FACTOR, seed=SEED):
    from sklearn.cluster import KMeans
    C = KMeans(m, n_init=10, random_state=seed).fit(Xtr).cluster_centers_
    d = np.sqrt(((C[:, None] - C[None]) ** 2).sum(2))
    np.fill_diagonal(d, np.inf)
    s = factor * d.min(1)
    return C, np.repeat(s[:, None], C.shape[1], 1)


def z_matrix(X, C, S):
    """X: (N,n)  C,S: (M,n)  ->  (N,M) rule firing strengths."""
    return np.exp(-(((X[:, None, :] - C[None]) / S[None]) ** 2).sum(2))


def basis(X, C, S):
    z = z_matrix(X, C, S)
    return z / np.maximum(z.sum(1, keepdims=True), 1e-300)


def predict(X, theta, C, S):
    return basis(X, C, S) @ theta


# ------------------------------------------------------------------ offline: batch gradient descent
def gd_train(X, t, theta0, C0, S0, lr, epochs, Xv=None, tv=None):
    """Plain batch GD on J = 1/(2N) sum e^2, updating theta, c and sigma.  Returns params and history."""
    th, C, S = theta0.copy(), C0.copy(), S0.copy()
    N = len(t)
    hist = {"J": [], "Jv": []}
    for ep in range(epochs):
        z = z_matrix(X, C, S)
        s = np.maximum(z.sum(1, keepdims=True), 1e-300)
        b = z / s
        f = b @ th
        e = f - t
        hist["J"].append(0.5 * np.mean(e ** 2))
        if Xv is not None:
            hist["Jv"].append(0.5 * np.mean((predict(Xv, th, C, S) - tv) ** 2))
        w = (e[:, None] * b) * (th[None, :] - f[:, None])          # (N,M)  e*b_l*(theta_l-f)
        D = X[:, None, :] - C[None]                                 # (N,M,n)
        gC = (w[:, :, None] * 2 * D / S[None] ** 2).sum(0) / N
        gS = (w[:, :, None] * 2 * D ** 2 / S[None] ** 3).sum(0) / N
        gT = (e[:, None] * b).sum(0) / N
        th -= lr * gT
        C -= lr * gC
        S = np.maximum(S - lr * gS, 1e-3)
    hist["J"] = np.array(hist["J"]); hist["Jv"] = np.array(hist["Jv"])
    return th, C, S, hist


# ------------------------------------------------------------------ online: recursive least squares
def rls(B, t, p0=P0_VALUE, theta0=None):
    """Standard RLS (lambda=1).  B: (N,M) fuzzy basis rows.  Returns theta history, P trace, a-priori errors."""
    N, m = B.shape
    th = np.zeros(m) if theta0 is None else theta0.copy()
    P = p0 * np.eye(m)
    TH = np.zeros((N, m)); trP = np.zeros(N); err = np.zeros(N); pred = np.zeros(N)
    for i in range(N):
        b = B[i]
        pred[i] = b @ th                       # a-priori (one-step-ahead) prediction
        err[i] = t[i] - pred[i]
        Pb = P @ b
        K = Pb / (1.0 + b @ Pb)
        th = th + K * err[i]
        P = P - np.outer(K, Pb)
        P = 0.5 * (P + P.T)
        TH[i] = th; trP[i] = np.trace(P)
    return dict(theta=th, P=P, TH=TH, trP=trP, err=err, pred=pred)


# ------------------------------------------------------------------ metrics (original CO2 units)
def metrics(y_true, y_pred):
    e = y_pred - y_true
    rmse = np.sqrt(np.mean(e ** 2))
    mae = np.mean(np.abs(e))
    ss = np.sum((y_true - y_true.mean()) ** 2)
    r2 = 1 - np.sum(e ** 2) / ss
    return dict(MSE=np.mean(e ** 2), RMSE=rmse, MAE=mae, R2=r2)


def to_orig(tn, d):
    return tn * d["rng"] + d["tmin"]


def timer():
    return time.perf_counter()
