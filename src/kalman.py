"""Kalman filter and smoother for a basic structural time-series model, written from scratch.

Model (Harvey, 1989), monthly data with period s = 12:

    y_t     = mu_t + gamma_t + eps_t,                      eps_t   ~ N(0, s2_eps)
    mu_t+1  = mu_t + eta_t,                                eta_t   ~ N(0, s2_level)    (local level)
    gamma_t+1 = -(gamma_t + ... + gamma_t-s+2) + omega_t,  omega_t ~ N(0, s2_seas)     (dummy seasonal)

State vector a_t = (mu_t, gamma_t, gamma_t-1, ..., gamma_t-s+2), dimension s. The three variances are
estimated by maximizing the prediction-error-decomposition likelihood. The first s observations are
treated as a diffuse burn-in (a very large initial state variance) and excluded from the likelihood.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


def system_matrices(s=12):
    k = s  # 1 level + (s - 1) seasonal states
    T = np.zeros((k, k))
    T[0, 0] = 1.0
    T[1, 1:] = -1.0
    T[2:, 1:-1] = np.eye(s - 2)
    Z = np.zeros(k)
    Z[0] = Z[1] = 1.0
    R = np.zeros((k, 2))
    R[0, 0] = 1.0
    R[1, 1] = 1.0
    return T, Z, R


@dataclass
class FilterOutput:
    a_pred: np.ndarray      # predicted states a_{t|t-1}
    P_pred: np.ndarray
    a_filt: np.ndarray      # filtered states a_{t|t}
    P_filt: np.ndarray
    v: np.ndarray           # one-step prediction errors
    F: np.ndarray           # their variances
    loglik: float


def kalman_filter(y, s2_eps, s2_level, s2_seas, s=12, burn=None, kappa=1e7):
    T, Z, R = system_matrices(s)
    Q = np.diag([s2_level, s2_seas])
    RQR = R @ Q @ R.T
    k = T.shape[0]
    n = len(y)
    burn = s if burn is None else burn
    a = np.zeros(k)
    P = np.eye(k) * kappa
    out = {key: [] for key in ["a_pred", "P_pred", "a_filt", "P_filt", "v", "F"]}
    ll = 0.0
    for t in range(n):
        out["a_pred"].append(a.copy())
        out["P_pred"].append(P.copy())
        if np.isnan(y[t]):            # missing value: skip the update step
            a_f, P_f, v, F = a, P, np.nan, np.nan
        else:
            v = y[t] - Z @ a
            F = Z @ P @ Z + s2_eps
            K = P @ Z / F
            a_f = a + K * v
            P_f = P - np.outer(K, Z @ P)
            if t >= burn:
                ll += -0.5 * (np.log(2 * np.pi) + np.log(F) + v * v / F)
        out["a_filt"].append(a_f)
        out["P_filt"].append(P_f)
        out["v"].append(v)
        out["F"].append(F)
        a = T @ a_f
        P = T @ P_f @ T.T + RQR
    return FilterOutput(**{k_: np.array(v_) for k_, v_ in out.items()}, loglik=float(ll))


def rts_smoother(fo: FilterOutput, s=12):
    """Rauch-Tung-Striebel fixed-interval smoother: E[state_t | all observations]."""
    T, _, _ = system_matrices(s)
    n = len(fo.v)
    a_s = fo.a_filt.copy()
    P_s = fo.P_filt.copy()
    for t in range(n - 2, -1, -1):
        J = fo.P_filt[t] @ T.T @ np.linalg.pinv(fo.P_pred[t + 1])
        a_s[t] = fo.a_filt[t] + J @ (a_s[t + 1] - fo.a_pred[t + 1])
        P_s[t] = fo.P_filt[t] + J @ (P_s[t + 1] - fo.P_pred[t + 1]) @ J.T
    return a_s, P_s


def fit(y, s=12, seed=0):
    """Maximum-likelihood variances (optimized on the log scale from several starts)."""
    y = np.asarray(y, float)
    rng = np.random.default_rng(seed)
    v0 = np.nanvar(np.diff(y))
    best = None
    for start in [np.log([v0, v0 / 10, v0 / 100])] + [np.log(v0) + rng.normal(0, 2, 3) for _ in range(5)]:
        res = minimize(lambda th: -kalman_filter(y, *np.exp(th), s=s).loglik, start,
                       method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-8})
        if best is None or res.fun < best.fun:
            best = res
    s2 = np.exp(best.x)
    return {"s2_eps": s2[0], "s2_level": s2[1], "s2_seas": s2[2], "loglik": -best.fun}


def forecast(y, params, horizon, s=12):
    """h-step forecasts and their standard errors from the end of the sample."""
    T, Z, R = system_matrices(s)
    RQR = R @ np.diag([params["s2_level"], params["s2_seas"]]) @ R.T
    fo = kalman_filter(np.asarray(y, float), params["s2_eps"], params["s2_level"], params["s2_seas"], s=s)
    a = T @ fo.a_filt[-1]
    P = T @ fo.P_filt[-1] @ T.T + RQR
    mean, se = [], []
    for _ in range(horizon):
        mean.append(Z @ a)
        se.append(np.sqrt(Z @ P @ Z + params["s2_eps"]))
        a = T @ a
        P = T @ P @ T.T + RQR
    return np.array(mean), np.array(se)
