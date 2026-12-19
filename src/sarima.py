"""SARIMA order selection by AIC, plus simple benchmark forecasts."""
import itertools
import warnings

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX


def grid_search(y, s=12, p=range(3), d=(0, 1), q=range(3), P=range(2), D=(1,), Q=range(2)):
    """Fit every SARIMA(p,d,q)(P,D,Q)_s in the grid; return a table sorted by AIC."""
    rows = []
    for order in itertools.product(p, d, q, P, D, Q):
        (pp, dd, qq, PP, DD, QQ) = order
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                r = SARIMAX(y, order=(pp, dd, qq), seasonal_order=(PP, DD, QQ, s),
                            trend="c" if dd + DD == 1 else "n").fit(disp=False)
            except Exception:
                continue
        rows.append({"order": f"({pp},{dd},{qq})({PP},{DD},{QQ})12", "p": pp, "d": dd, "q": qq,
                     "P": PP, "D": DD, "Q": QQ, "aic": r.aic, "bic": r.bic, "loglik": r.llf,
                     "converged": bool(r.mle_retvals.get("converged", True))})
    return pd.DataFrame(rows).sort_values("aic").reset_index(drop=True)


def fit_order(y, row, s=12):
    dd, DD = int(row["d"]), int(row["D"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SARIMAX(y, order=(int(row["p"]), dd, int(row["q"])),
                       seasonal_order=(int(row["P"]), DD, int(row["Q"]), s),
                       trend="c" if dd + DD == 1 else "n").fit(disp=False)


def ljung_box(resid, lags=(12, 24)):
    return acorr_ljungbox(resid, lags=list(lags), return_df=True)


def seasonal_naive(train, horizon, s=12):
    """Each month repeats the same month of the last observed year."""
    last = np.asarray(train)[-s:]
    return np.resize(last, horizon)


def climatology(train, horizon, s=12):
    """Each month is forecast as its average over the training years."""
    train = np.asarray(train)
    means = np.array([train[i::s].mean() for i in range(s)])
    start = len(train) % s
    return np.array([means[(start + h) % s] for h in range(horizon)])


def scores(actual, pred):
    e = np.asarray(actual) - np.asarray(pred)
    return {"rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e)))}


def interval_coverage(actual, lower, upper):
    a = np.asarray(actual)
    return float(np.mean((a >= lower) & (a <= upper)))
