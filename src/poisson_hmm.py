"""Poisson hidden Markov model, written from scratch with NumPy and SciPy.

Follows Zucchini, MacDonald & Langrock, *Hidden Markov Models for Time Series* (2nd ed., 2016):
- the chain starts in its stationary distribution;
- the likelihood is computed with the scaled forward algorithm (no underflow on long series);
- parameters are estimated by direct numerical maximization (L-BFGS-B) over "working"
  parameters: log state means, and transition rows through a softmax with the diagonal as reference;
- several random starts guard against local maxima.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp
from scipy.stats import norm, poisson


@dataclass
class PoissonHMM:
    lambdas: np.ndarray      # (m,) state means, sorted ascending
    gamma: np.ndarray        # (m, m) transition matrix, rows sum to 1
    delta: np.ndarray        # (m,) stationary distribution
    loglik: float
    n_obs: int

    @property
    def m(self):
        return len(self.lambdas)

    @property
    def n_params(self):
        return self.m + self.m * (self.m - 1)

    @property
    def aic(self):
        return -2 * self.loglik + 2 * self.n_params

    @property
    def bic(self):
        return -2 * self.loglik + np.log(self.n_obs) * self.n_params

    @property
    def expected_durations(self):
        """Mean number of consecutive months spent in each state: 1 / (1 - gamma_ii)."""
        return 1.0 / (1.0 - np.diag(self.gamma))


# ------------------------------------------------------------------ parameter transforms
def stationary(gamma):
    m = gamma.shape[0]
    a = np.vstack([(np.eye(m) - gamma).T, np.ones(m)])
    b = np.append(np.zeros(m), 1.0)
    return np.linalg.lstsq(a, b, rcond=None)[0]


def _pack(lambdas, gamma):
    m = len(lambdas)
    off = ~np.eye(m, dtype=bool)
    tau = np.log(gamma[off] / np.repeat(np.diag(gamma), m - 1))
    return np.concatenate([np.log(lambdas), tau])


def _unpack(theta, m):
    lambdas = np.exp(theta[:m])
    g = np.eye(m)
    g[~np.eye(m, dtype=bool)] = np.exp(theta[m:])
    return lambdas, g / g.sum(1, keepdims=True)


# ------------------------------------------------------------------ likelihood
def _log_probs(x, lambdas):
    """log P(X_t = x_t | state i), shape (T, m)."""
    x = np.asarray(x)[:, None]
    return x * np.log(lambdas)[None, :] - lambdas[None, :] - gammaln(x + 1)


def forward_loglik(x, lambdas, gamma, delta=None):
    """Scaled forward algorithm. Returns the log-likelihood."""
    delta = stationary(gamma) if delta is None else delta
    logp = _log_probs(x, lambdas)
    phi = delta * np.exp(logp[0] - logp[0].max())
    ll = logp[0].max() + np.log(phi.sum())
    phi /= phi.sum()
    for t in range(1, len(x)):
        c = logp[t].max()
        v = (phi @ gamma) * np.exp(logp[t] - c)
        s = v.sum()
        ll += c + np.log(s)
        phi = v / s
    return float(ll)


def fit(x, m, n_starts=20, seed=0):
    """Maximum-likelihood fit of an m-state Poisson HMM from several random starts."""
    x = np.asarray(x)
    rng = np.random.default_rng(seed)
    best = None
    for s in range(n_starts):
        if s == 0:   # deterministic start: means spread over the data quantiles, sticky chain
            lam0 = np.quantile(x, np.linspace(0.1, 0.9, m)) + 0.5
        else:
            lam0 = np.sort(rng.uniform(0.1, x.max(), m))
        g0 = np.full((m, m), 0.1 / max(m - 1, 1)) + np.eye(m) * (0.9 - 0.1 / max(m - 1, 1))
        if m == 1:
            g0 = np.ones((1, 1))
        theta0 = _pack(lam0, g0) if m > 1 else np.log(lam0)

        def nll(theta):
            lam, g = _unpack(theta, m)
            v = -forward_loglik(x, lam, g)
            return v if np.isfinite(v) else 1e10

        # Box bounds on the working parameters keep the optimizer away from degenerate chains
        bounds = [(-8, 4)] * m + [(-15, 15)] * (m * (m - 1))
        theta0 = np.clip(theta0, [b[0] for b in bounds], [b[1] for b in bounds])
        res = minimize(nll, theta0, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 5000})
        if best is None or res.fun < best.fun:
            best = res
    lam, g = _unpack(best.x, m)
    order = np.argsort(lam)                      # label states from low to high mean
    lam, g = lam[order], g[np.ix_(order, order)]
    return PoissonHMM(lam, g, stationary(g), -float(best.fun), len(x))


# ------------------------------------------------------------------ decoding and diagnostics
def _log_forward_backward(x, model):
    logp = _log_probs(x, model.lambdas)
    lg = np.log(model.gamma)
    T, m = logp.shape
    la, lb = np.zeros((T, m)), np.zeros((T, m))
    la[0] = np.log(model.delta) + logp[0]
    for t in range(1, T):
        la[t] = logsumexp(la[t - 1][:, None] + lg, axis=0) + logp[t]
    for t in range(T - 2, -1, -1):
        lb[t] = logsumexp(lg + (logp[t + 1] + lb[t + 1])[None, :], axis=1)
    return la, lb


def state_probabilities(x, model):
    """P(state_t = i | all data): local decoding."""
    la, lb = _log_forward_backward(x, model)
    lp = la + lb
    return np.exp(lp - logsumexp(lp, axis=1, keepdims=True))


def viterbi(x, model):
    """Most likely state sequence: global decoding."""
    logp = _log_probs(x, model.lambdas)
    lg = np.log(model.gamma)
    T, m = logp.shape
    xi = np.zeros((T, m))
    back = np.zeros((T, m), int)
    xi[0] = np.log(model.delta) + logp[0]
    for t in range(1, T):
        s = xi[t - 1][:, None] + lg
        back[t] = s.argmax(0)
        xi[t] = s.max(0) + logp[t]
    path = np.zeros(T, int)
    path[-1] = xi[-1].argmax()
    for t in range(T - 2, -1, -1):
        path[t] = back[t + 1, path[t + 1]]
    return path


def pseudo_residuals(x, model):
    """Ordinary mid-pseudo-residuals (normal under a correct model), from one-step-ahead forecasts."""
    x = np.asarray(x)
    la, _ = _log_forward_backward(x, model)
    res = np.zeros(len(x))
    for t in range(len(x)):
        if t == 0:
            w = model.delta
        else:
            w = np.exp(la[t - 1] - logsumexp(la[t - 1])) @ model.gamma
        lo = (w * poisson.cdf(x[t] - 1, model.lambdas)).sum()
        hi = (w * poisson.cdf(x[t], model.lambdas)).sum()
        res[t] = norm.ppf(np.clip((lo + hi) / 2, 1e-12, 1 - 1e-12))
    return res


def forecast_distribution(x, model, horizon, max_count=15):
    """P(X_{T+h} = k) for h = 1..horizon and k = 0..max_count."""
    la, _ = _log_forward_backward(x, model)
    w = np.exp(la[-1] - logsumexp(la[-1]))
    k = np.arange(max_count + 1)
    out = []
    for _ in range(horizon):
        w = w @ model.gamma
        out.append((w[:, None] * poisson.pmf(k[None, :], model.lambdas[:, None])).sum(0))
    return np.array(out)


def simulate(model, T, seed=0):
    rng = np.random.default_rng(seed)
    s = np.zeros(T, int)
    s[0] = rng.choice(model.m, p=model.delta)
    for t in range(1, T):
        s[t] = rng.choice(model.m, p=model.gamma[s[t - 1]])
    return rng.poisson(model.lambdas[s]), s
