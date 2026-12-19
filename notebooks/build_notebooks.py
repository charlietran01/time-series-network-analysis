"""Writes the three analysis notebooks. Run from the repository root:

    python notebooks/build_notebooks.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
"""
import nbformat as nbf

SETUP = """
import sys, warnings, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from src.style import apply_style, BLUE, ORANGE, AQUA, GREY, TEXT2, SERIES
apply_style()
FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
"""


def notebook(cells, path):
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(c[3:].strip()) if c.startswith("md:") else
                nbf.v4.new_code_cell(c.strip()) for c in cells]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, path)


# =============================================================================== 1. Polio HMM
notebook([
"""md:
# 1. Regime switching in U.S. polio cases: a Poisson hidden Markov model from scratch

Monthly counts of reported poliomyelitis cases in the United States, January 1970 to December 1983
(Zeger, 1988; distributed in the R package `gamlss.data`). Counts are small, and outbreaks cluster in
time. A **Poisson hidden Markov model** explains both: an unobserved Markov chain switches between a
few "regimes", and each month's count is Poisson with the mean of the current regime.

Everything here (likelihood, fitting, decoding, residuals, forecasts) is implemented in
[`src/poisson_hmm.py`](../src/poisson_hmm.py) with NumPy and SciPy, following Zucchini, MacDonald &
Langrock (2016).""",
SETUP,
"""
from src import poisson_hmm as H
d = pd.read_csv(ROOT / "data/us_polio_monthly_1970_1983.csv")
d["date"] = pd.to_datetime(dict(year=d.year, month=d.month, day=1))
x = d.cases.to_numpy()
print(f"{len(x)} months, mean {x.mean():.2f}, variance {x.var(ddof=1):.2f}, "
      f"zeros {np.mean(x == 0):.0%}, max {x.max()}")
""",
"""md:
The variance is 2.6 times the mean, and 38% of months have no cases. A single Poisson distribution
(variance = mean) cannot produce that, which is the first hint of a mixture of regimes.""",
"""
fig, ax = plt.subplots(figsize=(10, 3.2))
ax.bar(d.date, x, width=25, color=BLUE)
ax.set_ylabel("Reported cases"); ax.set_title("U.S. polio cases per month, 1970-1983")
fig.savefig(FIG / "polio_series.png"); plt.show()
""",
"""md:
## Does the estimator work? Parameter recovery on simulated data

Before trusting the fit on real data, simulate 2,000 months from a known 2-state model and check that
the code recovers the parameters.""",
"""
true = H.PoissonHMM(np.array([0.5, 4.0]), np.array([[0.95, 0.05], [0.20, 0.80]]),
                    H.stationary(np.array([[0.95, 0.05], [0.20, 0.80]])), 0.0, 0)
xs, _ = H.simulate(true, 2000, seed=1)
est = H.fit(xs, 2, n_starts=5)
print("true means     ", true.lambdas, "  estimated", est.lambdas.round(3))
print("true Gamma\\n", true.gamma, "\\nestimated Gamma\\n", est.gamma.round(3))
""",
"""md:
## Choosing the number of states

Fit 1 to 4 states, each from 20 random starts. A 1-state HMM is just an i.i.d. Poisson. For context
I also fit two models that do not switch regimes: Poisson and negative binomial regressions with a
linear time trend and annual harmonics (the approach of Zeger, 1988).""",
"""
fits = {m: H.fit(x, m, n_starts=20, seed=0) for m in range(1, 5)}
rows = [{"model": f"Poisson HMM, {m} state{'s' if m > 1 else ''}", "parameters": f.n_params,
         "log-likelihood": f.loglik, "AIC": f.aic, "BIC": f.bic} for m, f in fits.items()]

import statsmodels.api as sm
t = np.arange(len(x)) / 12
Xg = sm.add_constant(np.column_stack([t, np.sin(2*np.pi*t), np.cos(2*np.pi*t),
                                      np.sin(4*np.pi*t), np.cos(4*np.pi*t)]))
glm_p = sm.GLM(x, Xg, family=sm.families.Poisson()).fit()
nb = sm.NegativeBinomial(x, Xg).fit(disp=False)
for name, r, k in [("Poisson regression (trend + seasonality)", glm_p, Xg.shape[1]),
                   ("Negative binomial regression (trend + seasonality)", nb, Xg.shape[1] + 1)]:
    ll = r.llf
    rows.append({"model": name, "parameters": k, "log-likelihood": ll,
                 "AIC": -2*ll + 2*k, "BIC": -2*ll + np.log(len(x))*k})
sel = pd.DataFrame(rows)
sel.to_csv(RES / "polio_model_selection.csv", index=False)
sel.round(2)
""",
"""
for m in (2, 3):
    f = fits[m]
    print(f"--- {m}-state model ---")
    print("state means      ", f.lambdas.round(2))
    print("stationary dist. ", f.delta.round(3))
    print("expected duration", f.expected_durations.round(1), "months")
    print("transition matrix\\n", f.gamma.round(3))
json.dump({str(m): {"lambdas": f.lambdas.tolist(), "gamma": f.gamma.tolist(), "delta": f.delta.tolist(),
                    "loglik": f.loglik, "aic": f.aic, "bic": f.bic} for m, f in fits.items()},
          open(RES / "polio_hmm_fits.json", "w"), indent=2)
""",
"""md:
**Reading the table.** Allowing regimes helps enormously: going from one state to two lowers AIC by
about 74 points. Among the HMMs, AIC prefers three states by a small margin (about 1.8 points), while
BIC, which penalizes the five extra parameters more heavily, clearly prefers two.

The regressions are a useful check. The Poisson regression with a trend and seasonality is far worse
than the HMMs, but the **negative binomial** version has the lowest AIC overall (521.7), while the
2-state HMM has the lowest BIC (540.9). The two models explain the extra variance differently: the
negative binomial adds unstructured noise around a declining trend, while the HMM explains it as
persistent quiet and outbreak periods, which also accounts for the month-to-month dependence without
any trend term. On this short series the data cannot clearly separate the two stories.

The 2-state model is a quiet regime (about 0.8 cases a month, lasting about 15 months on average)
and an outbreak regime (about 4.2 cases a month, lasting about 3 months). The 3-state model splits
outbreaks into a moderate regime (about 2.4 cases a month) and a short, intense one (about 8.3). I use
the 3-state model for decoding below because it separates the rare spikes.""",
"""md:
## Decoding: when was the outbreak regime active?""",
"""
m3 = fits[3]
probs = H.state_probabilities(x, m3)
path = H.viterbi(x, m3)
fig, axes = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True, gridspec_kw={"height_ratios": [2, 1.2]})
colors = [SERIES[0], SERIES[1], SERIES[2]]
names = [f"state {i+1}: mean {l:.1f}" for i, l in enumerate(m3.lambdas)]
axes[0].bar(d.date, x, width=25, color=[colors[s] for s in path])
axes[0].step(d.date, m3.lambdas[path], where="mid", color="#191919", lw=1, label="Viterbi state mean")
from matplotlib.patches import Patch
handles = [axes[0].get_lines()[0]] + [Patch(color=c, label=n) for c, n in zip(colors, names)]
axes[0].legend(handles=handles, fontsize=8, ncol=4, loc="upper right"); axes[0].set_ylabel("Cases")
axes[0].set_title("Polio counts colored by the most likely regime (3-state HMM)")
axes[1].stackplot(d.date, probs.T, colors=colors, alpha=0.9)
axes[1].set_ylabel("P(state | data)"); axes[1].set_ylim(0, 1)
fig.savefig(FIG / "polio_decoding.png"); plt.show()

share = pd.Series(path).value_counts(normalize=True).sort_index()
print("share of months in each state (Viterbi):", share.round(3).to_dict())
d["state"] = path + 1
print(d.groupby(d.year // 5 * 5).state.apply(lambda s: (s > 1).mean()).rename("share of months not quiet").round(2))
""",
"""md:
The quiet regime covers 77% of months. Outbreak regimes were common in the 1970s (28-32% of months)
and almost disappear after 1980 (4%), matching the decline of polio in the United States.""",
"""md:
## Model checking: pseudo-residuals

If the model is right, the one-step-ahead mid-pseudo-residuals are standard normal and uncorrelated.""",
"""
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
diag = []
for ax, m in zip(axes[:2], (1, 3)):
    r = H.pseudo_residuals(x, fits[m])
    (osm, osr), _ = stats.probplot(r)
    ax.scatter(osm, osr, s=10, color=BLUE)
    ax.plot([-3, 3], [-3, 3], color=TEXT2, lw=1)
    ax.set_title(f"Normal Q-Q, {m}-state"); ax.set_xlabel("Theoretical"); ax.set_ylabel("Pseudo-residual")
    lb = acorr_ljungbox(r, lags=[12], return_df=True).iloc[0]
    diag.append({"model": f"{m}-state", "shapiro_p": stats.shapiro(r).pvalue,
                 "ljung_box_12_p": lb.lb_pvalue})
r3 = H.pseudo_residuals(x, fits[3])
lags = np.arange(1, 25)
acf = [np.corrcoef(r3[:-k], r3[k:])[0, 1] for k in lags]
axes[2].bar(lags, acf, color=BLUE, width=0.6)
axes[2].axhline(1.96 / np.sqrt(len(x)), color=TEXT2, ls="--", lw=1)
axes[2].axhline(-1.96 / np.sqrt(len(x)), color=TEXT2, ls="--", lw=1)
axes[2].set_title("Residual ACF, 3-state"); axes[2].set_xlabel("Lag (months)")
fig.tight_layout(); fig.savefig(FIG / "polio_residuals.png"); plt.show()
pd.DataFrame(diag).round(3)
""",
"""md:
The single Poisson leaves strongly autocorrelated residuals (Ljung-Box p = 0.001). For the 3-state
HMM the autocorrelation is gone (p = 0.21), so the regimes capture the clustering of outbreaks. The
residuals are still not exactly normal (Shapiro-Wilk p < 0.001), which is partly unavoidable with
such small counts: every zero-count month maps to a narrow band of residual values. The Q-Q plot is
much closer to the line than the single Poisson's.

## Forecasting

The forecast distribution for the next year mixes the regime means, weighted by how likely each
regime is h months ahead. It converges to the stationary mixture as h grows.""",
"""
fd = H.forecast_distribution(x, m3, horizon=12, max_count=12)
k = np.arange(fd.shape[1])
fig, ax = plt.subplots(figsize=(8, 3.4))
for h, c in zip([1, 3, 12], [SERIES[0], SERIES[1], SERIES[2]]):
    ax.plot(k, fd[h - 1], marker="o", ms=5, lw=2, color=c, label=f"{h} month{'s' if h > 1 else ''} ahead")
ax.set_xlabel("Cases in the month"); ax.set_ylabel("Probability")
ax.set_title("Forecast distribution from January 1984 (3-state HMM)"); ax.legend(fontsize=8)
fig.savefig(FIG / "polio_forecast.png"); plt.show()
print("P(at least one case):", {h: round(1 - fd[h - 1][0], 3) for h in (1, 3, 12)})
print("forecast mean:", {h: round((k * fd[h - 1]).sum(), 2) for h in (1, 3, 12)})
""",
], "notebooks/01_polio_poisson_hmm.ipynb")


# =============================================================================== 2. SARIMA + Kalman
notebook([
"""md:
# 2. Forecasting monthly temperature: SARIMA vs. a hand-coded Kalman filter

Average monthly air temperature at Nottingham Castle, 1920-1939, in °F (Anderson, 1976; R's
`datasets::nottem`). The series is dominated by a stable annual cycle, so the question is how much a
time-series model adds over simple seasonal baselines.

* **Training:** 1920-1936 (204 months). **Test:** 1937-1939 (36 months), forecast in one shot.
* **SARIMA** orders are chosen by AIC over a grid of 72 models with statsmodels.
* **Structural model:** a local level plus a dummy seasonal, estimated with a Kalman filter written
  from scratch in [`src/kalman.py`](../src/kalman.py) and checked against statsmodels.""",
SETUP,
"""
from src import kalman as K, sarima as SA
d = pd.read_csv(ROOT / "data/nottingham_monthly_temp_1920_1939.csv")
d["date"] = pd.to_datetime(dict(year=d.year, month=d.month, day=1))
y = d.temp_f.to_numpy()
n_train = 204
train, test = y[:n_train], y[n_train:]
dates_test = d.date[n_train:]
fig, ax = plt.subplots(figsize=(10, 3.2))
ax.plot(d.date[:n_train], train, color=BLUE, lw=1.5, label="Training (1920-1936)")
ax.plot(dates_test, test, color=ORANGE, lw=1.5, label="Test (1937-1939)")
ax.set_ylabel("°F"); ax.set_title("Nottingham monthly mean temperature"); ax.legend(fontsize=8, ncol=2)
fig.savefig(FIG / "temp_series.png"); plt.show()
""",
"""md:
## SARIMA order selection""",
"""
grid = SA.grid_search(train)
grid.to_csv(RES / "sarima_grid.csv", index=False)
print(f"{len(grid)} models fitted")
grid.head(8).round(2)
""",
"""
best = grid.iloc[0]
sar = SA.fit_order(train, best)
print(sar.summary().tables[1])
lb = SA.ljung_box(sar.resid[13:])
print("Ljung-Box on residuals:\\n", lb.round(3))
""",
"""md:
## Structural model with a hand-coded Kalman filter

First, a correctness check: the hand-coded filter's maximum-likelihood variances and log-likelihood
should match statsmodels' `UnobservedComponents` with the same model.""",
"""
import statsmodels.api as sm
kp = K.fit(train)
ref = sm.tsa.UnobservedComponents(train, level="local level", seasonal=12,
                                  stochastic_seasonal=True).fit(disp=False)
check = pd.DataFrame({
    "hand-coded": [kp["s2_eps"], kp["s2_level"], kp["s2_seas"], kp["loglik"]],
    "statsmodels": [*ref.params, ref.llf]},
    index=["irregular variance", "level variance", "seasonal variance", "log-likelihood"])
check.to_csv(RES / "kalman_vs_statsmodels.csv")
check
""",
"""md:
The two agree to four decimal places. The estimated seasonal variance is essentially zero: the
annual cycle in Nottingham did not drift over these 17 years, and the level moves only slowly
(level variance 0.026 against an irregular variance of 5.2 °F²).""",
"""
fo = K.kalman_filter(train, kp["s2_eps"], kp["s2_level"], kp["s2_seas"])
a_s, P_s = K.rts_smoother(fo)
fig, axes = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True)
dt = d.date[:n_train]
lev, se = a_s[:, 0], np.sqrt(P_s[:, 0, 0])
axes[0].plot(dt, train, color="#b6d5f8", lw=1, label="Observed")
axes[0].plot(dt[12:], lev[12:], color=BLUE, lw=2, label="Smoothed level")
axes[0].fill_between(dt[12:], (lev - 1.96*se)[12:], (lev + 1.96*se)[12:], color=BLUE, alpha=0.15, lw=0)
axes[0].set_ylabel("°F"); axes[0].legend(fontsize=8, ncol=2); axes[0].set_ylim(30, 70)
axes[0].set_title("Kalman smoother: slowly moving level and a fixed annual cycle")
axes[1].plot(dt[12:], a_s[12:, 1], color=ORANGE, lw=1.5)
axes[1].set_ylabel("Seasonal effect (°F)")
fig.savefig(FIG / "temp_kalman_components.png"); plt.show()
""",
"""md:
## Out-of-sample comparison, 1937-1939""",
"""
h = len(test)
sf = sar.get_forecast(h)
sar_mean, sar_ci = sf.predicted_mean, sf.conf_int(alpha=0.05)
k_mean, k_se = K.forecast(train, kp, h)
preds = {
    f"SARIMA{best.order}": sar_mean,
    "Structural model (Kalman filter)": k_mean,
    "Monthly average of training years": SA.climatology(train, h),
    "Seasonal naive (repeat 1936)": SA.seasonal_naive(train, h),
}
rows = [{"method": k_, **SA.scores(test, v)} for k_, v in preds.items()]
rows[0]["95% interval coverage"] = SA.interval_coverage(test, sar_ci[:, 0], sar_ci[:, 1])
rows[1]["95% interval coverage"] = SA.interval_coverage(test, k_mean - 1.96*k_se, k_mean + 1.96*k_se)
comp = pd.DataFrame(rows)
comp.to_csv(RES / "temperature_forecast_comparison.csv", index=False)
comp.round(3)
""",
"""
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.plot(d.date[n_train-24:n_train], train[-24:], color=GREY, lw=1.5, label="Training data")
ax.plot(dates_test, test, color="#191919", lw=1.5, marker="o", ms=3, label="Actual")
ax.plot(dates_test, sar_mean, color=BLUE, lw=2, label=f"SARIMA{best.order}")
ax.fill_between(dates_test, sar_ci[:, 0], sar_ci[:, 1], color=BLUE, alpha=0.12, lw=0, label="SARIMA 95% interval")
ax.plot(dates_test, k_mean, color=ORANGE, lw=2, ls="--", label="Structural model (Kalman)")
ax.set_ylabel("°F"); ax.set_title("Three-year forecasts against the held-out data")
ax.legend(fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.42))
fig.savefig(FIG / "temp_forecasts.png"); plt.show()
""",
"""md:
**Result.** The structural model forecasts best (RMSE 2.07 °F). The best-AIC SARIMA and the plain
monthly averages are close behind and essentially tied (2.16 and 2.14), and all three are far better
than the seasonal-naive forecast (3.11), because a single year is a noisy template. With a fixed
annual cycle and a level that barely moves, most of what is predictable is the climatology; the
model's gain is small, and the lowest AIC on the training data did not give the best forecast. Both
models' 95% intervals cover 35 of the 36 test months, so their uncertainty is about right.""",
], "notebooks/02_temperature_sarima_kalman.ipynb")


# =============================================================================== 3. Spectral clustering
notebook([
"""md:
# 3. Finding political communities in a blog network with spectral clustering

The network links 192 French political blogs, observed in October 2006 (Kolaczyk & Csárdi, 2014;
R package `sand`, dataset `fblog`). Each blog is labelled with the party it supports. Do the link
communities recovered without labels match the parties?

Methods, implemented in [`src/spectral.py`](../src/spectral.py):

* **Spectral clustering** on the normalized adjacency matrix: leading eigenvectors, row-normalized,
  then k-means.
* **Regularized spectral clustering** (Amini et al., 2013; Qin & Rohe, 2013), which adds tau/n to
  every entry of the adjacency matrix before normalizing (tau = average degree).
* **Louvain modularity maximization** (NetworkX) as a non-spectral benchmark.""",
SETUP,
"""
import networkx as nx
from networkx.algorithms.community import louvain_communities
from src import spectral as S
nodes = pd.read_csv(ROOT / "data/french_blogs_nodes.csv")
edges = pd.read_csv(ROOT / "data/french_blogs_edges.csv").to_numpy()
A = S.adjacency(edges, len(nodes)); deg = A.sum(1)
G = nx.from_numpy_array(A)
party = nodes.party.astype("category"); y = party.cat.codes.to_numpy()
print(f"{len(nodes)} blogs, {int(A.sum()/2)} links, mean degree {deg.mean():.1f} "
      f"(min {deg.min():.0f}, max {deg.max():.0f}), connected: {nx.is_connected(G)}")
print(party.value_counts().to_string())
""",
"""
# Share of each party's links that stay inside the party
within = pd.Series({p: A[np.ix_(y == i, y == i)].sum() / A[y == i].sum()
                    for i, p in enumerate(party.cat.categories)}).sort_values(ascending=False)
within.round(2).rename("share of links within the party")
""",
"""md:
## How many communities? The eigenvalue spectrum""",
"""
ev0, evt = S.eigvals_desc(A), S.eigvals_desc(A, deg.mean())
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.plot(range(1, 16), ev0[:15], marker="o", color=BLUE, lw=2, label="Unregularized")
ax.plot(range(1, 16), evt[:15], marker="o", color=ORANGE, lw=2, label="Regularized (tau = mean degree)")
ax.set_xlabel("Index"); ax.set_ylabel("Eigenvalue of normalized adjacency")
ax.set_title("Leading eigenvalues"); ax.legend(fontsize=8)
fig.savefig(FIG / "blogs_eigenvalues.png"); plt.show()
""",
"""md:
There is no sharp eigengap, which is common in real networks, so I evaluate several k, including
k = 9 (the number of labelled groups).""",
"""
rows = []
for k in (3, 5, 7, 9):
    for tau, name in [(0.0, "Spectral"), (deg.mean(), "Regularized spectral")]:
        lab = S.spectral_clustering(A, k, tau)
        rows.append({"method": name, "k": k, **S.agreement(y, lab),
                     "eigenvector localization (IPR)": S.localization(A, k, tau)})
lv = louvain_communities(G, seed=0)
lab_lv = np.zeros(len(y), int)
for i, c in enumerate(lv):
    lab_lv[list(c)] = i
rows.append({"method": "Louvain", "k": len(lv), **S.agreement(y, lab_lv)})
res = pd.DataFrame(rows)
res.to_csv(RES / "blogs_community_detection.csv", index=False)
res.round(3)
""",
"""md:
Agreement is measured with the adjusted Rand index (ARI, 0 = chance, 1 = identical partitions) and
normalized mutual information (NMI). Spectral clustering recovers much of the party structure
(ARI 0.56 to 0.62 for k = 5 to 9). Louvain does better here (ARI 0.73).

Regularization does not help on this network, and for k of 7 or more it hurts (ARI 0.49 against
0.56-0.62). Every blog has at least two links, so the unregularized eigenvectors are not dominated by
a few peripheral nodes (their localization is already low), and adding tau/n to every entry blurs
the small parties. The next section shows the setting regularization was designed for.""",
"""
k = 7
lab_sc = S.spectral_clustering(A, k, 0.0)
ct = pd.crosstab(party, pd.Series(lab_sc, name="spectral cluster"))
ct
""",
"""md:
The clusters line up with the political map: the liberal blogs, UDF and the Parti Radical de Gauche
each form their own cluster, PCF-LCR joins part of PS on the left, Les Verts joins the rest of PS, and
UMP splits in two. The commentators, who link across parties, are spread over several clusters.""",
"""
pos = nx.spring_layout(G, seed=3, k=0.25, iterations=200)
xy = np.array([pos[i] for i in range(len(y))])
cats = list(party.cat.categories)
palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647", "#8c8c8c"]
order = party.value_counts().index.tolist()
cmap = {p: palette[i] for i, p in enumerate(order)}
fig, axes = plt.subplots(1, 2, figsize=(13, 6))
for ax, title, cols in [(axes[0], "Coloured by party", [cmap[p] for p in party]),
                        (axes[1], f"Coloured by spectral cluster (k = {k})", [palette[c] for c in lab_sc])]:
    for a, b in edges:
        ax.plot(*xy[[a, b]].T, color="#dddddd", lw=0.3, zorder=0)
    ax.scatter(xy[:, 0], xy[:, 1], s=14 + deg, c=cols, edgecolor="white", linewidth=0.6, zorder=2)
    ax.set_title(title); ax.axis("off")
for p in order:
    axes[0].scatter([], [], color=cmap[p], label=f"{p} ({(party == p).sum()})", s=30)
axes[0].legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.01), ncol=3)
axes[1].text(0.0, -0.03, "Cluster colours are arbitrary; node size grows with degree.", fontsize=8,
             color=TEXT2, transform=axes[1].transAxes, va="top")
fig.savefig(FIG / "blogs_network.png"); plt.show()
""",
"""md:
## Where regularization matters: sparse networks with uneven degrees

To isolate the effect, simulate degree-corrected stochastic block models with 3 equal communities,
1,500 nodes, heavy-tailed node degrees, and an average degree from 3 to 15. In sparse graphs many
nodes have degree 0 or 1, and the leading eigenvectors of the unregularized matrix concentrate on a
few of them instead of the communities.""",
"""
def dcsbm(n=1500, k=3, avg_deg=5, ratio=6, seed=0):
    rng = np.random.default_rng(seed)
    z = np.repeat(np.arange(k), n // k)
    theta = rng.pareto(2.5, n) + 1; theta /= theta.mean()          # heavy-tailed degree weights
    B = np.full((k, k), 1.0); np.fill_diagonal(B, ratio)
    P = np.outer(theta, theta) * B[z][:, z]
    P *= avg_deg * n / P.sum()
    U = np.triu(rng.random((n, n)) < np.clip(P, 0, 1), 1)
    return (U | U.T).astype(float), z

sim = []
for avg in (3, 4, 6, 9, 15):
    for rep in range(5):
        Asim, z = dcsbm(avg_deg=avg, seed=rep)
        for tau, name in [(0.0, "Spectral"), (Asim.sum(1).mean(), "Regularized spectral")]:
            sim.append({"average degree": avg, "rep": rep, "method": name,
                        "ari": S.agreement(z, S.spectral_clustering(Asim, 3, tau, n_init=10))["ari"]})
sim = pd.DataFrame(sim)
sim.to_csv(RES / "dcsbm_regularization_simulation.csv", index=False)
summ = sim.groupby(["average degree", "method"]).ari.agg(["mean", "std"]).unstack()
summ.round(3)
""",
"""
fig, ax = plt.subplots(figsize=(7, 3.6))
for name, c in [("Spectral", BLUE), ("Regularized spectral", ORANGE)]:
    s = sim[sim.method == name].groupby("average degree").ari
    ax.errorbar(s.mean().index, s.mean(), yerr=s.std(), color=c, marker="o", ms=6, lw=2, capsize=3, label=name)
ax.set_xlabel("Average degree"); ax.set_ylabel("Adjusted Rand index")
ax.set_title("Simulated networks: regularization helps when the graph is sparse"); ax.legend(fontsize=8)
ax.set_ylim(-0.05, 1.05)
fig.savefig(FIG / "dcsbm_regularization.png"); plt.show()
""",
"""md:
At an average degree of 3 or 4, unregularized spectral clustering finds nothing (ARI 0) while the
regularized version recovers part of the structure (ARI 0.16 and 0.36). At degree 6 regularization
still helps (0.59 against 0.40, and far less variable), and from degree 9 the two are equivalent. The
blog network (average degree 15, minimum degree 2) sits at the dense end, which is why regularization
did not help there.""",
], "notebooks/03_blog_network_spectral_clustering.ipynb")
print("notebooks written")
