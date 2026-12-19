# Time Series and Network Analysis Portfolio

Charlie Tran · Python (NumPy, SciPy, statsmodels, NetworkX)

[Report (PDF)](report/report.pdf?raw=true) · [Notebooks](notebooks/) · [Methods source](src/)

---

Three analyses, each built around a method **implemented from scratch** and checked against a
reference implementation or a simulation:

| | Data | Method written from scratch | Checked against |
|---|---|---|---|
| 1 | U.S. polio cases per month, 1970-1983 | Poisson hidden Markov model: scaled forward algorithm, MLE, Viterbi, forward-backward, pseudo-residuals, forecasts | Parameter recovery on simulated data |
| 2 | Nottingham monthly temperature, 1920-1939 | Kalman filter, RTS smoother and MLE for a local-level + seasonal state-space model | statsmodels `UnobservedComponents` |
| 3 | French political blog network (192 blogs, 2006) | Regularized spectral clustering | Louvain benchmark; simulated degree-corrected block models |

## 1. Regime switching in polio cases: Poisson HMM

[Notebook](notebooks/01_polio_poisson_hmm.ipynb) · [`src/poisson_hmm.py`](src/poisson_hmm.py)

- Two hidden regimes cut AIC by **74 points** against a single Poisson. AIC narrowly prefers three
  states (526.6 vs 528.4); BIC prefers two.
- The 2-state model has a quiet regime (0.8 cases/month, lasting ~15 months) and an outbreak regime
  (4.2 cases/month, ~3 months).
- Outbreak regimes covered **28-32% of months in the 1970s and 4% after 1980**.
- The HMM removes the residual autocorrelation a single Poisson leaves (Ljung-Box p = 0.21 vs 0.001).
  A negative binomial regression with a trend fits about as well (lowest AIC, while the 2-state HMM has
  the lowest BIC), and the notebook discusses why.

<p align="center"><img src="figures/polio_decoding.png" width="85%" alt="Polio counts colored by decoded regime"></p>

## 2. Temperature forecasting: SARIMA vs. a hand-coded Kalman filter

[Notebook](notebooks/02_temperature_sarima_kalman.ipynb) · [`src/kalman.py`](src/kalman.py) · [`src/sarima.py`](src/sarima.py)

- The hand-coded filter's MLE variances and log-likelihood match statsmodels **to four decimal places**.
- 72 SARIMA models compared by AIC; best is SARIMA(1,0,0)(1,1,1)12, with clean residuals.
- On the held-out years 1937-1939:

| Method | RMSE (°F) | 95% interval coverage |
|---|---:|---:|
| **Structural model (hand-coded Kalman filter)** | **2.07** | 35 / 36 |
| Monthly average of training years | 2.14 | |
| SARIMA(1,0,0)(1,1,1)12 | 2.16 | 35 / 36 |
| Seasonal naive | 3.11 | |

The seasonal cycle barely changed over the period (estimated seasonal variance ≈ 0), so most of the
predictable signal is climatology. The model with the lowest AIC was not the best forecaster.

<p align="center"><img src="figures/temp_forecasts.png" width="85%" alt="Forecasts vs actual temperatures"></p>

## 3. Political communities in a blog network: spectral clustering

[Notebook](notebooks/03_blog_network_spectral_clustering.ipynb) · [`src/spectral.py`](src/spectral.py)

- Spectral clustering recovers the party structure with adjusted Rand index up to **0.62**; Louvain
  reaches 0.73.
- Regularization (adding tau/n to the adjacency matrix) does **not** help on this network, and hurts
  at larger k.
- A simulation explains why. In sparse networks (average degree 3-4), unregularized spectral clustering
  finds nothing (ARI 0) while the regularized version recovers part of the structure. From an average
  degree of about 9 the two are equivalent, and the blog network's average degree is 15.

<p align="center"><img src="figures/blogs_network.png" width="90%" alt="Blog network colored by party and by cluster"></p>
<p align="center"><img src="figures/dcsbm_regularization.png" width="55%" alt="Regularization simulation"></p>

## Repository layout

```
src/
  poisson_hmm.py     Poisson HMM: likelihood, fitting, decoding, residuals, forecasts, simulation
  kalman.py          Kalman filter, RTS smoother, MLE and forecasts for a basic structural model
  sarima.py          SARIMA grid search, benchmarks, forecast scoring
  spectral.py        (regularized) spectral clustering and evaluation
  style.py           shared figure style
notebooks/           three executed notebooks, plus build_notebooks.py that generates them
data/                the four input datasets as CSV
results/             tables written by the notebooks
figures/             figures written by the notebooks
report/              report.md and report.pdf
```

## Running it

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb   # about 2 minutes on a CPU
```

## Data sources

- **Polio:** monthly U.S. poliomyelitis cases, 1970-1983 (Zeger, 1988), from the R package `gamlss.data`.
- **Temperature:** Nottingham Castle monthly mean air temperature, 1920-1939 (Anderson, 1976), R
  `datasets::nottem`.
- **Blogs:** French political blogs, October 2006 (Kolaczyk & Csárdi, 2014), R package `sand`
  (`fblog`). The full references are in the report.

These methods were first covered in my UT Austin Time Series and Network Analysis coursework. This
repository is a standalone rebuild on different data, with new code.
