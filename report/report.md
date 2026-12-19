---
title: "Time Series and Network Analysis Portfolio: Hidden Markov Models, State-Space Forecasting, and Spectral Community Detection"
author: "Charlie Tran"
date: "December 2026"
geometry: margin=1in
fontsize: 11pt
colorlinks: true
abstract: |
  Three self-contained analyses, each built around a method implemented from scratch and checked
  against a reference. (1) A Poisson hidden Markov model of monthly U.S. polio cases, 1970-1983,
  fitted by direct likelihood maximization with a scaled forward algorithm: two regimes cut AIC by 74
  points relative to a single Poisson, and decoding shows outbreak regimes covering about 30% of
  months in the 1970s and 4% after 1980. (2) Monthly Nottingham temperatures, 1920-1939: a
  hand-coded Kalman filter for a local-level plus seasonal model reproduces statsmodels' estimates to
  four decimal places and gives the best three-year forecast (RMSE 2.07 °F), ahead of the best-AIC
  SARIMA (2.16) and seasonal naive (3.11). (3) A network of 192 French political blogs: spectral
  clustering recovers party structure (ARI up to 0.62; Louvain 0.73), and a simulation shows that
  regularized spectral clustering helps only in sparse networks, which explains why it does not help
  on this one.
---

# 1. Regime switching in U.S. polio cases

**Data.** Monthly reported poliomyelitis cases in the United States, 1970-1983 (168 months; Zeger,
1988). The mean is 1.33 cases a month but the variance is 3.50, 38% of months have no cases, and
cases come in bursts.

**Model.** An *m*-state Poisson HMM: a hidden Markov chain with transition matrix $\Gamma$, started in
its stationary distribution $\delta$, and $X_t \mid S_t = i \sim \text{Poisson}(\lambda_i)$. The
likelihood $L = \delta P(x_1) \Gamma P(x_2) \cdots \Gamma P(x_T) \mathbf{1}$ is evaluated with the
scaled forward algorithm and maximized with L-BFGS-B over unconstrained working parameters (log
means; transition rows through a softmax), from 20 random starts. Decoding uses forward-backward
state probabilities and the Viterbi algorithm; model checking uses one-step-ahead mid-pseudo-residuals
(Zucchini, MacDonald & Langrock, 2016). A simulation from a known 2-state model (2,000 months)
recovers the means (0.49 and 3.95 against 0.5 and 4.0) and the transition probabilities to within
0.03.

| Model | Parameters | Log-likelihood | AIC | BIC |
|:----------------------------------------------|----:|------:|-----:|-----:|
| Poisson HMM, 1 state (i.i.d. Poisson) | 1 | -300.0 | 602.0 | 605.2 |
| Poisson HMM, 2 states | 4 | -260.2 | 528.4 | **540.9** |
| Poisson HMM, 3 states | 9 | -254.3 | 526.6 | 554.7 |
| Poisson HMM, 4 states | 16 | -250.7 | 533.4 | 583.4 |
| Poisson regression, trend + seasonality | 6 | -273.0 | 557.9 | 576.6 |
| Negative binomial regression, trend + seasonality | 7 | -253.8 | **521.7** | 543.5 |

Table: Model comparison for the polio series.

Regimes matter: two states lower AIC by 74 points. AIC prefers three states narrowly and BIC prefers
two. The 2-state model has a quiet regime (0.8 cases a month, lasting about 15 months on average) and
an outbreak regime (4.2 cases, about 3 months). A negative binomial regression with a declining trend
has the lowest AIC overall, so on 14 years of data persistent regimes and overdispersed noise around a
trend fit about equally well; the HMM explains the clustering of outbreaks without needing a trend.

![Monthly counts colored by the Viterbi regime (top) and smoothed state probabilities (bottom), 3-state HMM.](../figures/polio_decoding.png){width=95%}

Outbreak regimes cover 28-32% of months in the 1970s and only 4% from 1980, tracking the decline of
polio in the United States. The 3-state model removes the residual autocorrelation left by a single
Poisson (Ljung-Box at lag 12: p = 0.21 against 0.001). Its pseudo-residuals still depart from
normality, which is partly unavoidable with counts this small.

# 2. Forecasting monthly temperature

**Data.** Average monthly temperature at Nottingham, 1920-1939 (°F). Training: 1920-1936; test:
1937-1939, forecast in one 36-month shot.

**SARIMA.** All 72 SARIMA$(p,d,q)(P,1,Q)_{12}$ models with $p,q \le 2$, $d \le 1$, $P,Q \le 1$ were
fitted; the lowest AIC is SARIMA$(1,0,0)(1,1,1)_{12}$, whose residuals pass Ljung-Box tests at lags 12
and 24 (p = 0.88 and 0.72).

**Structural model with a hand-coded Kalman filter.** $y_t = \mu_t + \gamma_t + \varepsilon_t$ with a
random-walk level $\mu_t$ and a stochastic dummy seasonal $\gamma_t$ (12-dimensional state). The filter,
Rauch-Tung-Striebel smoother, likelihood and forecasts are written from scratch. Its maximum-likelihood
variances (irregular 5.172, level 0.026, seasonal $\approx 0$) and log-likelihood (-452.722) match
statsmodels' `UnobservedComponents` to four decimal places. The zero seasonal variance means the annual
cycle did not drift over 17 years.

| Method | RMSE (°F) | MAE (°F) | 95% interval coverage |
|:------------------------------------|------:|------:|-------:|
| Structural model (Kalman filter) | **2.07** | **1.56** | 35 / 36 |
| Monthly average of training years | 2.14 | 1.62 | |
| SARIMA(1,0,0)(1,1,1)12 | 2.16 | 1.73 | 35 / 36 |
| Seasonal naive (repeat 1936) | 3.11 | 2.39 | |

Table: Three-year out-of-sample forecasts, 1937-1939.

![Forecasts against the held-out years.](../figures/temp_forecasts.png){width=90%}

All three model-based forecasts are far better than repeating the last year. The structural model is
best, but its gain over plain monthly averages is small: with a fixed seasonal cycle and a slowly
moving level, most of what is predictable is climatology. The best-AIC SARIMA did not give the best
forecast, a reminder that in-sample fit and out-of-sample accuracy can disagree.

# 3. Political communities in a blog network

**Data.** 192 French political blogs and 1,431 links between them, October 2006 (Kolaczyk & Csárdi,
2014), each labelled with one of nine groups (eight parties and a group of commentators). Mean degree
is 14.9 and every blog has at least two links. Most parties link mainly to themselves (87% of
liberal blogs' links stay inside the group, 83% for PS); commentators do not (16%).

**Methods.** Spectral clustering takes the leading *k* eigenvectors of the normalized adjacency
matrix $D^{-1/2} A D^{-1/2}$, normalizes the rows and runs k-means. The regularized version (Amini
et al., 2013; Qin & Rohe, 2013) first replaces $A$ with $A + (\tau/n)\mathbf{1}\mathbf{1}^\top$, with
$\tau$ equal to the mean degree. Louvain modularity maximization is a non-spectral benchmark.

| Method | k | ARI | NMI |
|---|---:|---:|---:|
| Spectral | 5 | 0.61 | 0.68 |
| Regularized spectral | 5 | 0.62 | 0.66 |
| Spectral | 9 | 0.61 | 0.75 |
| Regularized spectral | 9 | 0.49 | 0.68 |
| Louvain | 7 (found) | **0.73** | **0.77** |

Table: Agreement between detected communities and party labels.

![The blog network colored by party (left) and by spectral cluster with k = 7 (right).](../figures/blogs_network.png){width=100%}

Spectral clusters line up with the political map: liberal blogs, UDF and the Parti Radical de Gauche
each form their own cluster, PCF-LCR and Les Verts each join part of PS, and UMP splits in two.
Regularization does not help here, and at larger *k* it blurs the small parties.

**When does regularization help?** In simulated degree-corrected stochastic block models (1,500
nodes, three communities, heavy-tailed degrees, 5 replications per setting), unregularized spectral
clustering finds nothing at an average degree of 3-4 (ARI 0) while the regularized version recovers
part of the structure (ARI 0.16 and 0.36). At degree 6 it still helps (0.59 against 0.40), and from
degree 9 the two are equivalent. The blog network is at the dense end of that range.

![Simulated recovery by average degree (mean ± SD over 5 replications).](../figures/dcsbm_regularization.png){width=70%}

# Reproducibility

Everything runs on a laptop CPU in about two minutes: `jupyter nbconvert --execute` on the three
notebooks in `notebooks/`. Methods live in `src/` (`poisson_hmm.py`, `kalman.py`, `sarima.py`,
`spectral.py`); all random seeds are fixed.

# References

* Amini, A.A., Chen, A., Bickel, P.J. & Levina, E. (2013). Pseudo-likelihood methods for community
  detection in large sparse networks. *Annals of Statistics* 41(4).
* Anderson, O.D. (1976). *Time Series Analysis and Forecasting: The Box-Jenkins Approach.* Butterworths.
* Harvey, A.C. (1989). *Forecasting, Structural Time Series Models and the Kalman Filter.* Cambridge.
* Kolaczyk, E.D. & Csárdi, G. (2014). *Statistical Analysis of Network Data with R.* Springer.
* Qin, T. & Rohe, K. (2013). Regularized spectral clustering under the degree-corrected stochastic
  blockmodel. *NeurIPS*.
* Zeger, S.L. (1988). A regression model for time series of counts. *Biometrika* 75(4).
* Zucchini, W., MacDonald, I.L. & Langrock, R. (2016). *Hidden Markov Models for Time Series: An
  Introduction Using R* (2nd ed.). CRC Press.
