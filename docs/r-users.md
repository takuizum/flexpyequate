# For R users

English | [日本語](r-users.ja.md)

If you know the R packages `equate`, `kequate`, `SNSequate` or `betafunctions`, this page tells
you what the same analysis is called in flexpyequate. It lists only the calls that
flexpyequate's results are checked against (see [accuracy and validation](accuracy.md)). The
names are not R's: flexpyequate follows Python naming conventions (`synthetic_weight`, not
`ws`), and the options of a method go into an object (`CircleArc(arc="symmetric")`).

## One analysis in both

Linear and equipercentile equating of the two forms of `ACTmath` (the data set that comes with
`equate`), then kernel equating of the distributions presmoothed with a log-linear model of
degree 4:

```r
library(equate)
library(kequate)

x <- as.freqtab(ACTmath[, 1:2])
y <- as.freqtab(ACTmath[, c(1, 3)])

linear <- equate(x, y, type = "linear")
equi <- equate(x, y, type = "equipercentile")
linear$coefficients  # intercept -2.631971, slope 1.088622
equi$concordance$yx  # -0.5000, 0.9796, 1.6462, 2.2856, ...

glm_x <- glm(xcount ~ I(scale) + I(scale^2) + I(scale^3) + I(scale^4),
             family = "poisson", data = ACTmath, x = TRUE)
glm_y <- glm(ycount ~ I(scale) + I(scale^2) + I(scale^3) + I(scale^4),
             family = "poisson", data = ACTmath, x = TRUE)
kernel <- kequate("EG", 0:40, 0:40, glm_x, glm_y)
getEq(kernel)   # -0.776999, -0.166899, 0.556469, 1.416216, ...
getSee(kernel)  # 0.111502, 0.157209, 0.204693, 0.226338, ...
kernel@h        # hx 0.596403, hy 0.592346
```

```python
import flexpyequate as fe

# scores: 0..40; x_counts, y_counts: the frequencies of the two forms
x = fe.ScoreDistribution.from_frequencies(scores=scores, frequencies=x_counts)
y = fe.ScoreDistribution.from_frequencies(scores=scores, frequencies=y_counts)

linear = fe.equate(x, y, method="linear", ddof=1)  # ddof=1: variances with N - 1, as in equate
equi = fe.equate(x, y, method="equipercentile")
linear.intercept, linear.slope  # -2.631971, 1.088622
equi.equated  # 0.0000, 0.9796, 1.6462, 2.2856, ...

smooth_x = fe.presmooth(x, degree=4)
smooth_y = fe.presmooth(y, degree=4)
kernel = fe.kernel_equate(smooth_x, smooth_y, penalty_weight=0)  # kequate's default penalty
kernel.equated  # -0.776997, -0.166897, 0.556470, 1.416216, ...
kernel.see  # 0.111502, 0.157209, 0.204692, 0.226338, ...
kernel.bandwidth_x, kernel.bandwidth_y  # 0.596405, 0.592347
```

Three things to know before you start:

- **Variances are divided by N by default.** `equate` divides by N − 1. Pass `ddof=1` to
  reproduce its linear methods.
- **The two programs differ where a percentile rank is exactly 0 or 100**, as at the score 0
  above (−0.5 in `equate`, 0.0 here): nobody obtained the lowest form-Y scores, and
  flexpyequate returns the middle of that empty stretch, as Kolen & Brennan (2014) define it.
- **`kequate` multiplies the variance by N / (N − 1) when it makes the distributions
  continuous**, which is why the kernel results above agree to about 2e-6 and not to rounding
  error. The difference shrinks with the sample size.

All known differences are listed in
[accuracy and validation](accuracy.md#known-differences-from-the-r-packages).

## Score distributions

| R (`equate`) | flexpyequate |
|---|---|
| `freqtab(x, scales = 0:20)` | `ScoreDistribution.from_scores(x, score_range=(0, 20))` |
| `as.freqtab(cbind(scores, counts))` | `ScoreDistribution.from_frequencies(scores=scores, frequencies=counts)` |
| `freqtab(data, scales = list(xs, vs))` (total and anchor) | `BivariateScoreDistribution.from_scores(total, anchor, x_range=..., y_range=...)` |
| `freqtab(data, scales = list(xs, ys), design = "sg")` | `BivariateScoreDistribution.from_scores(x, y, x_range=..., y_range=...)` |
| `mean(tab)` | `x.mean()` |
| `px(tab)` (proportions) | `x.percentile_rank(scores)` (0 to 100) |

## Equating with `equate`

| R (`equate`) | flexpyequate |
|---|---|
| `equate(x, y, type = "mean")` | `equate(x, y, method="mean")` |
| `equate(x, y, type = "linear")` | `equate(x, y, method="linear", ddof=1)` |
| `equate(x, y, type = "equipercentile")` | `equate(x, y, method="equipercentile")` |
| `equate(xy, type = ...)` with `design = "sg"` | `equate(xy, method=...)` with one `BivariateScoreDistribution` |
| `type = "linear", method = "tucker"` | `method="tucker"` |
| `method = "levine", internal = TRUE` | `method=LevineObserved(anchor="internal")` |
| `method = "levine", lts = TRUE` | `method=LevineTrue(anchor=...)` |
| `method = "braun/holland"` | `method="braun_holland"` |
| `type = "linear", method = "chained"` | `method="chained_linear"` |
| `type = "equipercentile", method = "frequency estimation"` | `method="frequency_estimation"` |
| `type = "equipercentile", method = "chained"` | `method="chained_equipercentile"` |
| `type = "mean", method = "nominal weights"` | `method="nominal_weights"` or `NominalWeights(...)` |
| `ws = w` | `synthetic_weight=w` |
| `type = "circle-arc"` | `method="circle_arc"` |
| `simple = FALSE` | `method=CircleArc(arc="symmetric")` |
| `lowp = c(x, y)`, `highp = c(x, y)` | `CircleArc(low_point=(x, y), high_point=(x, y))` |
| circle-arc with `method = "tucker"` and others | `CircleArc(midpoint="tucker")` and others |
| `chainmidp = "mean"` / `"linear"` | `CircleArc(midpoint="chained_mean")` / `"chained_linear"` |
| `smoothmethod = "loglinear", degrees = d` | `presmooth()` each distribution first, then `equate()` |
| `eq$concordance$yx` | `result.equated`, or the column `equated` of `result.table` |
| `eq$coefficients` | `result.slope`, `result.intercept` |
| `equate(scores, y = eq)` | `result.transform(scores)` |

`equate`'s mean equating multiplies by the ratio of the two score ranges; the references for
forms of different length were computed with `sx = 1, sy = 1`, which gives the slope 1 of
flexpyequate. For the Braun–Holland and frequency-estimation methods `equate`'s `ws` is not
the weight of the first population when the sample sizes differ (see the known differences).

## Presmoothing

| R | flexpyequate |
|---|---|
| `glm(count ~ poly terms, family = poisson)` | `presmooth(x, degree=C)` |
| `presmoothing(tab, smoothmethod = "loglinear", degrees = d)` | `presmooth(x, degree=d).distribution` |
| `degrees = list(c(4, 4), c(1, 1))` (two scores, one cross term) | `presmooth(xy, degree=(4, 4), cross_terms=[(1, 1)])` |
| `scorefun = ` (indicator columns) | `presmooth(x, degree=d, indicators=[0, (5, 10, 15)])` |
| `presmoothing(..., compare = TRUE)` | `compare_presmoothing(models)` |
| `choose = TRUE, choosemethod = "aic"` | `select_presmoothing(models, criterion="aic")` |
| `choosemethod = "chi", chip = 0.05` | `select_presmoothing(models, criterion="likelihood_ratio", significance_level=0.05)` |
| `kequate::FTres(observed, fitted)` | `result.freeman_tukey_residuals` |
| `kequate::cdist(fitted, observed, ...)` | `distribution.conditional_moments(given="y")` on the observed and on the fitted distribution |
| `SNSequate::BB.smooth(x, nparm = 4)` | `presmooth_beta_binomial(x)` |
| `betafunctions::HB.beta.tp.fit(x, n_items, k)` | `presmooth_beta_binomial(x, lord_k=k)` |
| `betafunctions::Lords.k(x, n_items, reliability)` | `presmooth_beta_binomial(x, reliability=...)` |

flexpyequate has no model formula: `models` is a list of `presmooth()` results, for example
`[fe.presmooth(x, degree=d) for d in range(1, 9)]`.

## Kernel equating

`kequate()` takes fitted `glm` objects, or probabilities with design matrices and sample
sizes. `kernel_equate()` takes the results of `presmooth()` (or distributions, for equating
without presmoothing) and reads the design from them.

| R (`kequate`) | flexpyequate |
|---|---|
| `kequate("EG", x, y, glm_x, glm_y)` | `kernel_equate(smooth_x, smooth_y)` |
| `kequate("EG", ..., smoothed = FALSE)` | `kernel_equate(x, y)` with two `ScoreDistribution` |
| `kequate("SG", x, y, glm_xy)` | `kernel_equate(smooth_xy)` |
| `kequate("CB", ..., wcb = 0.5)` | `kernel_equate(fit_12, fit_21, design="counterbalanced", counterbalance_weights=(0.5, 0.5))` |
| `kequate("NEAT_PSE", ..., w = w)` | `kernel_equate(xa_fit, ya_fit, design="post_stratification", synthetic_weight=w)` |
| `kequate("NEAT_CE", ...)` | `kernel_equate(xa_fit, ya_fit, design="chained")` |
| `kequate("NEC", ...)` | `kernel_equate(xc_fit, yc_fit, design="covariates", synthetic_weight=0.5)` |
| `hx = , hy = ` | `bandwidth_x=`, `bandwidth_y=` |
| `hxP = , hyQ = , haP = , haQ = ` (chained) | `bandwidth_x=`, `bandwidth_y=`, `anchor_bandwidths=(h_P, h_Q)` |
| `KPEN = 0` (the default) | `penalty_weight=0` (the default here is 1) |
| `kernel = "logistic"` / `"uniform"` | `kernel="logistic"` / `"uniform"` |
| `DS = TRUE` | `bandwidth_method="double_smoothing"` |
| `CV = TRUE` | `bandwidth_method="cross_validation"` |
| `getEq(k)`, `k@equating` | `result.equated`, `result.table` |
| `getSee(k)` | `result.see` |
| `k@h` | `result.bandwidth_x`, `result.bandwidth_y` |
| `k@PRE` | `result.percent_relative_error` |
| linear function and SEED in `k@equating` | `kernel_equate(..., linear=True)` and `result.standard_error_of_difference(linear_result)` |
| `SNSequate::ker.eq(scores, kert = "gauss", ...)` | `kernel_equate(...)` |
| `SNSequate::bandwidth(scores, kert = , degree = , Kp = 1)` | `penalty_bandwidth(smooth_x)`, or `result.bandwidth_x` |

## Standard errors and evaluation

| R (`equate`) | flexpyequate |
|---|---|
| `equate(..., verbose = TRUE)$concordance$se` | `equate(..., standard_error="analytic").see` |
| `bootstrap(x, y, type = , reps = 2000)` | `equate(x, y, method=..., standard_error=Bootstrap(rng=1, n_replications=2000))` |
| `bootstrap(..., crit = criterion)` | `Bootstrap(rng=1, criterion=criterion)`; `result.bootstrap_bias`, `result.bootstrap_rmse` |
| `bootstrap(x, y, args = list(two methods), eqs = TRUE)` and the standard deviation of the differences | `standard_error_of_difference(x, y, methods=(a, b), standard_error=Bootstrap(rng=1))` |
| `composite(list(eq1, eq2), wc = weights)` | `average_equatings([eq1, eq2], weights=weights)` |
| `composite(list(identity, eq), wc = c(w, 1 - w))` | `equate(..., identity_weight=w)` |
| `equate(equate(x, y)$concordance$yx, y = equate(y, z))` | `compose_equatings([equate(x, y), equate(y, z)])` |

The bootstrap standard errors of the two programs agree statistically, not numerically: the
random number generators differ.

## Not available in R

These have no counterpart in the four packages, and are checked against theory and simulated
data:

- analytic standard errors of nominal weights mean equating, of circle-arc equating and with
  `identity_weight`;
- the analytic standard error of the difference between two methods
  (`standard_error_of_difference()` with the default `standard_error="analytic"`);
- `population_invariance()` (the reference values were computed by writing the formulas out in
  R);
- `dirichlet_process_equate()` and `latent_equate()`.

## Not available in flexpyequate

Among the options of the R packages: the linear version of the nominal weights method,
symmetric weights of `composite()`, the columns CR and GM of `equate`'s table of presmoothing
models, cubic-spline postsmoothing, and the Epanechnikov and adaptive kernels. See
[features](features.md#not-yet-supported) for the full list.
