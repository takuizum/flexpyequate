# flexpyequate

English | [日本語](https://github.com/takuizum/flexpyequate/blob/main/README.ja.md)

Equating of test score distributions in Python. Given the score distributions of two test forms,
flexpyequate finds the function that puts scores of form X on the scale of form Y.

- **Checked against R**: every method is compared numerically with R `equate`, `kequate`,
  `SNSequate` and `betafunctions`, and with independent implementations of the published formulas. The few features
  that R does not offer are checked against theoretical values and simulated data.
- **Light**: NumPy, SciPy and pandas only.
- **Scope**: observed-score equating of score distributions. Equating that needs item parameters
  (IRT true-score and observed-score equating, scale linking) is in
  [flexpyirt](https://github.com/takuizum/flexpyirt).

**Documentation: <https://takuizum.github.io/flexpyequate/>**
([user guide](https://takuizum.github.io/flexpyequate/guide/),
[API reference](https://takuizum.github.io/flexpyequate/reference/))

> Under development (0.x). The public API may change before 1.0.0.

## Features

| Feature | Details | Checked against |
|---|---|---|
| Score distributions | `ScoreDistribution` and `BivariateScoreDistribution` from raw scores or frequency tables; equally spaced scores with any increment; moments; percentile ranks and percentiles (Kolen & Brennan, 2014) | R `equate` |
| Designs | Equivalent groups (two distributions), single group (one bivariate distribution) and non-equivalent groups with an anchor test (two bivariate distributions) | R `equate` |
| Mean and linear equating | `equate(x, y, method="mean")`, `method="linear"` (population or sample standard deviations) | R `equate` |
| Equipercentile equating | `equate(x, y, method="equipercentile")` with the percentile-rank definition of Kolen & Brennan (2014), including distributions with zero frequencies | R `equate`; independent R implementation of the textbook formulas |
| Linear equating with an anchor test | `equate(xa, ya, method=...)` with `"tucker"`, `"levine_observed"`, `"levine_true"` (internal or external anchor), `"braun_holland"` and `"chained_linear"`; synthetic population weights | R `equate`; independent R implementation of the textbook formulas |
| Equipercentile equating with an anchor test | `equate(xa, ya, method="frequency_estimation")` (post-stratification, synthetic population weights) and `method="chained_equipercentile"`; presmoothed joint distributions can be passed | R `equate`; independent R implementation of the textbook formulas |
| Log-linear presmoothing | `presmooth()`: polynomial log-linear models for one score or for the joint distribution of two scores (with cross terms), indicator terms for particular scores; likelihood-ratio, Pearson and Freeman–Tukey chi-squares, AIC, BIC, CAIC, Freeman–Tukey residuals; `compare_presmoothing()` and `select_presmoothing()` to compare fitted models and choose one by AIC, BIC, CAIC or likelihood-ratio tests; `conditional_moments()` of a joint distribution to check a bivariate model | R `glm`, `equate`, `kequate` |
| Presmoothing with a strong true-score model | `presmooth_beta_binomial()`: the four-parameter beta binomial model for number-correct scores, estimated by the method of moments (Hanson, 1991), with three moments when four give no valid solution; Lord's k given directly or through a reliability | R `betafunctions`, `SNSequate`; theory |
| Kernel equating | `kernel_equate()` for equivalent groups, single group, counterbalanced and anchor-test designs (chained and post-stratification): Gaussian kernel, bandwidths chosen by the penalty of von Davier, Holland & Thayer (2004) or given, standard error of equating (with or without presmoothing), linear version, standard error of the difference between two equating functions (`standard_error_of_difference()`), percent relative error | R `kequate`, `SNSequate`; independent R implementation |
| Other kernels and bandwidth rules | `kernel_equate(..., kernel="logistic")` and `kernel="uniform"` (Lee & von Davier, 2011) in every design, with standard errors; `bandwidth_method="rule_of_thumb"`, `"double_smoothing"` and `"cross_validation"` (the leave-one-out criterion of `kequate`) for the Gaussian kernel | R `kequate`, `SNSequate`; independent R implementation |
| Kernel equating with covariates | `kernel_equate(xc, yc, design="covariates")`: non-equivalent groups without an anchor test, with combinations of covariates in its place (Wiberg & Bränberg, 2015), standard errors, all kernels; `presmooth(..., additional_terms=...)` for log-linear models with indicator terms of covariate levels and interactions | R `kequate` (`"NEC"`), `glm`; independent R implementation with finite-difference standard errors |
| Standard errors of equating | `equate(..., standard_error="analytic")`: delta method for mean, linear, Tucker, Levine, chained linear and Braun–Holland equating (distribution-free, or `"analytic_normal"`), Lord's (1982) formula for equipercentile equating of equivalent groups; `standard_error=Bootstrap(rng=..., n_replications=...)` for every method | R `equate` (analytic); independent R implementation; bootstrap: statistical agreement with `equate::bootstrap` and with the analytic values |
| Small-sample methods | `equate(xa, ya, method="nominal_weights")` (nominal weights mean equating; Babcock, Albano & Raymond, 2012); `method="circle_arc"` or `method=CircleArc(...)` (Livingston & Kim, 2009) in every design, simplified or symmetric arc, end points at the score range or given, middle point with an anchor test from the nominal weights, Tucker, Levine, Braun–Holland or chained methods; `identity_weight` averages any equating function with the identity (the synthetic function of Kim, von Davier & Haberman, 2008); analytic (delta method) and bootstrap standard errors | R `equate`; independent R implementation of the published formulas; bootstrap: statistical agreement with `equate::bootstrap`; analytic standard errors: closed forms, an independent numerical delta method and simulation |
| Evaluation of equating functions | `standard_error_of_difference(x, y, methods=(a, b))`: standard error of the difference between two methods on the same data (delta method for the methods that depend on moments, and for equipercentile equating of equivalent groups, Moses & Zhang, 2011; bootstrap for every pair); `Bootstrap(criterion=...)`: bootstrap bias and RMSE; `population_invariance()`: RMSD and REMSD of Dorans & Holland (2000); `average_equatings()` and `compose_equatings()`: weighted averages and chains of equating functions | R `equate` (bootstrap, averages, chains); the formulas of Dorans & Holland written out in R; the analytic SEED, for which R has no reference, against a numerical delta method on the cell probabilities, simulation and the bootstrap |
| Bayesian nonparametric equating | `dirichlet_process_equate()`: independent Dirichlet process priors on the two score distributions (Karabatsos & Walker, 2009), with the posterior mean, median and credible interval of the equated score computed by numerical integration; normal base distributions or base distributions that spread each score over its interval. `latent_equate()`: the latent model of Varas, González & Quintana (2020), a Dirichlet process mixture of normals behind the scores, fitted with a Gibbs sampler; discrete equated scores, standard errors, convergence diagnostics | No implementation in R on CRAN. Theory (the conditional distributions of the sampler against numerical normalisation, a joint-distribution test of the sampler, the posterior against simulation, the limits that give linear and equipercentile equating) and recovery of known distributions from simulated data |

## Installation

Python 3.12 or later.

```bash
pip install flexpyequate  # or: uv add flexpyequate
```

## Example

```python
import flexpyequate as fe

# Frequencies of the scores 0..4 on two forms taken by equivalent groups.
x = fe.ScoreDistribution.from_frequencies(scores=range(5), frequencies=[4, 6, 6, 3, 1])
y = fe.ScoreDistribution.from_frequencies(scores=range(5), frequencies=[2, 4, 6, 4, 4])

result = fe.equate(x, y, method="equipercentile")
print(result.table)
#    score   equated
# 0    0.0  0.500000
# 1    1.0  1.666667
# 2    2.0  2.750000
# 3    3.0  3.875000
# 4    4.0  4.375000

result.transform([1.5, 2.5])  # equate scores between the possible scores
result.moments  # mean, sd, skewness, kurtosis of X, Y and the equated scores

linear = fe.equate(x, y, method="linear")
linear.slope, linear.intercept
```

From one score per examinee, and for a single group taking both forms:

```python
x = fe.ScoreDistribution.from_scores(x_scores, score_range=(0, 40))
y = fe.ScoreDistribution.from_scores(y_scores, score_range=(0, 40))
xy = fe.BivariateScoreDistribution.from_scores(x_scores, y_scores, x_range=(0, 40), y_range=(0, 40))
fe.equate(xy, method="equipercentile")  # equates the two margins
```

Non-equivalent groups with an anchor test (each group takes one form and the anchor):

```python
xa = fe.BivariateScoreDistribution.from_scores(x_total, x_anchor, x_range=(0, 36), y_range=(0, 12))
ya = fe.BivariateScoreDistribution.from_scores(y_total, y_anchor, x_range=(0, 36), y_range=(0, 12))

tucker = fe.equate(xa, ya, method="tucker")  # weights proportional to the sample sizes
tucker.slope, tucker.intercept
tucker.details.synthetic_moments  # mean and sd of X and Y in the synthetic population

fe.equate(xa, ya, method=fe.LevineObserved(anchor="internal"), synthetic_weight=1.0)
fe.equate(xa, ya, method="chained_linear")

fe.equate(xa, ya, method="frequency_estimation")
fe.equate(xa, ya, method="chained_equipercentile")

# With presmoothed joint distributions:
xa_smooth = fe.presmooth(xa, degree=(6, 6), cross_terms=[(1, 1)]).distribution
ya_smooth = fe.presmooth(ya, degree=(6, 6), cross_terms=[(1, 1)]).distribution
fe.equate(xa_smooth, ya_smooth, method="frequency_estimation")
```

Small samples: nominal weights mean equating, circle-arc equating, and averaging with the identity:

```python
fe.equate(xa, ya, method="nominal_weights")  # test lengths from the score ranges
fe.equate(xa, ya, method=fe.NominalWeights(n_items_x=36, n_items_y=36, n_items_anchor=12))

arc = fe.equate(x, y, method="circle_arc")  # arc through the ends of the score range
arc.details.low_point, arc.details.midpoint, arc.details.high_point
# Options of a method go into an object; "circle_arc" is short for fe.CircleArc().
fe.equate(x, y, method=fe.CircleArc(arc="symmetric", low_point=(8, 8)))  # low point at chance
fe.equate(xa, ya, method=fe.CircleArc(midpoint="chained_linear"))

fe.equate(xa, ya, method="tucker", identity_weight=0.5)  # halfway between Tucker and identity
fe.equate(x, y, method="circle_arc", standard_error="analytic").table  # zero at the end points
bootstrap = fe.Bootstrap(rng=1, n_replications=1000)
fe.equate(x, y, method="circle_arc", standard_error=bootstrap).table
```

Evaluation: differences between methods, bias, population invariance, averages and chains:

```python
# Difference between two methods on the same data, with its standard error (SEED)
fe.standard_error_of_difference(xa, ya, methods=("tucker", "chained_linear"))
fe.standard_error_of_difference(x, y, methods=("linear", "equipercentile"))
# any pair of methods: both equate the same bootstrap samples
bootstrap = fe.Bootstrap(rng=1, n_replications=1000)
fe.standard_error_of_difference(
    xa, ya, methods=("frequency_estimation", "chained_equipercentile"), standard_error=bootstrap
)

# Bootstrap bias and RMSE against a criterion function
criterion = fe.equate(x, y, method="equipercentile").equated
checked = fe.Bootstrap(rng=1, n_replications=1000, criterion=criterion)
linear = fe.equate(x, y, method="linear", standard_error=checked)
linear.bootstrap_bias, linear.bootstrap_rmse

# Population invariance: the function of the whole group and of subgroups (x_1, y_1, ...)
total = fe.equate(x, y, method="linear")
groups = [fe.equate(x_1, y_1, method="linear"), fe.equate(x_2, y_2, method="linear")]
invariance = fe.population_invariance(total, groups)
invariance.rmsd, invariance.remsd

# Weighted average of equating functions
average = fe.average_equatings(
    [fe.equate(x, y, method="linear"), fe.equate(x, y, method="equipercentile")],
    weights=[0.5, 0.5],
)
# Chain through another form: X to Y, then Y to Z
chain = fe.compose_equatings(
    [fe.equate(x, y, method="linear"), fe.equate(y, z, method="equipercentile")]
)
average.table, chain.table
chain.transform([10.5, 20.25])
```

Presmoothing and kernel equating:

```python
smooth_x = fe.presmooth(x, degree=6)  # log-linear model with the powers x^1..x^6
smooth_y = fe.presmooth(y, degree=6)
smooth_x.distribution  # the smoothed ScoreDistribution
smooth_x.fit_statistics  # likelihood ratio, Pearson, Freeman-Tukey, AIC, BIC, CAIC, ...

# Choosing the degree, and diagnostics of the fit
models = [fe.presmooth(x, degree=d) for d in range(1, 9)]
# one row per model: chi-squares, AIC, BIC, CAIC, test against the model before
fe.compare_presmoothing(models)
# or "bic", "caic", "likelihood_ratio"
chosen = fe.select_presmoothing(models, criterion="aic")
chosen.index, chosen.model
smooth_x.freeman_tukey_residuals
# extra terms: one for the score 0, one shared by the scores 5, 10 and 15
fe.presmooth(x, degree=4, indicators=[0, (5, 10, 15)])

fe.equate(smooth_x.distribution, smooth_y.distribution, method="equipercentile")

# Four-parameter beta binomial model (number-correct scores 0..K)
beta_x = fe.presmooth_beta_binomial(x)  # or lord_k=..., reliability=...
beta_y = fe.presmooth_beta_binomial(y)
beta_x.alpha, beta_x.beta, beta_x.lower, beta_x.upper, beta_x.n_moments_fitted
fe.equate(beta_x.distribution, beta_y.distribution, method="equipercentile")

kernel = fe.kernel_equate(smooth_x, smooth_y)  # Gaussian kernel, penalty bandwidths
kernel.table  # score, equated, see (standard error of equating)
kernel.bandwidth_x, kernel.bandwidth_y
kernel.percent_relative_error  # first ten moments

# Other designs take presmoothed joint distributions.
xa_fit = fe.presmooth(xa, degree=(4, 3), cross_terms=[(1, 1)])
ya_fit = fe.presmooth(ya, degree=(4, 3), cross_terms=[(1, 1)])
# moments of X given each anchor score, observed and fitted
xa_fit.observed.conditional_moments(given="y")
xa_fit.distribution.conditional_moments(given="y")
chained = fe.kernel_equate(xa_fit, ya_fit, design="chained")
post = fe.kernel_equate(xa_fit, ya_fit, design="post_stratification")
linear = fe.kernel_equate(xa_fit, ya_fit, design="post_stratification", linear=True)
# difference between kernel and linear equating, with its standard error
post.standard_error_of_difference(linear)
chained.standard_error_of_difference(post)
fe.kernel_equate(fe.presmooth(xy, degree=(4, 4)))  # single group

# Covariates in place of an anchor test: the second variable of xc and yc is the index of
# the combination of covariate values; terms_x and terms_y hold the covariate terms of the
# log-linear models (name -> array with one value per cell).
xc_fit = fe.presmooth(xc, degree=(4, 0), cross_terms=(), additional_terms=terms_x)
yc_fit = fe.presmooth(yc, degree=(4, 0), cross_terms=(), additional_terms=terms_y)
fe.kernel_equate(xc_fit, yc_fit, design="covariates")

# Bayesian nonparametric equating (equivalent groups)
idp = fe.dirichlet_process_equate(
    x,
    y,
    precision_x=5.0,
    precision_y=5.0,
    base_x=fe.NormalBase.from_distribution(x),
    base_y=fe.NormalBase.from_distribution(y),
)
idp.table  # score, equated (posterior mean), median, lower, upper
latent = fe.latent_equate(x, y, rng=1)  # Gibbs sampler; x and y with equally many scores
latent.table  # score, equated, see, latent_equated, latent_see, latent_lower, latent_upper, ...
```

## Notes on agreement with R

- R `equate` divides variances by N − 1; flexpyequate uses the population form of Kolen & Brennan
  by default. Pass `ddof=1` to reproduce `equate`'s linear equating exactly.
- R `equate`'s `type = "mean"` multiplies scores by the ratio of the two score ranges; flexpyequate's
  mean equating always has slope 1 (the two agree for forms with the same score range).
- Where a form-X score has percentile rank exactly 0 or 100, flexpyequate returns the mean of the
  upper and lower percentiles of form Y, as defined by Kolen & Brennan; `equate` returns the end of
  the form-Y range. The two differ only when nobody obtained the lowest (or highest) form-Y scores.

- For the Braun–Holland and frequency-estimation methods, R `equate` mixes the two groups as counts, which changes the
  weight of the first group from w to wN₁ / (wN₁ + (1 − w)N₂) when the sample sizes differ.
  flexpyequate uses w itself, as in Kolen & Brennan; pass that effective weight as
  `synthetic_weight` to reproduce `equate`.
- R `kequate` multiplies the variance used in the continuization by N / (N − 1); flexpyequate
  uses the variance of the score distribution itself, as in von Davier, Holland & Thayer (2004)
  and `SNSequate`. The difference in equated scores shrinks with the sample size (about 1e-3 with
  600 examinees and 1e-5 or less with several thousand in our comparisons).
- In the counterbalanced design R `kequate` has a single weight; its standard errors are
  consistent with its equating function only when that weight is 1/2. flexpyequate has two
  weights (`counterbalance_weights`) and its standard errors hold for any of them.
- In the design with covariates R `kequate` (`"NEC"`) has no weight for the synthetic
  population and uses w = 1/2; flexpyequate's default is N₁ / (N₁ + N₂), as for
  post-stratification (`synthetic_weight=0.5` reproduces `kequate`).
- `kernel_equate()` selects bandwidths with both penalty terms of the book (`penalty_weight=1`);
  `kequate` uses the first term only by default (`penalty_weight=0` reproduces it).
- The BIC of `presmooth()` is −2 log L + p log N and the CAIC −2 log L + p (1 + log N), with N the
  number of examinees and p counting the intercept (Liu & Kolen, 2019, who add the penalties to
  the likelihood-ratio chi-square instead: a constant shift, the same chosen model). R's `BIC()` of
  the Poisson `glm`, which `equate` reports, uses the number of possible scores in place of N,
  so the two can choose different models. The likelihood-ratio rule of `select_presmoothing()`
  is `equate`'s; its `significance_level` is the level of each test (default 0.05), where
  `equate` by default lowers the level so that all tests together have the level 0.05.
- R `equate`'s circle-arc equating returns a curve that misses the end points when the middle
  point is far from the line through them, and (simplified arc) the form-X score itself when
  the middle point lies exactly on that line; flexpyequate raises an error in the first case
  and returns the line in the second. Below a low point that is not the bottom of the score
  scale, flexpyequate follows Livingston & Kim (2009) and joins the low point to the lowest
  possible scores (and a high point to the highest possible scores); `equate` continues the
  line through the two end points. For nominal weights, `equate` takes the ratio of the
  highest scores where flexpyequate takes the ratio of the numbers of items (`NominalWeights`); they
  agree for number-right scores.
- `standard_error_of_difference()` uses the delta method on the score probabilities for
  equipercentile equating (Moses & Zhang, 2011). `equate(..., standard_error="analytic")` uses
  Lord's (1982) formula, as R `equate` does, which is a little larger, so the two do not
  coincide exactly for equipercentile equating against the identity.
- R `equate::bootstrap` returns bias and RMSE only with a criterion; without one, flexpyequate takes
  the function estimated from the whole sample as the criterion. `equate::composite` accepts
  weights that do not sum to 1; `average_equatings()` requires that they do, and has no symmetric
  weights.
- `SNSequate::BB.smooth(nparm = 4)` computes the variance with the divisor N − 1,
  `presmooth_beta_binomial()` with N, so the parameters differ slightly (2e-4 with 4000
  examinees). `betafunctions::HB.beta.tp.fit` returns the four-moment solution even when a limit
  of the true score is outside [0, 1]; flexpyequate then fits three moments (Hanson, 1991), as
  `BB.smooth` does.

- The Bayesian nonparametric models have no counterpart on CRAN (`SNSequate::BNP.eq` is an empty
  stub there), so they are checked against theory and simulated data only. They differ from
  the articles in documented points: `dirichlet_process_equate()` integrates the posterior
  distribution of the equated score numerically, where Karabatsos & Walker (2009) describe a
  sampling procedure that leaves out its continuous part; `latent_equate()` uses the
  conditional distributions of the model in three steps of the sampler where the appendix of
  Varas, González & Quintana (2020) prints other formulas, takes the two outer thresholds as
  infinite, and by default places a score at the midpoint of its interval (`position="left"`
  gives the printed formula).
## References

- Kolen, M. J., & Brennan, R. L. (2014). *Test equating, scaling, and linking* (3rd ed.). Springer.
- von Davier, A. A., Holland, P. W., & Thayer, D. T. (2004). *The kernel method of test equating*.
  Springer.
- Holland, P. W., & Thayer, D. T. (2000). Univariate and bivariate loglinear models for discrete
  test score distributions. *Journal of Educational and Behavioral Statistics, 25*, 133–183.
- Hanson, B. A. (1991). *Method of moments estimates for the four-parameter beta compound
  binomial model and the calculation of classification consistency indexes* (ACT Research
  Report 91-5). American College Testing.
- Lord, F. M. (1965). A strong true-score theory, with applications. *Psychometrika, 30*(3),
  239–270.
- Babcock, B., Albano, A., & Raymond, M. (2012). Nominal weights mean equating: A method for
  very small samples. *Educational and Psychological Measurement, 72*, 608–628.
- Kim, S., von Davier, A. A., & Haberman, S. (2008). Small-sample equating using a synthetic
  linking function. *Journal of Educational Measurement, 45*, 325–342.
- Livingston, S. A., & Kim, S. (2009). The circle-arc method for equating in small samples.
  *Journal of Educational Measurement, 46*, 330–343.
- Dorans, N. J., & Holland, P. W. (2000). Population invariance and the equatability of tests:
  Basic theory and the linear case. *Journal of Educational Measurement, 37*(4), 281–306.
- Moses, T., & Zhang, W. (2011). Standard errors of equating differences: Prior developments,
  extensions, and simulations. *Journal of Educational and Behavioral Statistics, 36*(6),
  779–803.
- Wiberg, M., & Bränberg, K. (2015). Kernel equating under the non-equivalent groups with
  covariates design. *Applied Psychological Measurement, 39*(5), 349–361.
- Karabatsos, G., & Walker, S. G. (2009). A Bayesian nonparametric approach to test equating.
  *Psychometrika, 74*(2), 211–232.
- Varas, I. M., González, J., & Quintana, F. A. (2020). A Bayesian nonparametric latent approach
  for score distributions in test equating. *Journal of Educational and Behavioral Statistics,
  45*(6), 639–666.
- Albano, A. D. (2016). equate: An R package for observed-score linking and equating. *Journal of
  Statistical Software, 74*(8).
- Andersson, B., Bränberg, K., & Wiberg, M. (2013). Performing the kernel method of test equating
  with the package kequate. *Journal of Statistical Software, 55*(6).
- González, J. (2014). SNSequate: Standard and nonstandard statistical models and methods for test
  equating. *Journal of Statistical Software, 59*(7).

## License

MIT
