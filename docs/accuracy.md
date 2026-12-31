# Accuracy and validation

English | [日本語](accuracy.ja.md)

How flexpyequate's results are checked, how closely they agree with the R packages, and where
flexpyequate deliberately differs from them.

## How results are checked

flexpyequate is implemented from the published formulas, not translated from R. R serves as an
independent reference, in one of two ways for each feature:

- **Comparison with R.** Whenever an R package offers the feature, reference values are
  computed with it and stored with the source code; the test suite compares against them on
  every change. The packages are `equate` 2.0.9, `kequate` 1.6.4, `SNSequate` 1.3.5 and
  `betafunctions` 2.0.0, run under R 4.5.2 and 4.6.2, and `glm` of R itself for the log-linear
  models. Where a package rounds, stops its iterations early or departs from the published
  formula (see [below](#known-differences-from-the-r-packages)), the formulas are also written
  out in R independently of the package, without rounding and with strict tolerances, and
  flexpyequate is compared with both.
- **Theory and simulated data.** Where R has nothing to compare with, the tests use closed
  forms, special cases and limits, numerical examples printed in the articles, a delta method
  written out with numerical derivatives over all cell probabilities, and data simulated from
  a known population. These features are listed in
  [a section of their own](#features-without-a-reference-in-r).

The data are the data sets that come with `equate` (`ACTmath`: two forms of 40 items taken by
equivalent groups; `KBneat`: two forms of 36 items with an internal anchor of 12 items) and
simulated data with fixed seeds: forms of different length, score increments other than 1,
distributions with zero frequencies, external anchors, unequal sample sizes, and covariates.

A feature is listed in [Features](features.md) only after these tests pass.

## Tolerances

The largest differences allowed by the tests (absolute unless stated). The measured differences
in the next section are usually far smaller.

| Quantity | Reference | Tolerance |
|---|---|---|
| Moments; mean and linear equated scores, slope, intercept | `equate` | 1e-10 |
| Percentile ranks | `equate` | 1e-12 |
| Equipercentile equated scores | independent R implementation | 1e-10 |
| Equipercentile equated scores | `equate` | 1e-7 |
| Anchor-test linear methods: slope, intercept, synthetic means and standard deviations | `equate`; independent R implementation | 1e-10 |
| Frequency estimation and chained equipercentile equated scores | independent R implementation | 1e-10 |
| Frequency estimation and chained equipercentile equated scores | `equate` | 5e-7 |
| Presmoothed frequencies (relative) | `glm` with a strict convergence criterion | 1e-8 |
| Chi-squares, log-likelihood, AIC (relative) | `glm` | 1e-7 |
| Equipercentile equating of presmoothed distributions | `equate` | 1e-5 |
| Kernel equating: continuized distribution functions and densities | `kequate`; independent R implementation | 1e-12 |
| Kernel equated scores, all designs and kernels | independent R implementation | 1e-9 |
| Kernel equated scores, all designs and kernels | `kequate` | 1e-6 |
| Kernel standard errors of equating (relative) | `kequate`; independent R implementation | 1e-6 |
| Percent relative error | `kequate` | 1e-5 |
| Penalty bandwidths | `kequate`; independent R implementation | 1e-6 |
| Analytic standard errors of linear and chained linear equating (relative) | `equate` | 1e-10 |
| Analytic standard errors of all moment methods (relative) | independent R implementation | 1e-8 |
| Lord's standard error of equipercentile equating | `equate` | 1e-6 |
| Bootstrap standard errors, 2000 replications (relative): each score; mean over scores | `equate` | 0.12; 0.06 (statistical) |
| Nominal weights and circle-arc equated scores | `equate`; independent R implementation | 1e-10; 1e-9 |
| Beta binomial parameters (relative) | `betafunctions` | 1e-10 |

The comparisons with `kequate` in this table call it with the sample sizes multiplied by 1e8,
which removes its variance factor (see below). The ordinary call is compared as well, with
tolerances that cover the factor: 5e-3 for equated scores and 1e-3 (relative) for standard
errors.

## Measured agreement

The largest difference found over all cases of each kind.

| Quantity | Reference | Largest difference |
|---|---|---|
| Analytic standard error of linear equating, equivalent groups (relative) | `equate` | 1.9e-14 |
| Analytic standard error of chained linear equating (relative) | `equate` | 3.6e-15 |
| Delta-method standard errors of all moment methods (relative) | independent R implementation | 4.3e-10 |
| Lord's standard error of equipercentile equating | `equate` | 1.4e-7 |
| Bootstrap standard error, linear methods (relative, worst score) | `equate` | 0.054 |
| Bootstrap standard error, equipercentile methods, percentile ranks 2–98 (relative, worst score) | `equate` | 0.074 |
| Kernel equated scores; standard errors (relative), `kequate`'s own tolerance included | `kequate` | 2e-7; 1e-8 |
| Logistic and uniform kernels: equated scores; standard errors (relative) | independent R implementation | 4.4e-11; 1.3e-9 |
| Logistic and uniform kernels: equated scores; standard errors (relative) | `kequate` | 5.5e-7; 1.5e-7 |
| Penalty bandwidths, logistic and uniform kernels | `kequate`; `SNSequate` | 1.3e-8; 6.6e-9 |
| Double-smoothing; cross-validation bandwidths | `kequate` | 1.8e-8; 2.6e-7 |
| Rule-of-thumb bandwidth (relative) | `kequate` | 2.5e-13 |
| Kernel equating with covariates: equated scores; standard errors (relative) | independent R implementation | 9.1e-14; 7.3e-10 |
| Kernel equating with covariates: equated scores; standard errors (relative) | `kequate` | 2.3e-7; 3.7e-8 |
| Nominal weights: intercept, synthetic means, equated scores | `equate` | 5.3e-14 |
| Circle-arc equated scores | `equate` | 1.8e-12 |
| Average with the identity: linear methods; equipercentile methods | `equate` | 5.7e-14; 7.2e-8 |
| Presmoothed frequencies (relative): one score; with indicator terms; two scores | `glm` | 1.9e-10; 1.4e-10; 3.5e-10 |
| Chi-squares and AIC (relative) | `glm` | 1.1e-11 |
| Model chosen by AIC, BIC, CAIC and the likelihood-ratio rule | `equate`; by hand in R | identical in all cases |
| Freeman–Tukey residuals | `kequate` | 1.4e-10 |
| Conditional moments of a joint distribution (relative): observed; fitted | `kequate` | 1.3e-13; 1.4e-11 |
| Weighted averages of equating functions | `equate` | 2.9e-8 |
| Chains: linear links only; with equipercentile links | `equate` | 5.0e-14; 1.1e-8 |
| RMSD and REMSD: mean and linear; equipercentile equating | formulas written out in R | 1.7e-15; 4.2e-9 |
| Beta binomial parameters from four moments (relative) | `betafunctions` | 1.4e-13 |
| Beta binomial parameters (relative); fitted probabilities | `SNSequate` | 3.7e-7; 1.3e-8 |

**Bootstrap agreement with R is statistical, not numerical.** The random number generators of
R and NumPy differ, so the two bootstrap standard errors are two Monte Carlo estimates of the
same quantity; with 2000 replications each, their ratio has a standard deviation of about 2.2%
at each score. The bootstrap is also checked against the analytic standard errors, and by a
test that writes the resampling out and reproduces the result from the same seed to rounding
error.

## Features without a reference in R

| Feature | How it is checked |
|---|---|
| Analytic standard error of nominal weights mean equating | Closed form; delta method with numerical derivatives over all cell probabilities; simulation from known populations; bootstrap |
| Analytic standard error of circle-arc equating | Derivative of the arc against finite differences; closed form for equivalent groups; delta method with numerical derivatives; simulation (within 1.2% for the simplified and 2.1% for the symmetric arc, 3000 samples); bootstrap |
| Standard error with `identity_weight` | The exact identity: (1 − weight) times the standard error without it |
| Circle-arc equating with given end points | The numerical example of Livingston & Kim (2009) |
| Analytic standard error of the difference between two methods | Zero for a method against itself; equal to the standard error against the identity; closed form for linear against mean equating; delta method with numerical derivatives (37 pairs of methods in three designs, within 2e-5); simulation (within 6%, 4000 samples); the bootstrap |
| Population invariance | The closed forms of Dorans & Holland (2000) for parallel linear functions; a hand-computed example |
| Four-parameter beta binomial model | Fitted probabilities against numerical integration of the model (3.7e-16); recovery of the parameters of a model distribution |
| Equating with independent Dirichlet processes | The integral against adaptive quadrature (below 1e-7) and simulation; the posterior distribution function against 40,000 simulated draws (within 0.012); large precisions give the mean, linear and equipercentile equating of `equate()` (1.3e-7 and 9.9e-8 at a precision of 1e10) |
| Latent mixture model | Each conditional distribution of the sampler against the numerically normalised density; a joint-distribution test of the whole sampler (Geweke, 2004); recovery of the category probabilities and of the latent equating function from simulated data (normal and bimodal latent distributions, 1500 examinees per form); the same data for both forms give the identity |

## Known differences from the R packages

Where a package departs from the published formula, flexpyequate follows the formula. The
argument that reproduces the R result is given where there is one.

### `equate`

- **Variances.** `equate` divides variances by N − 1; flexpyequate uses the population form of
  Kolen & Brennan (2014) by default. Pass `ddof=1` to reproduce `equate`'s linear equating.
- **Mean equating.** `equate`'s `type = "mean"` multiplies scores by the ratio of the two
  score ranges; flexpyequate's mean equating always has slope 1. The two agree for forms with
  the same score range.
- **Percentile rank 0 or 100.** Where a form-X score has percentile rank exactly 0 or 100,
  flexpyequate returns the mean of the upper and lower percentiles of form Y, as defined by
  Kolen & Brennan; `equate` returns the end of the form-Y range. The two differ only when
  nobody obtained the lowest (or highest) form-Y scores (for `ACTmath` at the score 0: 0.0
  instead of −0.5).
- **Rounding.** `equate` rounds percentile ranks to 10 decimals inside its equipercentile
  routine, which limits agreement of equated scores to about 1e-8.
- **Synthetic weights.** For the Braun–Holland and frequency-estimation methods `equate` mixes
  the two groups as counts, which changes the weight of the first group from w to
  wN₁ / (wN₁ + (1 − w)N₂) when the sample sizes differ. flexpyequate uses w itself; pass that
  effective weight as `synthetic_weight` to reproduce `equate`.
- **Standard errors of Tucker and Levine observed-score equating.** `equate` combines
  variances with the divisor N and quantities of its equating function, which uses N − 1. The
  relative difference is about 1/N (7.6e-4 at most in our comparisons); with all frequencies
  multiplied by 1e6 the two agree to 8.1e-10.
- **Standard error of equipercentile equating.** `equate`'s value has no score increment in
  it; flexpyequate multiplies by the increment of form Y, so the two differ for increments
  other than 1. `equate(..., standard_error="analytic")` is Lord's (1982) formula, as in
  `equate`; `standard_error_of_difference()` uses the delta method on the score probabilities
  (Moses & Zhang, 2011), which gives a slightly smaller value.
- **Standard errors that `equate` does not have.** Mean equating, the single-group design,
  Levine true-score equating, the Braun–Holland method, circle-arc equating and nominal
  weights: these are checked against the independent implementation or against theory.
- **Nominal weights.** `equate` takes the ratio of the highest possible scores where
  flexpyequate takes the ratio of the numbers of items (`NominalWeights`). They agree for
  number-right scores.
- **Circle arc.** Outside the end points `equate` continues the line through them;
  flexpyequate joins the end points to the ends of the score ranges, as Livingston & Kim
  (2009) describe. The two agree when the end points are the ends of the score ranges (the
  default). When the middle point is too far from the line through the end points, `equate`
  returns a curve that misses the end points and flexpyequate raises an error; when it lies
  exactly on that line, `equate`'s simplified arc returns the form-X score itself and
  flexpyequate returns the line.
- **BIC and CAIC.** The sample size in flexpyequate's BIC and CAIC is the number of examinees,
  as in Liu & Kolen (2019). The BIC that `equate` reports uses the number of possible scores
  instead, so the two can choose different models (for `ACTmath` form X with degrees 1 to 8,
  degree 6 and degree 4). `equate`'s CAIC counts one parameter more, which does not change the
  chosen model.
- **Likelihood-ratio rule.** `significance_level` of `select_presmoothing()` is the level of
  each test (default 0.05); `equate` by default lowers the level so that all tests together
  have the level 0.05 (0.0073 for eight models). Pass that level to reproduce `equate`.
- **Bootstrap bias and RMSE.** `equate::bootstrap` returns them only with a criterion; without
  one, flexpyequate uses the function estimated from the whole sample.
- **Averages.** `equate::composite` accepts weights that do not sum to 1;
  `average_equatings()` requires that they do, and has no symmetric weights.

### `kequate`

- **Variance in the continuization.** `kequate` multiplies the variance by N / (N − 1);
  flexpyequate uses the variance of the score distribution itself, as von Davier, Holland &
  Thayer (2004) and `SNSequate` do. The difference in equated scores shrinks with the sample
  size (up to 1.2e-3 with about 600 examinees in our comparisons, 1e-5 with several thousand).
- **Root tolerance.** `kequate` solves for the equated score with a tolerance of 1e-6, which
  limits agreement to about that.
- **Counterbalanced design.** `kequate` has a single weight, and its standard errors are
  consistent with its equating function only when that weight is 1/2 (with a weight of 0.3
  they differ from a finite-difference standard error by up to 29% in our comparisons).
  flexpyequate has two weights (`counterbalance_weights`) and its standard errors hold for any
  of them.
- **Penalty.** `kernel_equate()` selects bandwidths with both penalty terms of the book
  (`penalty_weight=1`); `kequate` uses the first term only by default (`penalty_weight=0`
  reproduces it). `kequate`'s second term also counts scores at which the density has a local
  maximum; flexpyequate follows the book and `SNSequate`.
- **Bandwidth search.** `kequate` searches bandwidths below 4 with a local search;
  flexpyequate searches a grid first. The selected bandwidths agreed in all comparisons.
- **Cross-validation.** `bandwidth_method="cross_validation"` is `kequate`'s leave-one-out
  criterion over score points, not the split-sample cross-validation of Liang & von Davier
  (2014).
- **Covariates.** `kequate("NEC", ...)` has no weight for the synthetic population and uses
  w = 1/2. flexpyequate's default is N₁ / (N₁ + N₂), as for post-stratification; pass
  `synthetic_weight=0.5` to reproduce `kequate`.
- **Score scales.** `kequate` and `SNSequate` assume the scores 0, 1, 2, …; other score scales
  are checked by an equivariance test only.

### `SNSequate` and `betafunctions`

- **Beta binomial model.** `SNSequate::BB.smooth(nparm = 4)` computes the variance with the
  divisor N − 1, `presmooth_beta_binomial()` with N, so the parameters differ slightly (2e-4
  with 4000 examinees). `betafunctions::HB.beta.tp.fit` returns the four-moment solution even
  when a limit of the true score is outside [0, 1]; flexpyequate then fits three moments
  (Hanson, 1991), as `BB.smooth` does. `betafunctions::Lords.k` also uses the divisor N − 1.
- **Bayesian nonparametric models.** `SNSequate::BNP.eq` is an empty stub in the CRAN release,
  so these models have no reference in R. flexpyequate also differs from the articles in
  points described in the [user guide](guide.md#10-bayesian-nonparametric-equating).

## References

- Albano, A. D. (2016). equate: An R package for observed-score linking and equating. *Journal
  of Statistical Software, 74*(8).
- Andersson, B., Bränberg, K., & Wiberg, M. (2013). Performing the kernel method of test
  equating with the package kequate. *Journal of Statistical Software, 55*(6).
- Dorans, N. J., & Holland, P. W. (2000). Population invariance and the equatability of tests:
  Basic theory and the linear case. *Journal of Educational Measurement, 37*(4), 281–306.
- Geweke, J. (2004). Getting it right: Joint distribution tests of posterior simulators.
  *Journal of the American Statistical Association, 99*(467), 799–804.
- González, J. (2014). SNSequate: Standard and nonstandard statistical models and methods for
  test equating. *Journal of Statistical Software, 59*(7).
- Hanson, B. A. (1991). *Method of moments estimates for the four-parameter beta compound
  binomial model and the calculation of classification consistency indexes* (ACT Research
  Report 91-5). American College Testing.
- Kolen, M. J., & Brennan, R. L. (2014). *Test equating, scaling, and linking* (3rd ed.).
  Springer.
- Liang, T., & von Davier, A. A. (2014). Cross-validation: An alternative bandwidth selection
  method in kernel equating. *Applied Psychological Measurement, 38*, 281–295.
- Livingston, S. A., & Kim, S. (2009). The circle-arc method for equating in small samples.
  *Journal of Educational Measurement, 46*, 330–343.
- von Davier, A. A., Holland, P. W., & Thayer, D. T. (2004). *The kernel method of test
  equating*. Springer.

The other articles are listed in the [user guide](guide.md#references).
