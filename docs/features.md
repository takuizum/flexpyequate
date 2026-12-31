# Features

English | [日本語](features.ja.md)

What flexpyequate can do, by topic. The last column says what each feature is checked against:
an R package, an independent R implementation of the published formulas, or, where R offers
nothing to compare with, theoretical values and simulated data
(see [accuracy and validation](accuracy.md)). The [user guide](guide.md) shows how to use each
feature and the [API reference](reference.md) lists the arguments.

## Score distributions and designs

| Feature | Details | Checked against |
|---|---|---|
| Score distributions | `ScoreDistribution` and `BivariateScoreDistribution` from one score per examinee or from frequency tables; equally spaced scores with any increment; moments; percentile ranks and percentiles as defined by Kolen & Brennan (2014) | R `equate` |
| Equivalent groups | Two score distributions, one per form | R `equate` |
| Single group | One bivariate distribution of the two forms | R `equate` |
| Non-equivalent groups with an anchor test | Two bivariate distributions, each of a form and the anchor; internal or external anchor | R `equate` |
| Counterbalanced design; covariates in place of an anchor test | Kernel equating only (below) | R `kequate` |

## Equating methods

| Feature | Details | Checked against |
|---|---|---|
| Mean and linear equating | `equate(x, y, method="mean")`, `method="linear"`, with population or sample standard deviations (`ddof`) | R `equate` |
| Equipercentile equating | `method="equipercentile"`, including distributions with zero frequencies and score increments other than 1 | R `equate`; independent R implementation |
| Linear methods with an anchor test | `"tucker"`, `"levine_observed"`, `"levine_true"`, `"braun_holland"`, `"chained_linear"`; synthetic population weights | R `equate`; independent R implementation |
| Equipercentile methods with an anchor test | `"frequency_estimation"` (post-stratification) and `"chained_equipercentile"`, also on presmoothed joint distributions | R `equate`; independent R implementation |
| Nominal weights mean equating | `"nominal_weights"` or `NominalWeights(...)` (Babcock, Albano & Raymond, 2012) | R `equate`; independent R implementation |
| Circle-arc equating | `"circle_arc"` or `CircleArc(...)` (Livingston & Kim, 2009) in every design: simplified or symmetric arc, end points at the ends of the score range or given, middle point with an anchor test from six methods | R `equate`; independent R implementation; the numerical example of the article |
| Average with the identity | `identity_weight`: the synthetic function of Kim, von Davier & Haberman (2008), for every method | R `equate` |
| Scores between the possible scores | `transform()` of every result that defines it | R `equate` |

## Presmoothing

| Feature | Details | Checked against |
|---|---|---|
| Log-linear models | `presmooth()`: polynomial models for one score, and for the joint distribution of two scores with cross terms | R `glm`, `equate` |
| Indicator terms | Extra terms for particular scores or sets of scores (`indicators`), and terms for covariate levels (`additional_terms`) | R `glm`, `equate` |
| Fit statistics | Likelihood-ratio, Pearson and Freeman–Tukey chi-squares, AIC, BIC, CAIC, Freeman–Tukey residuals | R `glm`, `equate`, `kequate` |
| Choice of the model | `compare_presmoothing()` and `select_presmoothing()`: AIC, BIC, CAIC, or sequential likelihood-ratio tests | R `glm`, `equate`; simulated data |
| Check of a bivariate model | `conditional_moments()`: moments of one score given the other, observed and fitted | R `kequate` |
| Four-parameter beta binomial model | `presmooth_beta_binomial()`: method of moments (Hanson, 1991), three moments when four give no valid solution, Lord's k given directly or through a reliability | R `betafunctions`, `SNSequate`; theory |

## Kernel equating

| Feature | Details | Checked against |
|---|---|---|
| Designs | `kernel_equate()` for equivalent groups, single group, counterbalanced, and the anchor-test designs (chained and post-stratification) | R `kequate`, `SNSequate`; independent R implementation |
| Covariates in place of an anchor test | `design="covariates"` (Wiberg & Bränberg, 2015) | R `kequate`; independent R implementation |
| Kernels | Gaussian, logistic and uniform (Lee & von Davier, 2011) in every design | R `kequate`, `SNSequate`; independent R implementation |
| Bandwidths | The penalty of von Davier, Holland & Thayer (2004) with one or both terms, given values; for the Gaussian kernel also the rule of thumb, double smoothing and the leave-one-out criterion of R `kequate` | R `kequate`, `SNSequate`; independent R implementation |
| Standard errors | Standard error of equating in every design, with or without presmoothing | R `kequate`; independent R implementation with finite differences |
| Linear version and differences | Linear kernel equating; standard error of the difference between two kernel equating functions | R `kequate` |
| Diagnostics | Percent relative error of the first ten moments | R `kequate` |

## Standard errors and evaluation

| Feature | Details | Checked against |
|---|---|---|
| Analytic standard errors | `equate(..., standard_error="analytic")`: delta method for mean, linear, Tucker, Levine, chained linear and Braun–Holland equating, distribution-free or under normality (`"analytic_normal"`); Lord's (1982) formula for equipercentile equating of equivalent groups | R `equate`; independent R implementation |
| Analytic standard errors of the small-sample methods | Nominal weights, circle-arc equating and `identity_weight` | Theory and simulated data (R has none) |
| Bootstrap standard errors | `standard_error=Bootstrap(...)` for every method of `equate()` | R `equate` (statistical agreement); the analytic values |
| Bootstrap bias and RMSE | `Bootstrap(criterion=...)` | R `equate` |
| Difference between two methods | `standard_error_of_difference()`: delta method for the methods that depend on moments, and for equipercentile equating of equivalent groups (Moses & Zhang, 2011); bootstrap for any pair | Theory and simulated data; R `equate` (bootstrap) |
| Population invariance | `population_invariance()`: RMSD and REMSD of Dorans & Holland (2000) | The formulas written out in R; the closed forms of the article |
| Averages and chains | `average_equatings()`, `compose_equatings()` | R `equate` |

## Bayesian nonparametric equating

Both methods are for equivalent groups.

| Feature | Details | Checked against |
|---|---|---|
| Independent Dirichlet processes | `dirichlet_process_equate()` (Karabatsos & Walker, 2009): posterior mean, median and credible interval of the equated score by numerical integration; normal base distributions, or base distributions that spread each score over its interval | Theory and simulated data (no implementation in R) |
| Latent mixture model | `latent_equate()` (Varas, González & Quintana, 2020): a Dirichlet process mixture of normals behind the scores, fitted with a Gibbs sampler; equated scores, standard errors, convergence diagnostics | Theory and simulated data (no implementation in R) |

## Not yet supported

- Equating that needs item parameters (IRT true-score and observed-score equating, scale
  linking): use [flexpyirt](https://github.com/takuizum/flexpyirt).
- Cubic-spline postsmoothing of the equipercentile function.
- The Epanechnikov kernel and adaptive kernels for kernel equating.
- Analytic standard errors of the equipercentile methods with an anchor test (frequency
  estimation and chained equipercentile equating) and of equipercentile equating in the single
  group design: the bootstrap is available.
- The two-parameter beta binomial model, and the classification consistency indexes that go
  with the strong true-score model.
- The Bayesian nonparametric model with covariates (González, Barrientos & Quintana, 2015) and
  the bivariate Bernstein polynomial model of Karabatsos & Walker (2009); Bayesian
  nonparametric equating in designs other than equivalent groups.
- Raw-to-scale conversion tables.
- Plots: the library returns arrays and DataFrames and draws nothing.

## Related packages

- [flexpyirt](https://pypi.org/project/flexpyirt/): item response theory, including IRT
  equating and scale linking.
- [flexpyctt](https://pypi.org/project/flexpyctt/): classical test theory analyses that need no
  fitted model.

flexpyequate depends on neither of them.
