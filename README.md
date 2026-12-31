# flexpyequate

[![PyPI](https://img.shields.io/pypi/v/flexpyequate)](https://pypi.org/project/flexpyequate/)
[![Python](https://img.shields.io/pypi/pyversions/flexpyequate)](https://pypi.org/project/flexpyequate/)
[![CI](https://github.com/takuizum/flexpyequate/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/takuizum/flexpyequate/actions/workflows/ci.yml)
[![Docs](https://github.com/takuizum/flexpyequate/actions/workflows/docs.yml/badge.svg?branch=main)](https://takuizum.github.io/flexpyequate/)
[![License](https://img.shields.io/pypi/l/flexpyequate)](https://github.com/takuizum/flexpyequate/blob/main/LICENSE)

English | [日本語](https://github.com/takuizum/flexpyequate/blob/main/README.ja.md)

flexpyequate is a Python library for equating test scores. Given the score distributions of
two test forms, it finds the function that puts scores of form X on the scale of form Y.

- **Checked against R**: every method is compared numerically with R `equate`, `kequate`,
  `SNSequate` and `betafunctions`, and with independent implementations of the published
  formulas. The few features that R does not offer are checked against theoretical values and
  simulated data ([accuracy and validation](https://takuizum.github.io/flexpyequate/accuracy/)).
- **Light**: it depends on NumPy, SciPy and pandas only.
- **Scope**: observed-score equating of score distributions. Equating that needs item
  parameters (IRT true-score and observed-score equating, scale linking) is in
  [flexpyirt](https://github.com/takuizum/flexpyirt).

> Under development (0.x). The public API may change before 1.0.0.

**Documentation: <https://takuizum.github.io/flexpyequate/>**

## Installation

Python 3.12 or later.

```bash
pip install flexpyequate  # or: uv add flexpyequate
```

## Basic usage

Two forms were taken by equivalent groups. Build a score distribution for each form and equate
form X to form Y:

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

result.transform([1.5, 2.5])  # scores between the possible scores: 2.1667, 3.5
result.moments  # mean, sd, skewness, kurtosis of X, Y and the equated scores
```

**Standard errors** come with the result when asked for, analytic or by the bootstrap:

```python
linear = fe.equate(x, y, method="linear", standard_error="analytic")
linear.slope, linear.intercept  # 1.1183, 0.4667
print(linear.table)
#    score   equated       see
# 0    0.0  0.466700  0.469429
# 1    1.0  1.584958  0.397961
# 2    2.0  2.703216  0.413284
# 3    3.0  3.821474  0.507600
# 4    4.0  4.939732  0.647251
```

**Kernel equating** takes distributions presmoothed with a log-linear model:

```python
smooth_x = fe.presmooth(x, degree=2)  # log-linear model with the powers x^1 and x^2
smooth_y = fe.presmooth(y, degree=2)
kernel = fe.kernel_equate(smooth_x, smooth_y)  # Gaussian kernel, penalty bandwidths
print(kernel.table)
#    score   equated       see
# 0    0.0  0.318299  0.446333
# 1    1.0  1.642881  0.508739
# 2    2.0  2.827185  0.464431
# 3    3.0  3.791399  0.399364
# 4    4.0  4.476717  0.273583
kernel.bandwidth_x, kernel.bandwidth_y  # 0.5083, 0.4859
```

The other designs take a `BivariateScoreDistribution`: one for a single group that took both
forms, two for non-equivalent groups with an anchor test. The
[user guide](https://takuizum.github.io/flexpyequate/guide/) goes through each design and method with data.

## What you can do

| | What is available | Guide |
|---|---|---|
| **Designs** | Equivalent groups, single group, non-equivalent groups with an anchor test (internal or external); for kernel equating also the counterbalanced design and covariates in place of an anchor test | [score distributions](https://takuizum.github.io/flexpyequate/guide/#2-score-distributions), [equivalent groups](https://takuizum.github.io/flexpyequate/guide/#3-equivalent-groups), [single group](https://takuizum.github.io/flexpyequate/guide/#5-single-group), [anchor test](https://takuizum.github.io/flexpyequate/guide/#6-non-equivalent-groups-with-an-anchor-test) |
| **Equating methods** | Mean, linear and equipercentile equating; Tucker, Levine, Braun–Holland and chained linear equating; frequency estimation and chained equipercentile equating | [equivalent groups](https://takuizum.github.io/flexpyequate/guide/#3-equivalent-groups), [anchor test](https://takuizum.github.io/flexpyequate/guide/#6-non-equivalent-groups-with-an-anchor-test) |
| **Small samples** | Nominal weights mean equating, circle-arc equating, averaging with the identity | [small samples](https://takuizum.github.io/flexpyequate/guide/#methods-for-small-samples) |
| **Presmoothing** | Polynomial log-linear models for one score or two, with fit statistics and model choice; the four-parameter beta binomial model | [log-linear presmoothing](https://takuizum.github.io/flexpyequate/guide/#8-log-linear-presmoothing), [beta binomial model](https://takuizum.github.io/flexpyequate/guide/#the-four-parameter-beta-binomial-model) |
| **Kernel equating** | Gaussian, logistic and uniform kernels in six designs; bandwidths chosen by the penalty, a rule of thumb, double smoothing or cross-validation, or given; standard errors, linear version, percent relative error | [kernel equating](https://takuizum.github.io/flexpyequate/guide/#9-kernel-equating), [covariates](https://takuizum.github.io/flexpyequate/guide/#covariates-in-place-of-an-anchor-test) |
| **Standard errors** | Analytic (delta method) and bootstrap standard errors of equating; bootstrap bias and RMSE | [standard errors](https://takuizum.github.io/flexpyequate/guide/#7-standard-errors-of-equating) |
| **Evaluation** | Standard error of the difference between two methods, population invariance, averages and chains of equating functions | [evaluation](https://takuizum.github.io/flexpyequate/guide/#11-evaluating-equating-functions) |
| **Bayesian nonparametric equating** | Independent Dirichlet processes; a latent mixture model fitted with a Gibbs sampler (equivalent groups) | [Bayesian nonparametric equating](https://takuizum.github.io/flexpyequate/guide/#10-bayesian-nonparametric-equating) |

The [features](https://takuizum.github.io/flexpyequate/features/) page lists everything in detail, with what each feature is checked
against and what is not supported yet.

Two related packages: [flexpyirt](https://pypi.org/project/flexpyirt/), for item response
theory, including IRT equating and scale linking, and
[flexpyctt](https://pypi.org/project/flexpyctt/), for classical test theory. flexpyequate
depends on neither.

## Documentation

- [User guide](https://takuizum.github.io/flexpyequate/guide/) — score distributions, each design and method, standard errors,
  presmoothing, kernel equating, and how to read the results
- [Features](https://takuizum.github.io/flexpyequate/features/) — everything flexpyequate can do, by topic
- [Theory](https://takuizum.github.io/flexpyequate/theory/) — the definitions and formulas of the methods and of their standard
  errors, in brief
- [API reference](https://takuizum.github.io/flexpyequate/reference/) — public classes and functions and their arguments
- [Accuracy and validation](https://takuizum.github.io/flexpyequate/accuracy/) — how results are checked against R, tolerances,
  known differences from the R packages
- [For R users](https://takuizum.github.io/flexpyequate/r-users/) — functions and arguments of `equate`, `kequate`, `SNSequate` and
  `betafunctions` and their flexpyequate counterparts

Every document is also available in Japanese ([日本語サイト](https://takuizum.github.io/flexpyequate/ja/)).

## Citation

If you use flexpyequate in research, please cite it with the version you used; see
[citing flexpyequate](https://takuizum.github.io/flexpyequate/citation/) for APA and BibTeX entries.

## Feedback

Bug reports and questions are welcome on
[GitHub Issues](https://github.com/takuizum/flexpyequate/issues).

## License

MIT
