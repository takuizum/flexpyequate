# User guide

English | [日本語](guide.ja.md)

How to describe score distributions, equate them and read the results with flexpyequate. The code
blocks on this page run top to bottom as one script. For the arguments of each function see the
[API reference](reference.md), and for the definitions and formulas [theory](theory.md).

1. [Setup and data](#1-setup-and-data)
2. [Score distributions](#2-score-distributions)
3. [Equivalent groups](#3-equivalent-groups)
4. [Reading the result](#4-reading-the-result)
5. [Single group](#5-single-group)
6. [Non-equivalent groups with an anchor test](#6-non-equivalent-groups-with-an-anchor-test)
7. [Standard errors of equating](#7-standard-errors-of-equating)
8. [Log-linear presmoothing](#8-log-linear-presmoothing)
9. [Kernel equating](#9-kernel-equating)
10. [Bayesian nonparametric equating](#10-bayesian-nonparametric-equating)
11. [Evaluating equating functions](#11-evaluating-equating-functions)
12. [Errors and warnings](#12-errors-and-warnings)
13. [Differences from the R packages](#13-differences-from-the-r-packages)

## 1. Setup and data

flexpyequate needs no configuration. Functions that draw random numbers take `rng` (a
`numpy.random.Generator` or an integer seed), so results can be reproduced.

The examples use simulated number-correct scores. Three data sets cover the three ways of
collecting data:

- **equivalent groups**: two random groups from one population, one takes form X and the other
  form Y;
- **single group**: the same examinees take both forms;
- **non-equivalent groups with an anchor test**: two groups that may differ in ability each take
  one form and a common anchor test.

```python
import warnings

import numpy as np

import flexpyequate as fe
from flexpyequate import errors

rng = np.random.default_rng(20261127)


def simulate_scores(ability, n_items, difficulty):
    """Number-correct scores on n_items items of the same difficulty."""
    p = 1.0 / (1.0 + np.exp(-(ability - difficulty)))
    return rng.binomial(n_items, p)


# Equivalent groups: 2000 examinees per form, 40 items each; form Y is easier.
x_scores = simulate_scores(rng.normal(0.0, 1.0, 2000), 40, 0.0)
y_scores = simulate_scores(rng.normal(0.0, 1.0, 2000), 40, -0.3)

# Single group: 1500 examinees take both forms.
ability = rng.normal(0.0, 1.0, 1500)
both_x = simulate_scores(ability, 40, 0.0)
both_y = simulate_scores(ability, 40, -0.3)

# Anchor test: population P takes form X, population Q (more able) takes form Y.
# Each form has 30 items of its own, and both groups take the same 10 anchor items.
ability_p = rng.normal(0.0, 1.0, 2000)
ability_q = rng.normal(0.3, 1.0, 1600)
x_unique = simulate_scores(ability_p, 30, 0.0)
x_anchor = simulate_scores(ability_p, 10, 0.0)
y_unique = simulate_scores(ability_q, 30, -0.2)
y_anchor = simulate_scores(ability_q, 10, 0.0)
```

## 2. Score distributions

Every equating function takes score distributions, not raw data. A score distribution is a set of
**possible scores**, equally spaced and increasing, with the frequency of each. Scores that nobody
obtained are part of it, with frequency zero.

### One score: `ScoreDistribution`

`from_scores` tabulates one score per examinee. Give the possible scores with `score_range`
(lowest and highest, `increment` apart; the increment is 1 by default) or with `scores`. Without
either, the observed range is used, which leaves out possible scores below the lowest and above
the highest observed score.

```python
x = fe.ScoreDistribution.from_scores(x_scores, score_range=(0, 40))
y = fe.ScoreDistribution.from_scores(y_scores, score_range=(0, 40))
print(x)
# ScoreDistribution(scores=0..40 by 1, n=2000, mean=19.8150, sd=8.8167)
```

`from_frequencies` takes a frequency table. Scores need not be integers, as long as they are
equally spaced.

```python
half_points = fe.ScoreDistribution.from_frequencies(
    scores=[0.0, 0.5, 1.0, 1.5, 2.0], frequencies=[3, 8, 12, 9, 4]
)
half_points.increment  # 0.5
```

Missing values are not allowed; drop them before building a distribution.

A distribution knows its moments, its percentile ranks and its percentiles.

```python
x.n_scores, x.n  # number of possible scores, sample size
x.mean, x.sd(), x.variance()  # population forms (divisor N)
x.sd(ddof=1)  # sample form (divisor N - 1)
x.skewness, x.kurtosis  # kurtosis is 3 for a normal distribution
x.probabilities, x.cumulative  # relative and cumulative relative frequencies

x.percentile_rank([20, 20.5])  # 0-100, also between possible scores
x.percentile([25, 50, 75])  # the inverse: scores at given percentile ranks
x.to_frame().head()  # score, frequency, probability, cumulative, percentile_rank
```

The percentile rank follows Kolen & Brennan (2014): a possible score $x_j$ stands for the interval
$[x_j - \delta/2,\ x_j + \delta/2)$, where $\delta$ is the score increment, and examinees are
taken to be spread evenly over it. At a possible score the percentile rank is therefore the
percentage below the score plus half the percentage at it. `percentile` is the inverse; where zero
frequencies make the cumulative distribution flat, it returns the middle of the flat stretch (the
mean of the upper and lower percentiles of Kolen & Brennan).

### Two scores: `BivariateScoreDistribution`

When the same examinees have two scores, their joint distribution is a
`BivariateScoreDistribution`. It is used for a single group (form X and form Y) and for an anchor
test (a form and the anchor).

```python
xy = fe.BivariateScoreDistribution.from_scores(both_x, both_y, x_range=(0, 40), y_range=(0, 40))
print(xy)
# BivariateScoreDistribution(x=0..40, y=0..40, n=1500, correlation=0.8832)

xy.x, xy.y  # the two marginal ScoreDistribution objects
xy.correlation, xy.covariance()
xy.frequencies.shape  # (41, 41): rows are X scores, columns are Y scores
xy.to_frame().head()  # long form: x_score, y_score, frequency, probability
```

For an anchor test, the form is the first variable and the **anchor is the second variable**.

```python
# External anchor: the anchor items do not count towards the form score.
xa = fe.BivariateScoreDistribution.from_scores(x_unique, x_anchor, x_range=(0, 30), y_range=(0, 10))
ya = fe.BivariateScoreDistribution.from_scores(y_unique, y_anchor, x_range=(0, 30), y_range=(0, 10))

# Internal anchor: the anchor items count towards the total score.
xa_internal = fe.BivariateScoreDistribution.from_scores(
    x_unique + x_anchor, x_anchor, x_range=(0, 40), y_range=(0, 10)
)
ya_internal = fe.BivariateScoreDistribution.from_scores(
    y_unique + y_anchor, y_anchor, x_range=(0, 40), y_range=(0, 10)
)
```

`BivariateScoreDistribution.from_frequencies(x_scores=..., y_scores=..., frequencies=...)` takes a
two-way table instead.

## 3. Equivalent groups

`equate(x, y, method=...)` equates form X to the scale of form Y. The design follows from what you
pass: two `ScoreDistribution` objects mean equivalent groups.

| `method` | Equating function |
|---|---|
| `"identity"` | $e_Y(x) = x$ |
| `"mean"` | $e_Y(x) = x - \mu_X + \mu_Y$ |
| `"linear"` | $e_Y(x) = \dfrac{\sigma_Y}{\sigma_X}(x - \mu_X) + \mu_Y$ |
| `"equipercentile"` (default) | $e_Y(x) = Q^{-1}(P(x))$ |

Here $\mu$ and $\sigma$ are means and standard deviations, $P$ is the percentile-rank function of
form X and $Q^{-1}$ the percentile function of form Y (section 2).

```python
mean = fe.equate(x, y, method="mean")
linear = fe.equate(x, y, method="linear")
equipercentile = fe.equate(x, y, method="equipercentile")

print(linear)
# EquatingResult(method='linear', design='equivalent_groups', slope=0.985374, intercept=2.888805, n_scores=41)
mean.slope, mean.intercept  # slope 1; the intercept is the difference of the means
```

Linear equating uses population standard deviations (divisor $N$) by default, as Kolen & Brennan
do. `ddof=1` uses the sample form (divisor $N - 1$), as R `equate` does.

```python
linear_sample = fe.equate(x, y, method="linear", ddof=1)
```

## 4. Reading the result

`equate()` returns an `EquatingResult`.

```python
equipercentile.table.head()  # conversion table: score (form X) and equated (form-Y equivalent)
equipercentile.scores, equipercentile.equated  # the same two columns as arrays

# Equate any form-X score, also between possible scores.
equipercentile.transform([19.5, 20.0])

# Mean, sd, skewness and kurtosis of X, of Y and of the equated X scores.
print(equipercentile.moments)
#               mean        sd  skewness  kurtosis
# x        19.815000  8.816676 -0.031222  2.182716
# y        22.414000  8.687727 -0.165331  2.257228
# equated  22.413024  8.682557 -0.164098  2.253566
```

After a successful equating the `equated` row of `moments` is close to the `y` row: the equated
form-X scores are distributed like form-Y scores. Mean equating matches the mean only, linear
equating the mean and the standard deviation, equipercentile equating the whole distribution as
far as the discreteness of the scores allows.

Other attributes say how the result was obtained.

| Attribute | Contents |
|---|---|
| `method`, `design` | The method, and `"equivalent_groups"`, `"single_group"` or `"nonequivalent_groups"` |
| `x`, `y` | The `ScoreDistribution` objects that were equated |
| `slope`, `intercept` | Coefficients of a linear method; `None` for the equipercentile methods |
| `ddof` | The `ddof` that was used |
| `see`, `standard_error_method` | Standard errors, and how they were obtained (section 7); `None` unless they were asked for |
| `n_replications`, `bootstrap_mean`, `bootstrap_bias`, `bootstrap_rmse` | Number of bootstrap samples, and the mean, bias and root mean squared error over them (sections 7 and 11); `None` without the bootstrap |
| `method_options` | The object that specified the method (`CircleArc`, `NominalWeights`, `LevineObserved`, `LevineTrue`); `None` for a method without options |
| `details` | What the method used, in an object of its own for each method (sections 6): synthetic weight, regression slopes, synthetic moments, anchor distributions, the points of a circle arc; `None` for a method without such values |
| `identity_weight` | Weight of the identity function, if the result was averaged with it (section 6); `None` otherwise |

For equipercentile equating, `transform` gives a score more than half an increment below the
lowest possible form-X score the form-Y equivalent of percentile rank 0, and a score half an
increment or more above the highest one that of percentile rank 100.

## 5. Single group

Pass one `BivariateScoreDistribution` and no `y`. The two margins are equated with the same four
methods as for equivalent groups.

```python
single = fe.equate(xy, method="equipercentile")
single.design  # 'single_group'
single_linear = fe.equate(xy, method="linear")
single_linear.slope, single_linear.intercept
```

The equating function is computed from the margins exactly as for equivalent groups. The joint
distribution matters for the standard errors (section 7), because the two scores come from the
same examinees.

## 6. Non-equivalent groups with an anchor test

Pass two `BivariateScoreDistribution` objects: form X with the anchor in the population that took
form X, and form Y with the anchor in the population that took form Y. Both need the same
possible anchor scores.

| `method` | Kind | Uses `synthetic_weight` |
|---|---|---|
| `"tucker"` | linear | yes |
| `LevineObserved(anchor=...)` | linear | yes |
| `LevineTrue(anchor=...)` | linear | no |
| `"braun_holland"` | linear | yes |
| `"chained_linear"` | linear | no |
| `"frequency_estimation"` | equipercentile | yes |
| `"chained_equipercentile"` | equipercentile | no |
| `"nominal_weights"` or `NominalWeights(...)` | mean (small samples) | yes |
| `"circle_arc"` or `CircleArc(...)` | circle arc (small samples) | through its middle point |

A method without options is a string. A method with options is an object (`fe.LevineObserved`,
`fe.LevineTrue`, `fe.NominalWeights`, `fe.CircleArc`); `"nominal_weights"` and `"circle_arc"` are
short for the objects with their default options. What a method used is in `details` of the
result.

### Linear methods

The Tucker, Levine observed-score and Braun–Holland methods equate linearly in a **synthetic
population** that mixes the two populations with weights $w_1$ (the population that took form X)
and $w_2 = 1 - w_1$. By default the weights are proportional to the sample sizes; set $w_1$ with
`synthetic_weight`.

```python
tucker = fe.equate(xa, ya, method="tucker")
tucker.slope, tucker.intercept
tucker.details.synthetic_weight  # 2000 / (2000 + 1600)
tucker.details.gamma  # (gamma_1, gamma_2): regression slopes of the form score on the anchor score
print(tucker.details.synthetic_moments)  # mean and sd of X and Y in the synthetic population
#         mean        sd
# x  15.719047  6.693560
# y  17.697187  6.407046

# The population that took form X as the synthetic population:
tucker_p = fe.equate(xa, ya, method="tucker", synthetic_weight=1.0)
```

The Levine methods need to know whether the anchor is part of the score, so they are given as
objects: `fe.LevineObserved(anchor=...)` and `fe.LevineTrue(anchor=...)`. Use `anchor="internal"`
when the anchor items count towards the total score (the first variable then includes them) and
`anchor="external"` when the anchor is scored separately.

```python
levine = fe.equate(xa, ya, method=fe.LevineObserved(anchor="external"))
levine_internal = fe.equate(xa_internal, ya_internal, method=fe.LevineObserved(anchor="internal"))
levine_true = fe.equate(xa, ya, method=fe.LevineTrue(anchor="external"))
levine.method, levine.method_options  # 'levine_observed', LevineObserved(anchor='external')
```

The Braun–Holland method takes the means and standard deviations of X and Y from the
synthetic distributions of frequency estimation (below) and equates linearly. Chained linear
equating equates X to the anchor in the first population and the anchor to Y in the second; it
has no synthetic population.

```python
braun_holland = fe.equate(xa, ya, method="braun_holland")
chained_linear = fe.equate(xa, ya, method="chained_linear")
```

### Equipercentile methods

Frequency estimation (post-stratification) estimates the distributions of X and of Y in the
synthetic population, assuming that the distribution of each form given the anchor score is the
same in both populations, and equates them by the equipercentile method. Chained equipercentile
equating equates X to the anchor in the first population and the anchor to Y in the second.

```python
frequency_estimation = fe.equate(xa, ya, method="frequency_estimation")
frequency_estimation.x  # distribution of X in the synthetic population
frequency_estimation.details.synthetic_moments

chained = fe.equate(xa, ya, method="chained_equipercentile")
chained.details.anchor_distributions  # the anchor in the two populations
```

For frequency estimation, `x` and `y` of the result are the synthetic distributions (their total
frequency is $N_1 + N_2$). For every other anchor-test method they are form X in the population
that took it and form Y in the population that took it.

Frequency estimation and the Braun–Holland method need every anchor score in both populations.
If an anchor score was observed in one population only, that part of the other population is left
out and a `SparseDataWarning` is issued. Presmoothing the joint distributions (section 8) avoids
this, and is the usual practice with the equipercentile methods anyway.

### Methods for small samples

With small samples a method that estimates little can be better than one that follows the data
closely. Three such methods are available.

- **Nominal weights mean equating** (Babcock, Albano & Raymond, 2012) is Tucker mean equating
  with the regression slopes replaced by the ratios of the test lengths, so that no variance or
  covariance is estimated. The test lengths are taken from the score ranges, or given with
  `fe.NominalWeights(n_items_x=..., n_items_y=..., n_items_anchor=...)`.
- **Circle-arc equating** (Livingston & Kim, 2009) passes an arc of a circle through three
  points: a low point and a high point that do not depend on the data (by default the ends of
  the score ranges) and a middle point from the data, the mean of X and its equated value. It
  works in every design. With an anchor test the middle point comes from another method, named
  in `fe.CircleArc(midpoint=...)`: `"nominal_weights"`, `"tucker"`, `"braun_holland"`,
  `"chained_mean"`, `"chained_linear"`, or a `NominalWeights` or `LevineObserved` object.
  `arc="simplified"` (the default) and `arc="symmetric"` are the two versions of the article.
- **`identity_weight`** averages the equating function of any method with the identity function,
  $w_I\,x + (1 - w_I)\,e_Y(x)$ (the synthetic function of Kim, von Davier & Haberman, 2008).

```python
nominal = fe.equate(xa, ya, method="nominal_weights")
nominal.details.n_items_x, nominal.details.n_items_y, nominal.details.n_items_anchor  # 30, 30, 10
# The test lengths, when they are not the score ranges:
lengths = fe.NominalWeights(n_items_x=30, n_items_y=30, n_items_anchor=10)
nominal_given = fe.equate(xa, ya, method=lengths)

arc = fe.equate(x, y, method="circle_arc")
arc.details.low_point, arc.details.midpoint, arc.details.high_point
arc.details.center, arc.details.radius
# Options of a method go into an object: the symmetric arc, low point at the chance score.
arc_symmetric = fe.equate(x, y, method=fe.CircleArc(arc="symmetric", low_point=(8, 8)))
# With an anchor test, name the method that gives the middle point:
arc_anchor = fe.equate(xa, ya, method=fe.CircleArc(midpoint="chained_linear"))
arc_nominal = fe.equate(xa, ya, method=fe.CircleArc(midpoint=lengths))

# Halfway between the Tucker function and the identity:
halfway = fe.equate(xa, ya, method="tucker", identity_weight=0.5)
halfway.slope, halfway.intercept  # 0.9786, 1.3255; Tucker: 0.9572, 2.6510
```

## 7. Standard errors of equating

`standard_error=` adds the standard error of equating at each possible score of form X. It
appears as the column `see` of `table` and as the attribute `see`.

```python
linear_se = fe.equate(x, y, method="linear", standard_error="analytic")
linear_se.table.head()  # score, equated, see
linear_se.see  # the same as an array
```

There are three options.

- `"analytic"`: the delta method without a distributional assumption. For linear methods it uses
  the third and fourth moments of the observed distributions; for equipercentile equating of
  equivalent groups it is the formula of Lord (1982).
- `"analytic_normal"`: the delta method assuming (bivariate) normal scores. It exists for the
  methods that depend on means, variances and covariances only.
- `fe.Bootstrap(rng=..., n_replications=1000)`: resamples the examinees of each sample with
  replacement, equates every bootstrap sample and takes the standard deviation of the equated
  scores. It works for every method. `rng` is required.

| Method (design) | `"analytic"` | `"analytic_normal"` | `Bootstrap(...)` |
|---|---|---|---|
| identity | 0 | 0 | 0 |
| mean, linear (equivalent groups) | yes | yes | yes |
| mean, linear (single group) | yes | yes | yes |
| equipercentile (equivalent groups) | yes (Lord) | no | yes |
| equipercentile (single group) | no | no | yes |
| tucker, levine_observed, levine_true | yes | yes | yes |
| chained_linear | yes | yes | yes |
| braun_holland | yes | no | yes |
| frequency_estimation | no | no | yes |
| chained_equipercentile | no | no | yes |
| nominal_weights | yes | yes | yes |
| circle_arc (equivalent groups) | yes | yes | yes |

Asking for a combination marked "no" raises `SpecificationError`.

```python
normal_se = fe.equate(x, y, method="linear", standard_error="analytic_normal")
lord_se = fe.equate(x, y, method="equipercentile", standard_error="analytic")
tucker_se = fe.equate(xa, ya, method="tucker", standard_error="analytic")
single_se = fe.equate(xy, method="linear", standard_error="analytic")
```

The bootstrap is specified by an object, `fe.Bootstrap(rng=..., n_replications=...)`: `rng` is a
`numpy.random.Generator` or an integer seed, `n_replications` defaults to 1000. The examples use
fewer replications to stay quick.

```python
boot = fe.equate(
    x, y, method="equipercentile", standard_error=fe.Bootstrap(rng=1, n_replications=200)
)
boot.see  # bootstrap standard errors
# 'bootstrap', and the number of samples the standard errors are based on
boot.standard_error_method, boot.n_replications
boot.bootstrap_mean - boot.equated  # estimate of the bias of the equating function

chained_boot = fe.equate(
    xa,
    ya,
    method="chained_equipercentile",
    standard_error=fe.Bootstrap(rng=np.random.default_rng(2), n_replications=200),
)
arc_se = fe.equate(x, y, method="circle_arc", standard_error="analytic")
```

For a joint distribution the bootstrap resamples examinees (pairs of scores), so the dependence
between the two scores is kept. Bootstrap samples that cannot be equated (for example a score
without variance) are left out with a `SparseDataWarning`; `n_replications` of the result is the
number actually used.

All three options treat the frequencies as observed. If you pass a presmoothed distribution to
`equate()`, the standard errors ignore that a model was fitted, and take the total frequency as
the sample size. Kernel equating (section 9) has standard errors that account for presmoothing.

## 8. Log-linear presmoothing

`presmooth()` fits a polynomial log-linear model to a distribution (Holland & Thayer, 2000) and
returns the fitted, smooth distribution. For one score with frequencies $n_j$ and fitted
frequencies $m_j$ the model is

$$
\log m_j = \beta_0 + \sum_{i=1}^{C} \beta_i\, x_j^{\,i} .
$$

The fitted distribution has the same total and the same first $C$ moments as the observed one.
`degree` is $C$ (default 6).

```python
smooth_x = fe.presmooth(x, degree=6)
smooth_y = fe.presmooth(y, degree=6)

smooth_x.distribution  # the smoothed ScoreDistribution
smooth_x.observed  # the distribution that was smoothed
smooth_x.terms  # ('x^1', 'x^2', 'x^3', 'x^4', 'x^5', 'x^6')
smooth_x.converged, smooth_x.n_iterations
print(smooth_x.fit_statistics)
# likelihood_ratio       45.554860
# pearson                45.597152
# freeman_tukey          44.287608
# degrees_of_freedom     34.000000
# n_parameters            7.000000
# log_likelihood       -133.625372
# aic                   281.250744
# bic                   320.457061
# caic                  327.457061
# dtype: float64
```

`fit_statistics` holds the likelihood-ratio, Pearson and Freeman–Tukey chi-squares with their
degrees of freedom, and three information criteria. With log-likelihood $\ell$, $p$ parameters
(the terms and the intercept) and $N$ examinees,

$$
\mathrm{AIC} = -2\ell + 2p, \qquad \mathrm{BIC} = -2\ell + p \log N, \qquad
\mathrm{CAIC} = -2\ell + p\,(1 + \log N) .
$$

### Choosing the model

Fit the candidate models and pass them to `compare_presmoothing()` and `select_presmoothing()`.
The table has one row per model, with the test of each model against the one before it (the
difference of the likelihood-ratio chi-squares, its degrees of freedom and the p-value) where
the model before is contained in it.

```python
models = [fe.presmooth(x, degree=degree) for degree in range(1, 9)]
comparison = fe.compare_presmoothing(models)  # one row per model
comparison[["n_parameters", "likelihood_ratio", "aic", "bic", "caic", "p_value"]]

chosen = fe.select_presmoothing(models, criterion="aic")
chosen.index, chosen.model  # 5, the model of degree 6
# 3: the BIC and the CAIC penalize parameters more
fe.select_presmoothing(models, criterion="bic").index
fe.select_presmoothing(models, criterion="caic").index  # 3
# The last model that is significantly better than the one before it:
stepwise = fe.select_presmoothing(models, criterion="likelihood_ratio", significance_level=0.05)
stepwise.index  # 5
```

`freeman_tukey_residuals` shows where a model does not fit: under the model the residuals are
roughly standard normal. Scores that the polynomial cannot follow, such as a score 0 that is too
frequent or the multiples of some number, can get **indicator terms**: `indicators` lists one
term per element, a score or several scores that share the term. The fitted frequency of a
score with its own term equals the observed one, and for a shared term the totals are equal.

```python
smooth_x.freeman_tukey_residuals  # one per possible score

# A term for the score 0 and one shared by the scores 10, 20 and 30:
with_terms = fe.presmooth(x, degree=4, indicators=[0, (10, 20, 30)])
with_terms.terms  # ('x^1', 'x^2', 'x^3', 'x^4', 'x=0', 'x in {10, 20, 30}')
with_terms.distribution.frequencies[0], x.frequencies[0]  # equal
```

The smoothed distribution is a `ScoreDistribution` and can be passed to `equate()`.

```python
smoothed_equipercentile = fe.equate(
    smooth_x.distribution, smooth_y.distribution, method="equipercentile"
)
```

### Joint distributions

For a `BivariateScoreDistribution`, `degree` is a pair $(C_X, C_Y)$ (default `(6, 6)`) and
`cross_terms` lists the powers $(a, b)$ of the cross terms $x^a y^b$ (default `[(1, 1)]`):

$$
\log m_{jk} = \beta_0 + \sum_{i=1}^{C_X} \beta_{Xi}\, x_j^{\,i}
              + \sum_{i=1}^{C_Y} \beta_{Yi}\, y_k^{\,i}
              + \sum_{(a, b)} \beta_{ab}\, x_j^{\,a} y_k^{\,b} .
$$

The model preserves the first $C_X$ and $C_Y$ moments of the two margins and the cross moments
$E[X^a Y^b]$ of the cross terms; with the term $(1, 1)$, the correlation. An empty `cross_terms`
makes the two scores independent.

```python
xa_fit = fe.presmooth(xa, degree=(4, 3), cross_terms=[(1, 1)])
ya_fit = fe.presmooth(ya, degree=(4, 3), cross_terms=[(1, 1)])
xa_fit.terms  # ('x^1', 'x^2', 'x^3', 'x^4', 'y^1', 'y^2', 'y^3', 'x^1*y^1')
xy_fit = fe.presmooth(xy, degree=(4, 4))

# Frequency estimation and chained equating with presmoothed joint distributions:
smoothed_fe = fe.equate(xa_fit.distribution, ya_fit.distribution, method="frequency_estimation")
smoothed_chained = fe.equate(
    xa_fit.distribution, ya_fit.distribution, method="chained_equipercentile"
)
```

A model for a joint distribution is checked by comparing the conditional moments of the fitted
distribution with those of the observed one. `conditional_moments(given="y")` gives, for every
score of the second variable, the frequency and the mean, variance, skewness and kurtosis of
the first variable; `given="x"` the reverse.

```python
# Form X given each anchor score, observed and fitted:
xa_fit.observed.conditional_moments(given="y").head()
xa_fit.distribution.conditional_moments(given="y").head()
```

A degree that the number of possible scores cannot support raises `SpecificationError`. If the
fit does not converge within `max_iterations` (default 100), a `ConvergenceWarning` is issued and
`converged` is `False`.

### The four-parameter beta binomial model

`presmooth_beta_binomial()` smooths a number-correct score with a strong true-score model
(Lord, 1965; Hanson, 1991). The proportion-correct true score $\tau$ has a beta distribution
with shape parameters $\alpha$, $\beta$ on an interval $(l, u)$ inside $[0, 1]$, and the score
on $K$ items given $\tau$ is binomial:

$$
\Pr(X = i) = \int_l^u \Pr(X = i \mid \tau, k)\,
\frac{(\tau - l)^{\alpha - 1} (u - \tau)^{\beta - 1}}{(u - l)^{\alpha + \beta - 1} B(\alpha, \beta)}\, d\tau .
$$

The four parameters are estimated by the method of moments, so that the fitted distribution has
the mean, variance, skewness and kurtosis of the observed one. The possible scores must be
$0, 1, \dots, K$.

```python
beta_x = fe.presmooth_beta_binomial(x)
beta_y = fe.presmooth_beta_binomial(y)
beta_x.alpha, beta_x.beta  # shape parameters of the true-score distribution
beta_x.lower, beta_x.upper  # limits of the proportion-correct true score
beta_x.n_moments_fitted  # 4, or 3 when four moments cannot be fitted
beta_x.true_score_moments  # mean, variance, skewness, kurtosis of the true score
beta_x.fit_statistics  # likelihood_ratio, pearson, freeman_tukey

beta_equipercentile = fe.equate(beta_x.distribution, beta_y.distribution, method="equipercentile")
```

When the four moments give no valid solution ($l < 0$ or $u > 1$, for example), three moments
are fitted and $l$ is chosen so that the kurtosis comes as close as possible;
`n_moments_fitted` is then 3. If there is no valid solution at all, `SpecificationError` is
raised.

The conditional distribution can be Lord's two-term approximation to the compound binomial
instead of the binomial. Give Lord's $k$ as `lord_k`, or a reliability of the score, from which
$k$ is computed. A reliability equal to KR-21 gives $k = 0$, a higher one $k > 0$; a lower one
is refused. With a large $k$ the approximation gives negative probabilities for some scores,
which is refused as well.

```python
fe.presmooth_beta_binomial(x, lord_k=1.0)
fe.presmooth_beta_binomial(x, reliability=0.9).lord_k
```

The result is a `BetaBinomialResult`, not a `LoglinearResult`: pass its `distribution` to
`equate()`. `kernel_equate()`, `compare_presmoothing()` and `select_presmoothing()` take
log-linear fits only. The model is not fitted by maximum likelihood, so `fit_statistics` has no
degrees of freedom and no information criteria.

## 9. Kernel equating

`kernel_equate()` implements the kernel method of von Davier, Holland & Thayer (2004). Each
discrete distribution is made continuous with a kernel of bandwidth $h$, in a way that keeps its
mean and variance, and form X is equated to form Y through the two continuous distribution
functions:

$$
e_Y(x) = G_{h_Y}^{-1}\bigl(F_{h_X}(x)\bigr) .
$$

Pass the results of `presmooth()` (the `LoglinearResult` objects, not their `.distribution`), so
that the standard errors account for the fitted models. Plain distributions are also accepted and
are used as observed.

```python
kernel = fe.kernel_equate(smooth_x, smooth_y)
print(kernel)
# KernelEquatingResult(design='equivalent_groups', kernel='gaussian', bandwidth_x=0.6253, bandwidth_y=0.6174, n_scores=41)

kernel.table.head()  # score, equated, see (standard error of equating)
kernel.bandwidth_x, kernel.bandwidth_y
kernel.transform([19.5, 20.0])
kernel.x_presmoothed, kernel.y_presmoothed  # True, True

unsmoothed = fe.kernel_equate(x, y)  # observed distributions
```

Unlike `equate()`, `kernel_equate()` always returns standard errors (`see`).

### Bandwidths

By default each bandwidth minimizes the penalty of von Davier et al. (2004), which has two terms:
the first keeps the continuous density close to the score probabilities at the possible scores,
the second (with weight `penalty_weight`, default 1) counts the scores around which the density is
U-shaped. `penalty_weight=0` drops the second term. `penalty_bandwidth()` computes the bandwidth
of one distribution on its own.

```python
fe.penalty_bandwidth(smooth_x)  # the same value as kernel.bandwidth_x
first_term_only = fe.kernel_equate(smooth_x, smooth_y, penalty_weight=0.0)

# Give the bandwidths yourself:
fixed = fe.kernel_equate(smooth_x, smooth_y, bandwidth_x=1.0, bandwidth_y=1.0)
```

`bandwidth_method` chooses another rule for the bandwidths that are not given.

| `bandwidth_method` | Rule | Kernels |
|---|---|---|
| `"penalty"` (default) | Minimizes the penalty above | all |
| `"rule_of_thumb"` | $h = 9\sigma / \sqrt{100 N^{2/5} - 81}$ (Andersson & von Davier, 2014) | Gaussian |
| `"double_smoothing"` | Minimizes the double-smoothing criterion of Häggström & Wiberg (2014) | Gaussian |
| `"cross_validation"` | Minimizes the leave-one-out criterion of R `kequate` | Gaussian |

```python
rule = fe.kernel_equate(smooth_x, smooth_y, bandwidth_method="rule_of_thumb")
double = fe.kernel_equate(smooth_x, smooth_y, bandwidth_method="double_smoothing")
cross = fe.kernel_equate(smooth_x, smooth_y, bandwidth_method="cross_validation")
rule.bandwidth_x, double.bandwidth_x, cross.bandwidth_x
```

The rule of thumb is not available for the counterbalanced design. The standard errors treat the
selected bandwidths as fixed, whatever the rule.

### Kernels

`kernel` is `"gaussian"` (default), `"logistic"` (standard logistic) or `"uniform"` (uniform on
$(-1/2, 1/2)$), following Lee & von Davier (2011).

```python
logistic = fe.kernel_equate(smooth_x, smooth_y, kernel="logistic")
uniform = fe.kernel_equate(smooth_x, smooth_y, kernel="uniform")
```

With the uniform kernel the continuous density is zero outside its support and, for a bandwidth
below the score increment, between the possible scores. Where the density of form Y is zero at an
equated score, `see` is `nan`.

### Linear equating and the difference between two functions

`linear=True` uses very large bandwidths (1000 standard deviations), which gives the linear
equating function of the design together with its standard error. It cannot be combined with
explicit bandwidths or with the uniform kernel.

`standard_error_of_difference()` compares two equating functions computed **from the same
inputs**: it returns their difference and the standard error of the difference (SEED). A difference that is small relative to
its standard error says that the simpler function would do.

```python
kernel_linear = fe.kernel_equate(smooth_x, smooth_y, linear=True)
# score, difference (kernel minus linear), seed
kernel.standard_error_of_difference(kernel_linear).head()
```

### Diagnostics

`percent_relative_error` compares the first ten moments of the equated scores with those of
form Y, in percent. `continuized` gives the continuous distribution function and density at the
possible scores of each form.

```python
kernel.percent_relative_error  # indexed by the moment order 1..10
kernel.continuized.head()  # form, score, probability, cdf, density
```

### Other designs

`kernel_equate()` covers six designs. With two univariate inputs the design is equivalent groups
and with one joint distribution it is a single group. With two joint distributions the design
must be named.

| `design` | Inputs |
|---|---|
| `"equivalent_groups"` | `x`: form X, `y`: form Y, from two independent samples |
| `"single_group"` | `x`: joint distribution of (X, Y) in one sample |
| `"counterbalanced"` | `x`: joint distribution of (X, Y) in the sample that took X first; `y`: the same in the sample that took Y first |
| `"chained"` | `x`: joint distribution of (X, anchor); `y`: joint distribution of (Y, anchor) |
| `"post_stratification"` | The same inputs as `"chained"` |
| `"covariates"` | `x`: joint distribution of (X, index of the combination of covariates); `y`: the same for Y. See [below](#covariates-in-place-of-an-anchor-test) |

```python
single_kernel = fe.kernel_equate(xy_fit)  # single group

chained_kernel = fe.kernel_equate(xa_fit, ya_fit, design="chained")
post_kernel = fe.kernel_equate(xa_fit, ya_fit, design="post_stratification")
post_kernel.synthetic_weight  # weight of the population that took X; set it with synthetic_weight=

chained_kernel.anchor_distributions  # the anchor in the two populations
chained_kernel.anchor_bandwidths  # their bandwidths; set them with anchor_bandwidths=
chained_kernel.chain_percent_relative_error.head()  # columns x_to_anchor, anchor_to_y

# Chained against post-stratification equating, and kernel against linear:
chained_kernel.standard_error_of_difference(post_kernel).head()
post_linear = fe.kernel_equate(xa_fit, ya_fit, design="post_stratification", linear=True)
post_kernel.standard_error_of_difference(post_linear).head()
```

Chained equating has two links (X to the anchor, the anchor to Y), so its percent relative error
is `chain_percent_relative_error`; `percent_relative_error` raises `SpecificationError` for it.
Post-stratification needs every observed anchor score in both populations, which presmoothed
joint distributions provide; otherwise it raises `SpecificationError`.

In the counterbalanced design each sample takes both forms, in opposite orders. The score
probabilities of X and Y are weighted means over the two samples;
`counterbalance_weights=(w_X, w_Y)` gives the weights of the sample that took X first (default
`(0.5, 0.5)`).

```python
ability_1 = rng.normal(0.0, 1.0, 1000)
ability_2 = rng.normal(0.0, 1.0, 1000)
x_first = fe.BivariateScoreDistribution.from_scores(
    simulate_scores(ability_1, 40, 0.0),
    simulate_scores(ability_1, 40, -0.3),
    x_range=(0, 40),
    y_range=(0, 40),
)
y_first = fe.BivariateScoreDistribution.from_scores(
    simulate_scores(ability_2, 40, 0.0),
    simulate_scores(ability_2, 40, -0.3),
    x_range=(0, 40),
    y_range=(0, 40),
)
x_first_fit = fe.presmooth(x_first, degree=(4, 4))
y_first_fit = fe.presmooth(y_first, degree=(4, 4))

counterbalanced = fe.kernel_equate(x_first_fit, y_first_fit, design="counterbalanced")
# Use each form only from the sample that took it first:
first_only = fe.kernel_equate(
    x_first_fit, y_first_fit, design="counterbalanced", counterbalance_weights=(1.0, 0.0)
)
```

### Covariates in place of an anchor test

Two groups that differ in ability can also be equated without an anchor test, if covariates
that are related to the scores were observed in both groups (grades, earlier test scores,
kind of education). This is the design of non-equivalent groups with covariates (Wiberg &
Bränberg, 2015). It assumes that the distribution of each form, given the covariates, is the
same in both populations: the assumption of post-stratification with the covariates in the role
of the anchor score.

The inputs are two joint distributions, as for the anchor-test designs, but their second
variable is the **index of the combination of covariate values**. The index is only a label.

```python
def simulate_covariates(mean_ability, n, school_shares):
    """Ability, a grade (1 to 4, ordered) and a kind of school (0 to 2, nominal)."""
    ability = rng.normal(mean_ability, 1.0, n)
    grade = np.clip(np.round(2.5 + 0.9 * ability + rng.normal(0.0, 0.8, n)), 1, 4).astype(int)
    school = rng.choice(3, size=n, p=school_shares)
    return ability, grade, school


ability_p2, grade_p, school_p = simulate_covariates(0.0, 2000, [0.5, 0.3, 0.2])
ability_q2, grade_q, school_q = simulate_covariates(0.3, 1800, [0.3, 0.3, 0.4])
score_p = simulate_scores(ability_p2 + 0.2 * (school_p - 1), 40, 0.0)
score_q = simulate_scores(ability_q2 + 0.2 * (school_q - 1), 40, -0.3)

# One index per combination of covariate values, coded in the same way in both samples.
combination_p = 3 * (grade_p - 1) + school_p
combination_q = 3 * (grade_q - 1) + school_q
xc = fe.BivariateScoreDistribution.from_scores(
    score_p, combination_p, x_range=(0, 40), y_range=(0, 11)
)
yc = fe.BivariateScoreDistribution.from_scores(
    score_q, combination_q, x_range=(0, 40), y_range=(0, 11)
)
```

Presmoothing needs a model for a second variable that is not a score. `additional_terms=` adds
any terms to the log-linear model of a joint distribution: each is an array with the value of
the term in every cell. With them the second degree can be 0, which leaves out the powers of
the index. Here the model has four powers of the score, two powers of the grade, indicators
of the kinds of school, and the products of the score with the grade and with the school.

```python
# The grade and the school of the combinations 0 to 11
grade_of = np.repeat([1.0, 2.0, 3.0, 4.0], 3)
school_of = np.tile([0, 1, 2], 4)


def covariate_terms(scores):
    """Terms of the model: one array of shape (scores, combinations) per term."""
    score = scores[:, None] / scores.max()
    ones = np.ones((scores.size, 1))
    terms = {
        "grade": ones * grade_of,
        "grade^2": ones * grade_of**2,
        "score:grade": score * grade_of,
    }
    for level in (1, 2):
        indicator = (school_of == level).astype(float)
        terms[f"school={level}"] = ones * indicator
        terms[f"score:school={level}"] = score * indicator
    return terms


xc_fit = fe.presmooth(
    xc, degree=(4, 0), cross_terms=(), additional_terms=covariate_terms(xc.x_scores)
)
yc_fit = fe.presmooth(
    yc, degree=(4, 0), cross_terms=(), additional_terms=covariate_terms(yc.x_scores)
)
xc_fit.terms
```

```text
('x^1', 'x^2', 'x^3', 'x^4', 'grade', 'grade^2', 'score:grade', 'school=1', 'score:school=1', 'school=2', 'score:school=2')
```

```python
covariate_kernel = fe.kernel_equate(xc_fit, yc_fit, design="covariates")
covariate_kernel.synthetic_weight  # weight of the population that took X
covariate_kernel.table.head(3)  # score, equated, see
```

The design has the options of the other designs (kernels, bandwidths, `linear=True`,
`standard_error_of_difference()`). Every combination of covariates that occurs in one
population must occur in the other, which presmoothing provides; with many covariates the
combinations become sparse, so use few, or merge levels.

## 10. Bayesian nonparametric equating

Two functions equate equivalent groups with a Bayesian nonparametric model of the score
distributions. Both return a posterior distribution of the equated score, not only a point
estimate. Neither has a counterpart in the R packages on CRAN.

### Independent Dirichlet processes

`dirichlet_process_equate()` implements the IDP model of Karabatsos & Walker (2009). The
distribution functions of the two forms have independent Dirichlet process priors,
$F_X \sim \mathrm{DP}(m_X, G_{0X})$ and $F_Y \sim \mathrm{DP}(m_Y, G_{0Y})$. A base distribution
$G_0$ is the prior guess of the distribution, and the precision $m$ says how many observations
that guess is worth. Given a sample of size $n$ with empirical distribution function $\hat F$,

$$
F(t) \mid \text{data} \sim \mathrm{Beta}\bigl(m G_0(t) + n \hat F(t),\;
m [1 - G_0(t)] + n [1 - \hat F(t)]\bigr),
$$

and the equating function is $e_Y(x) = F_Y^{-1}(F_X(x))$. The precisions and the base
distributions have no defaults.

```python
idp = fe.dirichlet_process_equate(
    x,
    y,
    precision_x=5.0,
    precision_y=5.0,
    base_x=fe.NormalBase.from_distribution(x),
    base_y=fe.NormalBase.from_distribution(y),
)
idp.table  # score, equated (posterior mean), median, lower, upper
idp.posterior_cdf(20.0, [18.0, 20.0, 22.0])  # Pr(equated score of 20 <= value | data)
idp.scores, idp.equated  # arrays, as in the other results
idp.transform([20.0, 20.5])  # posterior mean at any score
```

`equated` is the posterior mean, the point estimate of the article. The posterior median and
the equal-tailed credible interval (`credible_level`, default 0.95) are additions. No random
numbers are drawn: the posterior distribution function of the equated score,
$\Pr(e_Y(x) \le y \mid \text{data})$, is computed by numerical integration, and
`posterior_cdf()` returns it. It has a jump at every observed score of form Y and is continuous
in between, where the base distribution contributes.

`transform()` returns the posterior mean at any score of form X; at a possible score it is
`equated`. Between two possible scores the observed distribution function is constant and only
the base distribution moves, so this is not the interpolation by percentile ranks of the other
results: the function jumps at the observed scores, and with small precisions it is nearly a
step function. Every value takes one numerical integration (about 0.1 s).

`NormalBase(mean, sd)` is a normal distribution. `UniformMixtureBase(scores, probabilities)`
spreads each possible score uniformly over the interval of half an increment on either side;
both have `from_distribution()`, which takes the moments or the relative frequencies of a
`ScoreDistribution`. The choice matters when the precisions are large (Theorem 1 of the
article): with normal base distributions the result tends to linear equating (mean equating if
the two standard deviations are equal), with uniform mixtures to equipercentile equating. With
precisions near 0 the result is the Bayesian bootstrap of the two samples.

```python
fe.dirichlet_process_equate(
    x,
    y,
    precision_x=100.0,
    precision_y=100.0,
    base_x=fe.UniformMixtureBase.from_distribution(smooth_x.distribution),
    base_y=fe.UniformMixtureBase.from_distribution(smooth_y.distribution),
    credible_level=0.9,
).table
```

If no examinee and no prior probability lies at or below a possible score of form X (or above
it), $F_X$ is 0 (or 1) there with certainty and the equated score is not defined;
`SpecificationError` is raised. A uniform mixture taken from a sample with unobserved scores at
an end does this; a presmoothed distribution, as above, or a normal base distribution does not.
At the highest and the lowest score the result depends on the tails of the base distributions
even when the precisions are small. With a normal base distribution the credible interval can
extend beyond the range of the scores of form Y there; the result is not truncated to that range.

### A latent mixture model

`latent_equate()` implements the model of Varas, González & Quintana (2020). A score with
$C + 1$ categories is an interval of a continuous latent variable $Z$ between fixed, equally
spaced thresholds on $(-10, 10)$ (the two outer intervals extend to infinity), and $Z$ has a
Dirichlet process mixture of normal distributions, truncated to $C + 1$ components. Each form
is fitted with a Gibbs sampler. For every draw, the equipercentile function between the two
latent distributions, $\varphi = F_{Z_Y}^{-1} \circ F_{Z_X}$, is evaluated at the position of
each score of form X on the latent scale.

```python
with warnings.catch_warnings():
    # A run this short only shows the call: keep the defaults, or more, for real use.
    warnings.simplefilter("ignore", errors.ConvergenceWarning)
    latent = fe.latent_equate(x, y, rng=1, n_iterations=300, n_burn_in=150, thinning=1, n_chains=2)

latent.table[["score", "equated", "see"]]  # in units of the scores
latent.table[["latent_score", "latent_equated", "latent_see", "latent_lower", "latent_upper"]]
latent.table[["r_hat", "effective_sample_size"]]  # convergence diagnostics
latent.x_probabilities  # fitted probabilities of the scores of form X
latent.draws.shape  # (chains, draws per chain, scores)

latent.scores, latent.equated  # arrays, as in the other results

fe.LatentPrior(beta_rate=10.0)  # other hyperparameters: latent_equate(..., prior=...)
```

| Column | Meaning |
|---|---|
| `equated` | The score of form Y whose interval holds most of the draws of $\varphi$; ties go to the lower score |
| `see` | Standard error of equating in units of the scores of form Y: `latent_see` rescaled (one category is $20 / (C + 1)$ wide on the latent scale). Not in the article |
| `latent_score`, `latent_equated` | Position of the score on the latent scale, and the mean of the draws of $\varphi$ there |
| `latent_see` | Standard deviation of the draws, on the latent scale: the standard error of equating of the article |
| `latent_lower`, `latent_upper` | Highest posterior density interval of $\varphi$, on the latent scale (`credible_level`, default 0.95) |
| `r_hat`, `effective_sample_size` | Potential scale reduction factor (split chains) and effective sample size of the draws. Not in the article |

- The two forms must have the same number of possible scores, and the frequencies must be
  integers.
- `rng` is required; the same seed gives the same result.
- The defaults are 3 chains of 6,000 iterations, the first 3,000 discarded and every fifth
  kept. That is less than the article used in its simulation (60,000, 30,000 and every 25th),
  so read `r_hat` and `effective_sample_size`; a `ConvergenceWarning` is issued when `r_hat`
  is above 1.1 at some score. With 41 scores and 2,000 examinees per form the defaults take
  about a minute.
- `position="midpoint"` (default) places a score at the midpoint of its interval;
  `position="left"` at the left end, which is the formula printed in the article. With the
  left end and equal distributions the latent equated score falls on the border between two
  scores, and `equated` is then decided almost by chance.
- The equated scores need not increase with the score.
- Three steps of the sampler use the conditional distributions of the model where the appendix
  of the article prints other formulas (the variance of a component mean, the update of a
  component precision, the update of the precision of the Dirichlet process).
- `LatentPrior` holds the hyperparameters; its defaults are the values of the article (which
  gives two values for $C_0$, the argument `beta_rate`: 2 and 10; the default is 2). The
  [reference](reference.md#latentprior) lists the arguments with the symbols of the article.
- A column without a prefix is in units of the scores, as in the other results; the columns
  on the latent scale begin with `latent_`. `equated` is not `latent_equated` on another
  scale: it is the score whose interval holds most of the draws, and `latent_equated` is their
  mean. There is no interval in units of the scores.
- Every column of the table is also an array of the result (`latent.see`, `latent.r_hat`, ...;
  the column `latent_score` is `latent_scores`). There is no `transform()`: the model is
  defined for the possible scores, and a value between two scores has no position on the latent
  scale.

## 11. Evaluating equating functions

### The difference between two methods

Two methods applied to the same data give two functions. Whether they differ by more than
sampling error is judged with the standard error of the difference (SEED). It cannot be
computed from the two standard errors of equating, because the two estimates come from the same
samples. `standard_error_of_difference()` takes the data and the two methods:

```python
seed = fe.standard_error_of_difference(x, y, methods=("linear", "equipercentile"))
seed.head(3)  # score, difference (first minus second), seed
```

```text
   score  difference      seed
0    0.0    2.013805  0.491474
1    1.0    1.811680  0.510700
2    2.0    1.744170  0.465434
```

A common reading is to prefer the simpler method where the difference stays within two SEEDs:

```python
unclear = np.abs(seed["difference"]) < 2 * seed["seed"]
seed["score"][unclear].to_numpy()

anchor_seed = fe.standard_error_of_difference(xa, ya, methods=("tucker", "chained_linear"))
```

The default, `standard_error="analytic"`, is the delta method. It is available when both methods
depend on the data through means, variances and covariances (identity, mean, linear, Tucker,
Levine, chained linear, nominal weights, circle arc), and for equipercentile equating of
equivalent groups against the identity, mean, linear or circle-arc method. For any other pair,
pass a `Bootstrap`: both methods equate the same bootstrap samples.

```python
boot_seed = fe.standard_error_of_difference(
    xa,
    ya,
    methods=("frequency_estimation", "chained_equipercentile"),
    standard_error=fe.Bootstrap(rng=3, n_replications=200),
)
```

For equipercentile equating the SEED uses the delta method on the score probabilities
(Moses & Zhang, 2011), which gives a slightly smaller variance than Lord's formula of section 7;
see [`standard_error_of_difference`](reference.md#standard_error_of_difference).

### Bootstrap bias and RMSE

With a criterion function, `Bootstrap` also reports how far the bootstrap samples are from it on
average (`bootstrap_bias`) and the root mean squared error (`bootstrap_rmse`). The criterion is
an array with one value per possible score of form X. Without one, the function estimated from
the whole sample is the criterion.

```python
criterion = equipercentile.equated
checked = fe.equate(
    x,
    y,
    method="linear",
    standard_error=fe.Bootstrap(rng=4, n_replications=200, criterion=criterion),
)
checked.bootstrap_bias  # mean over the bootstrap samples minus the criterion
checked.bootstrap_rmse  # root mean squared error: bias and standard error together
```

### Population invariance

An equating function should not depend on the group of examinees it was computed on. To check
it, equate in the whole group and in each subgroup, and pass the results to
`population_invariance()`. It returns the RMSD at each score and the REMSD of Dorans & Holland
(2000), both in units of the standard deviation of form Y in the whole group. Here the two
subgroups are random halves, so the values are small:

```python
group = rng.integers(0, 2, x_scores.size), rng.integers(0, 2, y_scores.size)
subgroups = [
    fe.equate(
        fe.ScoreDistribution.from_scores(x_scores[group[0] == g], score_range=(0, 40)),
        fe.ScoreDistribution.from_scores(y_scores[group[1] == g], score_range=(0, 40)),
        method="linear",
    )
    for g in (0, 1)
]
invariance = fe.population_invariance(linear, subgroups)
invariance.remsd  # one number for the whole score range
invariance.table.head(3)  # score, rmsd
invariance.weights  # relative sizes of the subgroups on form X
```

By default the subgroups are weighted by their numbers of examinees on form X; pass `weights=`
for other weights. The results can come from `equate()` or `kernel_equate()`, for equivalent
groups or a single group.

### Averages and chains

`average_equatings()` is the weighted average of several functions from form X to form Y;
`compose_equatings()` applies functions one after another, through intermediate forms. Both
return a `CompositeEquatingResult` with `scores`, `equated`, `table` and `transform()`; `slope`
and `intercept` are set when every component is linear.

```python
average = fe.average_equatings([linear, equipercentile], weights=[0.5, 0.5])
average.table.head(3)
```

```python
z_scores = simulate_scores(rng.normal(0.0, 1.0, 2000), 40, 0.2)
z = fe.ScoreDistribution.from_scores(z_scores, score_range=(0, 40))
chain = fe.compose_equatings([linear, fe.equate(y, z, method="equipercentile")])
chain.transform([10.5, 20.0])  # form-Z equivalents of form-X scores
fe.compose_equatings([linear, fe.equate(y, z, method="mean")]).slope
```

The weights of an average are non-negative and sum to 1. Standard errors of averages and chains
are not provided.

## 12. Errors and warnings

The exception and warning classes are in `flexpyequate.errors`.

| Class | Raised or issued when |
|---|---|
| `ScoreDistributionError` | Scores or frequencies do not form a valid distribution: scores not equally spaced, a negative frequency, an observed score that is not a possible score, no observation |
| `SpecificationError` | The arguments do not fit each other or the data: a method that does not belong to the design, an unknown option, a missing option of a method, a degree that is too high, an analytic standard error that does not exist |
| `SparseDataWarning` | Part of a computation was done on what is available: an anchor score observed in one population only, or bootstrap samples that could not be equated |
| `ConvergenceWarning` | Log-linear presmoothing stopped before it converged, or `r_hat` of `latent_equate()` is above 1.1 at some score |

All errors derive from `FlexpyequateError` and all warnings from `FlexpyequateWarning`. The two
error classes are also `ValueError`s.

```python
try:
    fe.ScoreDistribution.from_frequencies(scores=[0, 1, 3], frequencies=[1, 2, 3])
except errors.ScoreDistributionError as error:
    print(error)
# scores must be equally spaced.

try:
    fe.equate(xy, method="equipercentile", standard_error="analytic")
except errors.SpecificationError as error:
    print(error)
# standard_error="analytic" is not available for method='equipercentile' with single group: Lord's (1982) formula assumes two independent samples. Use the bootstrap, standard_error=Bootstrap(rng=...).
```

A small example of the sparse-data warning: nobody in the second population scored 0 on the
anchor.

```python
sparse_x = fe.BivariateScoreDistribution.from_frequencies(
    x_scores=range(3), y_scores=range(3), frequencies=[[2, 1, 0], [1, 3, 1], [0, 1, 2]]
)
sparse_y = fe.BivariateScoreDistribution.from_frequencies(
    x_scores=range(3), y_scores=range(3), frequencies=[[0, 2, 0], [0, 3, 2], [0, 1, 3]]
)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    fe.equate(sparse_x, sparse_y, method="frequency_estimation")
print(caught[0].category.__name__)
# SparseDataWarning
```

## 13. Differences from the R packages

flexpyequate is checked against R `equate`, `kequate`, `SNSequate` and `betafunctions`, but it
follows the published formulas where the packages differ from them. The page
[for R users](r-users.md) lists the R functions and arguments with their counterparts here, and
[accuracy and validation](accuracy.md#known-differences-from-the-r-packages) has the full list
of differences with the measured sizes. To reproduce the R results:

- **Variances.** R `equate` divides variances by $N - 1$; flexpyequate uses the population form of
  Kolen & Brennan by default. Pass `ddof=1` to reproduce `equate`'s linear equating.
- **Mean equating.** R `equate`'s `type = "mean"` multiplies scores by the ratio of the two score
  ranges; flexpyequate's mean equating always has slope 1. The two agree for forms with the same
  score range.
- **Percentile rank 0 or 100.** Where a form-X score has percentile rank exactly 0 or 100,
  flexpyequate returns the mean of the upper and lower percentiles of form Y, as defined by
  Kolen & Brennan; `equate` returns the end of the form-Y range. The two differ only when nobody
  obtained the lowest (or highest) form-Y scores.
- **Synthetic weights.** For the Braun–Holland and frequency-estimation methods, R `equate` mixes
  the two groups as counts, which changes the weight of the first group from $w$ to
  $wN_1 / (wN_1 + (1 - w)N_2)$ when the sample sizes differ. flexpyequate uses $w$ itself; pass
  that effective weight as `synthetic_weight` to reproduce `equate`.
- **Variance in the kernel.** R `kequate` multiplies the variance used to make the distribution
  continuous by $N / (N - 1)$; flexpyequate uses the variance of the score distribution itself,
  as von Davier, Holland & Thayer (2004) and `SNSequate` do. The difference in equated scores
  shrinks with the sample size.
- **Counterbalanced design.** R `kequate` has a single weight, and its standard errors are
  consistent with its equating function only when that weight is 1/2. flexpyequate has two
  weights (`counterbalance_weights`) and its standard errors hold for any of them.
- **Penalty.** `kernel_equate()` selects bandwidths with both penalty terms
  (`penalty_weight=1`); `kequate` uses the first term only by default (`penalty_weight=0`
  reproduces it).
- **BIC and CAIC.** The sample size in the BIC and the CAIC is the number of examinees, as in
  Liu & Kolen (2019). R's `BIC()` of the Poisson `glm`, which `equate` reports, uses the number
  of possible scores instead, so the two can choose different models. `equate`'s CAIC counts one
  parameter more. Liu & Kolen add the penalties to the likelihood-ratio chi-square, flexpyequate
  to $-2\ell$: the values differ by a constant, the chosen model is the same.
- **Likelihood-ratio rule.** `select_presmoothing(criterion="likelihood_ratio")` follows
  `equate`'s rule; `significance_level` is the level of each test (default 0.05), where `equate`
  by default lowers the level so that all tests together have the level 0.05.
- **Circle arc.** Outside the end points R `equate` continues the line through them;
  flexpyequate joins the end points to the ends of the score ranges, as Livingston & Kim (2009)
  describe. The two agree when the end points are the ends of the score ranges (the default).
- **Bootstrap bias and RMSE.** `equate::bootstrap` returns them only with `crit`; without a
  criterion flexpyequate uses the function estimated from the whole sample.
- **Averages.** `equate::composite` accepts weights that do not sum to 1;
  `average_equatings()` requires that they do, and has no symmetric weights.
- **Standard error of equipercentile equating.** `equate(..., standard_error="analytic")` is
  Lord's (1982) formula, as in `equate`. `standard_error_of_difference()` uses the delta method
  on the score probabilities, which gives a slightly smaller value.
- **Covariates.** `kequate("NEC", ...)` has no weight for the synthetic population and uses
  $w = 1/2$. flexpyequate's default is $N_P / (N_P + N_Q)$, as for post-stratification; pass
  `synthetic_weight=0.5` to reproduce `kequate`.
- **Beta binomial model.** `SNSequate::BB.smooth(nparm = 4)` computes the variance with the
  divisor $N - 1$, `presmooth_beta_binomial()` with $N$, so the parameters differ slightly (2e-4
  with 4000 examinees). `betafunctions::HB.beta.tp.fit` returns the four-moment solution even
  when a limit is outside $[0, 1]$; flexpyequate then fits three moments, as `BB.smooth` does.
  `betafunctions::Lords.k` also uses the divisor $N - 1$.

## References

- Andersson, B., & von Davier, A. A. (2014). Improving the bandwidth selection in kernel
  equating. *Journal of Educational Measurement, 51*, 223–238.
- Babcock, B., Albano, A., & Raymond, M. (2012). Nominal weights mean equating: A method for
  very small samples. *Educational and Psychological Measurement, 72*, 608–628.
- Dorans, N. J., & Holland, P. W. (2000). Population invariance and the equatability of tests:
  Basic theory and the linear case. *Journal of Educational Measurement, 37*(4), 281–306.
- Häggström, J., & Wiberg, M. (2014). Optimal bandwidth selection in observed-score kernel
  equating. *Journal of Educational Measurement, 51*, 201–211.
- Hanson, B. A. (1991). *Method of moments estimates for the four-parameter beta compound
  binomial model and the calculation of classification consistency indexes* (ACT Research
  Report 91-5). American College Testing.
- Holland, P. W., & Thayer, D. T. (2000). Univariate and bivariate loglinear models for discrete
  test score distributions. *Journal of Educational and Behavioral Statistics, 25*, 133–183.
- Kim, S., von Davier, A. A., & Haberman, S. (2008). Small-sample equating using a synthetic
  linking function. *Journal of Educational Measurement, 45*, 325–342.
- Kolen, M. J., & Brennan, R. L. (2014). *Test equating, scaling, and linking* (3rd ed.). Springer.
- Lee, Y.-H., & von Davier, A. A. (2011). Equating through alternative kernels. In A. A. von
  Davier (Ed.), *Statistical models for test equating, scaling, and linking* (pp. 159–173).
  Springer.
- Liu, C., & Kolen, M. J. (2019). A new statistic for selecting the smoothing parameter for
  polynomial loglinear equating under the random groups design. *Journal of Educational
  Measurement, 57*(3), 458–479.
- Livingston, S. A., & Kim, S. (2009). The circle-arc method for equating in small samples.
  *Journal of Educational Measurement, 46*, 330–343.
- Lord, F. M. (1965). A strong true-score theory, with applications. *Psychometrika, 30*(3),
  239–270.
- Lord, F. M. (1982). The standard error of equipercentile equating. *Journal of Educational
  Statistics, 7*, 165–174.
- Moses, T., & Zhang, W. (2011). Standard errors of equating differences: Prior developments,
  extensions, and simulations. *Journal of Educational and Behavioral Statistics, 36*(6),
  779–803.
- von Davier, A. A., Holland, P. W., & Thayer, D. T. (2004). *The kernel method of test equating*.
  Springer.
- Karabatsos, G., & Walker, S. G. (2009). A Bayesian nonparametric approach to test equating.
  *Psychometrika, 74*(2), 211–232.
- Varas, I. M., González, J., & Quintana, F. A. (2020). A Bayesian nonparametric latent approach
  for score distributions in test equating. *Journal of Educational and Behavioral Statistics,
  45*(6), 639–666.
- Ishwaran, H., & James, L. F. (2001). Gibbs sampling methods for stick-breaking priors.
  *Journal of the American Statistical Association, 96*(453), 161–173.
- Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A., & Rubin, D. B. (2013).
  *Bayesian data analysis* (3rd ed.). CRC Press.
- Wiberg, M., & Bränberg, K. (2015). Kernel equating under the non-equivalent groups with
  covariates design. *Applied Psychological Measurement, 39*(5), 349–361.
