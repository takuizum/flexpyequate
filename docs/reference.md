# API reference

English | [日本語](reference.ja.md)

The public API of flexpyequate: everything importable with `from flexpyequate import ...`. For
the workflow see the [user guide](guide.md). The docstrings carry the same information plus the
formulas and their sources (`help(flexpyequate.equate)` and so on).

Apart from the first one or two, arguments of public functions are keyword-only (after `*`).
Arrays returned by the library are `numpy.ndarray` of `float64`; the arrays held by distributions
and results are read-only.

- Score distributions: [`ScoreDistribution`](#scoredistribution), [`BivariateScoreDistribution`](#bivariatescoredistribution)
- Equating: [`equate`](#equate), [`EquatingResult`](#equatingresult), method objects ([`CircleArc`](#circlearc), [`NominalWeights`](#nominalweights), [`LevineObserved`](#levineobserved), [`LevineTrue`](#levinetrue)), [`Bootstrap`](#bootstrap), [details of the methods](#details-of-the-methods)
- Evaluation: [`standard_error_of_difference`](#standard_error_of_difference), [`population_invariance`](#population_invariance), [`PopulationInvariance`](#populationinvariance), [`average_equatings`](#average_equatings), [`compose_equatings`](#compose_equatings), [`CompositeEquatingResult`](#compositeequatingresult)
- Presmoothing: [`presmooth`](#presmooth), [`LoglinearResult`](#loglinearresult), [`compare_presmoothing`](#compare_presmoothing), [`select_presmoothing`](#select_presmoothing), [`PresmoothingSelection`](#presmoothingselection), [`presmooth_beta_binomial`](#presmooth_beta_binomial), [`BetaBinomialResult`](#betabinomialresult)
- Kernel equating: [`kernel_equate`](#kernel_equate), [`KernelEquatingResult`](#kernelequatingresult), [`penalty_bandwidth`](#penalty_bandwidth)
- Bayesian nonparametric equating: [`dirichlet_process_equate`](#dirichlet_process_equate), [`DirichletProcessEquatingResult`](#dirichletprocessequatingresult), [`NormalBase`](#normalbase), [`UniformMixtureBase`](#uniformmixturebase), [`latent_equate`](#latent_equate), [`LatentEquatingResult`](#latentequatingresult), [`LatentPrior`](#latentprior)
- Exceptions and warnings: [`flexpyequate.errors`](#flexpyequateerrors)
- Version: [`__version__`](#__version__)

---

## Score distributions

### `ScoreDistribution`

```text
ScoreDistribution(scores, frequencies)
ScoreDistribution.from_frequencies(*, scores, frequencies) -> ScoreDistribution
ScoreDistribution.from_scores(values, *, scores=None, score_range=None, increment=1.0) -> ScoreDistribution
```

Frequencies of the possible scores of one test form. The percentile-rank and percentile functions
follow Kolen & Brennan (2014, ch. 2).

| Argument | Type | Description |
|---|---|---|
| `scores` | array of shape `(n_scores,)` | Possible scores: at least two, strictly increasing and equally spaced. Scores nobody obtained are included with frequency zero |
| `frequencies` | array of shape `(n_scores,)` | Non-negative frequency of each possible score. Non-integer values are allowed (presmoothed distributions) |

**`from_frequencies`** builds a distribution from a frequency table (`scores` may be any
iterable, for example `range(41)`).

**`from_scores`** tabulates one observed score per examinee.

| Argument | Type | Description |
|---|---|---|
| `values` | array of shape `(n_examinees,)` | Observed scores. Missing values are not allowed; drop them first |
| `scores` | array, optional | The possible scores. Give this or `score_range`, not both |
| `score_range` | `(low, high)`, optional | Lowest and highest possible score; the possible scores are `increment` apart. If neither `scores` nor `score_range` is given, the observed range is used |
| `increment` | float, default `1.0` | Distance between possible scores when `scores` is not given |

**Raises**: `ScoreDistributionError` if the scores are not equally spaced and increasing, a
frequency is negative or not finite, all frequencies are zero, the score range is not a multiple
of the increment, or (`from_scores`) an observed score is not one of the possible scores.

| Attribute | Type | Description |
|---|---|---|
| `scores` | array | Possible scores |
| `frequencies` | array | Frequency of each possible score |
| `n_scores` | int | Number of possible scores |
| `increment` | float | Distance $\delta$ between adjacent possible scores |
| `n` | float | Total frequency (sample size) |
| `probabilities` | array | Relative frequency of each possible score |
| `cumulative` | array | Cumulative proportion $F(x_j)$ at each possible score |
| `mean` | float | Mean |
| `skewness` | float | Skewness (population form) |
| `kurtosis` | float | Kurtosis (population form; 3 for a normal distribution) |

| Method | Returns | Description |
|---|---|---|
| `variance(*, ddof=0)` | float | Variance. `ddof=0`: population form (divisor $N$), as Kolen & Brennan; `ddof=1`: sample form (divisor $N - 1$), as R `equate`. Other values raise `ScoreDistributionError` |
| `sd(*, ddof=0)` | float | Standard deviation, the square root of `variance` |
| `percentile_rank(values)` | array | Percentile rank (0–100) of scores, also between possible scores |
| `percentile(ranks)` | array | Score at given percentile ranks (0–100), the inverse of `percentile_rank`. Raises `ScoreDistributionError` for ranks outside 0–100 |
| `to_frame()` | `pandas.DataFrame` | One row per possible score: `score`, `frequency`, `probability`, `cumulative`, `percentile_rank` |

A possible score $x_j$ is treated as uniform on $[x_j - \delta/2,\ x_j + \delta/2)$. With $x^*$
the possible score nearest to $x$,

$$
P(x) = 100\Bigl\{F(x^* - \delta) + \frac{x - (x^* - \delta/2)}{\delta}
       \bigl[F(x^*) - F(x^* - \delta)\bigr]\Bigr\},
$$

which is 0 below $x_1 - \delta/2$ and 100 from $x_J + \delta/2$ on. `percentile` returns the mean
of the upper and lower percentiles of Kolen & Brennan; the two differ only where zero frequencies
make $F$ flat. Its values lie between $x_1 - \delta/2$ and $x_J + \delta/2$.

**Checked against**: R `equate` (percentile ranks: `equate::px`).

### `BivariateScoreDistribution`

```text
BivariateScoreDistribution(x_scores, y_scores, frequencies)
BivariateScoreDistribution.from_frequencies(*, x_scores, y_scores, frequencies) -> BivariateScoreDistribution
BivariateScoreDistribution.from_scores(x_values, y_values, *, x_scores=None, y_scores=None,
    x_range=None, y_range=None, x_increment=1.0, y_increment=1.0) -> BivariateScoreDistribution
```

Joint frequencies of two scores obtained by the same examinees: forms X and Y in a single group,
or a form (first variable) and the anchor (second variable) in an anchor-test design.

| Argument | Type | Description |
|---|---|---|
| `x_scores` | array of shape `(n_x_scores,)` | Possible scores of the first variable, equally spaced and increasing |
| `y_scores` | array of shape `(n_y_scores,)` | Possible scores of the second variable |
| `frequencies` | array of shape `(n_x_scores, n_y_scores)` | Non-negative joint frequencies; rows are scores of the first variable, columns of the second |

**`from_frequencies`** builds a joint distribution from a two-way frequency table.

**`from_scores`** cross-tabulates paired observed scores (one pair per examinee).

| Argument | Type | Description |
|---|---|---|
| `x_values`, `y_values` | arrays of shape `(n_examinees,)` | Observed scores on the two variables, in the same examinee order |
| `x_scores`, `y_scores` | arrays, optional | The possible scores of each variable |
| `x_range`, `y_range` | `(low, high)`, optional | Lowest and highest possible score of each variable, used when the possible scores are not given. Without either, the observed range is used |
| `x_increment`, `y_increment` | float, default `1.0` | Distance between possible scores when they are not given explicitly |

**Raises**: `ScoreDistributionError` if the scores or frequencies are invalid, all frequencies are
zero, the two arrays of `from_scores` differ in length, or an observed score is not one of the
possible scores.

| Attribute | Type | Description |
|---|---|---|
| `x_scores`, `y_scores` | arrays | Possible scores of the two variables |
| `frequencies` | array | Joint frequencies, shape `(n_x_scores, n_y_scores)` |
| `n` | float | Total frequency (number of examinees) |
| `probabilities` | array | Joint relative frequencies |
| `x`, `y` | `ScoreDistribution` | Marginal distributions of the first and the second variable |
| `correlation` | float | Pearson correlation between the two scores |

| Method | Returns | Description |
|---|---|---|
| `covariance(*, ddof=0)` | float | Covariance of the two scores (`ddof=0`: population form, `ddof=1`: sample form) |
| `conditional_moments(*, given)` | `pandas.DataFrame` | Moments of one score given every value of the other; `given` is `"x"` or `"y"` (below) |
| `to_frame()` | `pandas.DataFrame` | Long form, one row per score pair: `x_score`, `y_score`, `frequency`, `probability` |

**`conditional_moments(given="y")`** gives, for every possible score $y_k$, the conditional
distribution $p_{j|k} = p_{jk} / \sum_{j'} p_{j'k}$ of the first variable: its total frequency `n`
and

$$
\mu_k = \sum_j p_{j|k}\, x_j, \qquad \sigma_k^2 = \sum_j p_{j|k} (x_j - \mu_k)^2, \qquad
\sum_j p_{j|k} (x_j - \mu_k)^3 / \sigma_k^3, \qquad \sum_j p_{j|k} (x_j - \mu_k)^4 / \sigma_k^4 .
$$

(`mean`, `variance`, `skewness`, `kurtosis`; 3 for a normal distribution), one row per score
(index `y_score`). `given="x"` gives the same for the second variable given every $x_j$ (index
`x_score`). The moments are NaN where `n` is zero; skewness and kurtosis are NaN where the
conditional variance is zero. Comparing these moments between an observed joint distribution
and a presmoothed one shows how well a bivariate log-linear model fits (von Davier, Holland &
Thayer, 2004). **Checked against**: R `kequate::cdist`.

---

## Equating

### `equate`

```text
equate(x, y=None, *, method="equipercentile", design=None, ddof=0, synthetic_weight=None,
       standard_error=None, identity_weight=None) -> EquatingResult
```

Equate form X to the scale of form Y from their score distributions (Kolen & Brennan, 2014). The
data collection design follows from the inputs:

- two `ScoreDistribution` objects: equivalent groups;
- one `BivariateScoreDistribution`: a single group, whose two margins are equated;
- two `BivariateScoreDistribution` objects: non-equivalent groups with an anchor test. The first
  holds form X and the anchor in the population that took X, the second form Y and the anchor in
  the population that took Y; in both, the anchor is the second variable.

| Argument | Type | Description |
|---|---|---|
| `x` | `ScoreDistribution` / `BivariateScoreDistribution` | Distribution of form X (equivalent groups); the joint distribution of forms X and Y (single group); or the joint distribution of form X and the anchor (non-equivalent groups) |
| `y` | `ScoreDistribution` / `BivariateScoreDistribution`, optional | Distribution of form Y from an independent, equivalent group, or the joint distribution of form Y and the anchor in the other population. Omit it for a single group |
| `method` | str or method object, default `"equipercentile"` | `"identity"`, `"mean"`, `"linear"` or `"equipercentile"` for equivalent groups and a single group; `"tucker"`, `"braun_holland"`, `"chained_linear"`, `"frequency_estimation"`, `"chained_equipercentile"` or `"nominal_weights"` for non-equivalent groups; `"circle_arc"` for every design. Methods with options are objects: [`LevineObserved`](#levineobserved) and [`LevineTrue`](#levinetrue) (non-equivalent groups), [`NominalWeights`](#nominalweights), [`CircleArc`](#circlearc). `"nominal_weights"` and `"circle_arc"` are short for `NominalWeights()` and `CircleArc()` |
| `design` | `"equivalent_groups"` / `"single_group"` / `"nonequivalent_groups"`, optional | The data collection design. It follows from the inputs, so it need not be given; if it is, it must agree with them |
| `ddof` | `0` / `1`, default `0` | Delta degrees of freedom of the variances and covariances in the linear methods: 0 (population form, as Kolen & Brennan) or 1 (sample form, as R `equate`). The Braun–Holland method always uses the moments of the synthetic distributions |
| `synthetic_weight` | float, optional | Weight $w_1$ of the population that took form X, between 0 and 1, for the Tucker, Levine observed-score, Braun–Holland, frequency-estimation and nominal weights methods (also as the middle point of a circle arc). Default: proportional to the sample sizes, $w_1 = N_1 / (N_1 + N_2)$. Other methods ignore it |
| `standard_error` | `"analytic"` / `"analytic_normal"` / [`Bootstrap`](#bootstrap), optional | Compute standard errors of equating at the possible scores of form X. By default none are computed |
| `identity_weight` | float, optional | Weight $w_I$ of the identity function, between 0 and 1: the result is the average $(1 - w_I)\,e_Y(x) + w_I\,x$ of the method's function and the identity. By default the function is not averaged |

**Deprecated since 0.2.0, removed in 0.3.0**: the arguments `anchor`, `n_replications` and `rng`,
the strings `"levine_observed"` and `"levine_true"` with `anchor=`, and
`standard_error="bootstrap"`. They still work and issue a `DeprecationWarning`. Use
`method=LevineObserved(anchor=...)`, `method=LevineTrue(anchor=...)` and
`standard_error=Bootstrap(rng=..., n_replications=...)`. Giving the old and the new form together
raises `SpecificationError`.

**Methods for equivalent groups and a single group**, with $P$ the percentile-rank function of X
(as a proportion) and $Q^{-1}$ the percentile function of Y:

| `method` | Equating function |
|---|---|
| `"identity"` | $e_Y(x) = x$ |
| `"mean"` | $e_Y(x) = x - \mu_X + \mu_Y$ |
| `"linear"` | $e_Y(x) = \dfrac{\sigma_Y}{\sigma_X}(x - \mu_X) + \mu_Y$ |
| `"equipercentile"` | $e_Y(x) = Q^{-1}(P(x))$ |

**Methods for non-equivalent groups with an anchor test.** Population 1 takes X and the anchor V,
population 2 takes Y and V. `"tucker"`, `LevineObserved` and `"braun_holland"` equate linearly
in the synthetic population with weights $w_1$ and $w_2 = 1 - w_1$,

$$
l_Y(x) = \frac{\sigma_s(Y)}{\sigma_s(X)}\,[x - \mu_s(X)] + \mu_s(Y) .
$$

For the Tucker and Levine observed-score methods the synthetic moments are

$$
\begin{aligned}
\mu_s(X) &= \mu_1(X) - w_2 \gamma_1 [\mu_1(V) - \mu_2(V)] \\
\mu_s(Y) &= \mu_2(Y) + w_1 \gamma_2 [\mu_1(V) - \mu_2(V)] \\
\sigma_s^2(X) &= \sigma_1^2(X) - w_2 \gamma_1^2 [\sigma_1^2(V) - \sigma_2^2(V)]
                 + w_1 w_2 \gamma_1^2 [\mu_1(V) - \mu_2(V)]^2 \\
\sigma_s^2(Y) &= \sigma_2^2(Y) + w_1 \gamma_2^2 [\sigma_1^2(V) - \sigma_2^2(V)]
                 + w_1 w_2 \gamma_2^2 [\mu_1(V) - \mu_2(V)]^2
\end{aligned}
$$

with $\gamma_1$ as follows ($\gamma_2$ likewise from Y and V in population 2):

| Method | $\gamma_1$ |
|---|---|
| Tucker | $\sigma_1(X, V) / \sigma_1^2(V)$ |
| Levine, internal anchor | $\sigma_1^2(X) / \sigma_1(X, V)$ |
| Levine, external anchor | $[\sigma_1^2(X) + \sigma_1(X, V)] / [\sigma_1^2(V) + \sigma_1(X, V)]$ |

The Braun–Holland method takes the synthetic means and standard deviations from the
frequency-estimation distributions $f_s(x) = w_1 f_1(x) + w_2 \sum_v f_1(x \mid v) h_2(v)$ and
$g_s(y) = w_1 \sum_v g_2(y \mid v) h_1(v) + w_2 g_2(y)$. The other methods:

| `method` | Equating function |
|---|---|
| `LevineTrue` | $l_Y(x) = \dfrac{\gamma_2}{\gamma_1}[x - \mu_1(X)] + \mu_2(Y) + \gamma_2 [\mu_1(V) - \mu_2(V)]$ |
| `"chained_linear"` | $l_Y(x) = \mu_2(Y) + \dfrac{\sigma_2(Y)}{\sigma_2(V)} \Bigl[\mu_1(V) + \dfrac{\sigma_1(V)}{\sigma_1(X)}(x - \mu_1(X)) - \mu_2(V)\Bigr]$ |
| `"frequency_estimation"` | $e_Y(x) = Q_s^{-1}(P_s(x))$, with the percentile-rank functions of $f_s$ and $g_s$ |
| `"chained_equipercentile"` | $e_Y(x) = Q_2^{-1}\bigl(H_2(H_1^{-1}(P_1(x)))\bigr)$: X to the anchor in population 1, the anchor to Y in population 2 |

Pass presmoothed joint distributions ([`presmooth`](#presmooth)) to smooth the equipercentile
methods.

**Methods for small samples.** `"nominal_weights"` (non-equivalent groups; Babcock, Albano &
Raymond, 2012) is mean equating in the synthetic population, $e_Y(x) = x - \mu_s(X) + \mu_s(Y)$,
with the synthetic means above and the Tucker $\gamma$ replaced by ratios of the numbers of items
of form X, form Y and the anchor,

$$
\gamma_1 = \frac{K_X}{K_V}, \qquad \gamma_2 = \frac{K_Y}{K_V} .
$$

`"circle_arc"` (every design; Livingston & Kim, 2009) draws an arc of a circle through a low
point $(x_L, y_L)$, a high point $(x_H, y_H)$ and a middle point $(x_M, y_M)$. With
$\ell(x) = y_L + \frac{y_H - y_L}{x_H - x_L}(x - x_L)$ the line through the end points, the
symmetric arc is the circle through the three points,

$$
e_Y(x) = y_c \pm \sqrt{r^2 - (x - x_c)^2},
$$

and the simplified arc adds to $\ell$ the circle through $(x_L, 0)$, $(x_M, y_M^*)$ and
$(x_H, 0)$, where $y_M^* = y_M - \ell(x_M)$:

$$
e_Y(x) = \ell(x) + y_c^* \pm \sqrt{r^{*2} - (x - x_c^*)^2}, \qquad x_c^* = \frac{x_L + x_H}{2},
$$

$$
y_c^* = \frac{x_L^2 (x_H - x_M) - (x_M^2 + y_M^{*2})(x_H - x_L) + x_H^2 (x_M - x_L)}
             {2\,y_M^* (x_L - x_H)}, \qquad
r^* = \sqrt{(x_c^* - x_L)^2 + y_c^{*2}} .
$$

The sign is that of $y_M - \ell(x_M)$; if the middle point lies on $\ell$, the result is $\ell$.
The end points default to the lowest and the highest possible scores. The middle point is
$(\mu_X, \mu_Y)$ for equivalent groups and a single group. With an anchor test,
`CircleArc(midpoint=...)` names the method that supplies it: $(\mu_s(X), \mu_s(Y))$ for
`"nominal_weights"`, `"tucker"`, `LevineObserved` and `"braun_holland"`;
$(\mu_1(X),\ \mu_2(Y) + \mu_1(V) - \mu_2(V))$ for `"chained_mean"`; and
$(\mu_1(X),\ \mu_2(Y) + \frac{\sigma_2(Y)}{\sigma_2(V)}[\mu_1(V) - \mu_2(V)])$ for
`"chained_linear"`.

`identity_weight` $w_I$ averages the equating function of any method with the identity (the
synthetic function of Kim, von Davier & Haberman, 2008):

$$
e_Y^{\mathrm{syn}}(x) = (1 - w_I)\,e_Y(x) + w_I\,x .
$$

**Standard errors** (`standard_error`):

- `"analytic"`: the delta method without a distributional assumption. The linear methods are
  functions of the means, variances and covariances of the samples, whose sampling covariance
  uses the third and fourth central moments of the observed distributions (Kolen, 1985;
  Zu & Yuan, 2012); for linear equating of equivalent groups this is the formula of Braun &
  Holland (1982). The Braun–Holland method is differentiated with respect to the cell
  probabilities of the two joint distributions. Equipercentile equating of equivalent groups uses
  the formula of Lord (1982).
- `"analytic_normal"`: the same with the sampling covariance of the moments under (bivariate)
  normality. It exists for the methods that depend on moments only.
- [`Bootstrap(rng=..., n_replications=1000)`](#bootstrap): resamples $N$ examinees with
  replacement from each sample (the cells of a joint distribution, so the dependence between its
  two scores is kept), equates each of the `n_replications` samples and takes the standard
  deviation (divisor $B - 1$) of the equated scores.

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
| circle_arc | yes | yes (not with `midpoint="braun_holland"`) | yes |
| any method with `identity_weight` | if the method has one | if the method has one | yes |

The variances and covariances plugged into the analytic formulas follow `ddof`; third and fourth
moments always divide by $N$. All three options treat the frequencies as observed: for a
presmoothed distribution they ignore that a model was fitted (the bootstrap draws from the
smoothed distribution without refitting it) and take the total frequency as the sample size.

Nominal weights mean equating is linear in the sample means, with the constant
$c = w_2\gamma_1 + w_1\gamma_2$, so its variance is exact and the same at every score:

$$
\mathrm{SE}^2 = \frac{\sigma_1^2(X) - 2c\,\sigma_1(X, V) + c^2\sigma_1^2(V)}{N_1}
+ \frac{\sigma_2^2(Y) - 2c\,\sigma_2(Y, V) + c^2\sigma_2^2(V)}{N_2} .
$$

A circle arc depends on the data through its middle point only, so its standard error follows
from the covariance of the middle point and the derivatives of the arc with respect to it; it
is zero at the end points, which are fixed. With `identity_weight` the standard error of every
method is multiplied by $1 - w_I$, because the identity is not estimated.

**Returns**: [`EquatingResult`](#equatingresult)

**Raises**: `SpecificationError` if the inputs do not match a supported design, the method does
not belong to the design, a required argument is missing, a variance or covariance the method
divides by is not positive, the requested analytic standard error does not exist for the method,
`design` does not agree with the inputs, a circle arc cannot pass through its three points, or a
deprecated argument is given together with its replacement.

**Warns**: `DeprecationWarning` for the deprecated arguments above.

**Warns**: `SparseDataWarning`. Braun–Holland and frequency-estimation methods: an anchor score
was observed in one population only. Bootstrap: some bootstrap samples could not be equated and
were left out.

**Checked against**: R `equate::equate` with `type = "mean"`, `"linear"` and `"equipercentile"`;
with `method = "tucker"`, `"levine"`, `"braun/holland"`, `"chained"` and `"frequency estimation"`
for the anchor test; its analytic standard errors where `equate` has them (linear and
equipercentile equating of equivalent groups, Tucker, Levine observed score, chained linear), and
`equate::bootstrap` (a statistical comparison of two Monte Carlo estimates). Equipercentile
equating, the anchor-test methods and the analytic standard errors are also checked against
independent R implementations of the published formulas. Nominal weights and circle-arc
equating: `equate::equate` with `method = "nominal weights"` and `type = "circle-arc"`, and the
published formulas written out in R; averaging with the identity: `equate::composite`. R has no
analytic standard errors for these three; flexpyequate's are checked against closed forms, an
independent numerical delta method and simulation.

### `EquatingResult`

An equating function from form X to the scale of form Y, returned by [`equate`](#equate).

| Attribute | Type | Description |
|---|---|---|
| `method` | str | The name of the equating method (`"levine_observed"`, `"circle_arc"`, ... also when an object was passed) |
| `method_options` | method object / `None` | The object that specified the method: [`CircleArc`](#circlearc), [`NominalWeights`](#nominalweights), [`LevineObserved`](#levineobserved) or [`LevineTrue`](#levinetrue) (for `"circle_arc"` and `"nominal_weights"` the object they stand for); `None` for a method without options |
| `details` | details object / `None` | What the method used after resolving its defaults from the data, in one class per method ([details of the methods](#details-of-the-methods)); `None` for a method without such values |
| `identity_weight` | float / `None` | Weight $w_I$ of the identity, if the function was averaged with it. `equated`, `slope`, `intercept` and `transform` then describe the averaged function |
| `design` | str | `"equivalent_groups"`, `"single_group"` or `"nonequivalent_groups"` |
| `x`, `y` | `ScoreDistribution` | The distributions of form X and form Y that were equated: the margins for a single group; for non-equivalent groups, form X in the population that took it and form Y in the population that took it. For frequency estimation they are the distributions of X and Y in the synthetic population (total frequency $N_1 + N_2$) |
| `scores` | array | The possible scores of form X |
| `equated` | array | Form-Y equivalents $e_Y(x_j)$ of the possible scores of form X |
| `slope`, `intercept` | float / `None` | Coefficients of $e_Y(x) = \mathrm{intercept} + \mathrm{slope}\,x$ for the linear methods (including identity, mean and nominal weights); `None` for the equipercentile methods and circle-arc equating |
| `ddof` | int | Delta degrees of freedom used for the variances and covariances of the linear methods |
| `see` | array / `None` | Standard error of equating at each possible score of form X, if `standard_error` was asked for |
| `standard_error_method` | str / `None` | How `see` was obtained: `"analytic"`, `"analytic_normal"` or `"bootstrap"`; `None` without standard errors |
| `n_replications` | int / `None` | Bootstrap: the number of bootstrap samples that `see` is based on (samples that could not be equated are left out) |
| `bootstrap_mean` | array / `None` | Bootstrap: mean of the equated scores over the bootstrap samples. Its difference from `equated` estimates the bias of the equating function |
| `bootstrap_bias` | array / `None` | Bootstrap: `bootstrap_mean` minus the criterion of [`Bootstrap`](#bootstrap) (by default `equated`) |
| `bootstrap_rmse` | array / `None` | Bootstrap: root mean squared error against the criterion, $\sqrt{\frac{1}{B}\sum_b [\hat e_b(x) - \mathrm{criterion}(x)]^2}$, which equals $\sqrt{\mathrm{bias}^2 + \frac{B - 1}{B}\,\mathrm{see}^2}$ |

| Member | Returns | Description |
|---|---|---|
| `table` (property) | `pandas.DataFrame` | Conversion table: `score` (form X) and `equated` (form-Y equivalent), and `see` when standard errors were computed |
| `moments` (property) | `pandas.DataFrame` | Rows `x`, `y` and `equated`; columns `mean`, `sd`, `skewness`, `kurtosis` (population forms). The `equated` row describes $e_Y(X)$, which takes the value $e_Y(x_j)$ with the relative frequency of $x_j$ |
| `transform(values)` | array | Form-Y equivalents of arbitrary form-X scores (also between possible scores), same shape as `values`. Scores outside the score range are accepted: a method with a `slope` continues its line; an equipercentile method returns the equivalent of percentile rank 0 or 100, the mean of the upper and lower percentiles of form Y at that rank (the end of the form-Y range when form Y has observations at its lowest or highest possible score, otherwise the middle of the stretch without observations; R `equate` returns the end of the range) |

**Deprecated since 0.2.0, removed in 0.3.0**: the attributes `synthetic_weight`, `anchor`, `gamma`,
`synthetic_moments` and `anchor_distributions` of the result. They are attributes of `details`
now; reading them from the result still works and issues a `DeprecationWarning`. The same holds
for the attribute `standard_error` of the result, which held the name of the method and not the
values: it is `standard_error_method` now (the values are in `see`).

### `LevineObserved`

```text
LevineObserved(*, anchor)
```

Levine observed-score linear equating (formulas under [`equate`](#equate)). Pass it as `method` of
`equate`, or as `midpoint` of [`CircleArc`](#circlearc).

| Argument | Type | Description |
|---|---|---|
| `anchor` | `"internal"` / `"external"` | `"internal"` if the anchor items count towards the total scores, `"external"` if the anchor is scored separately. The two give different $\gamma$, so there is no default |

**Raises**: `SpecificationError` if `anchor` is not one of the two choices.

### `LevineTrue`

```text
LevineTrue(*, anchor)
```

Levine true-score linear equating (formula under [`equate`](#equate)). Pass it as `method` of
`equate`. `anchor` is as for [`LevineObserved`](#levineobserved).

### `NominalWeights`

```text
NominalWeights(*, n_items_x=None, n_items_y=None, n_items_anchor=None)
```

Nominal weights mean equating (Babcock, Albano & Raymond, 2012; formulas under
[`equate`](#equate)). Pass it as `method` of `equate`, or as `midpoint` of
[`CircleArc`](#circlearc). `method="nominal_weights"` is short for `NominalWeights()`.

| Argument | Type | Description |
|---|---|---|
| `n_items_x`, `n_items_y`, `n_items_anchor` | float, optional | The numbers of items $K_X$, $K_Y$ and $K_V$ of form X, form Y and the anchor. Give all three or none. By default each is the number of score steps of its scale, (highest − lowest possible score) / increment, which is the number of items for number-right scores |

Babcock, Albano & Raymond (2012) write the method for an internal anchor, where $K_X$ and $K_Y$
count all items of a form, the anchor items included; they do not treat an external anchor.

**Raises**: `SpecificationError` if only some of the three numbers are given, or one is not a
positive finite number.

### `CircleArc`

```text
CircleArc(*, arc="simplified", midpoint=None, low_point=None, high_point=None)
```

Circle-arc equating (Livingston & Kim, 2009; formulas under [`equate`](#equate)). Pass it as
`method` of `equate`. `method="circle_arc"` is short for `CircleArc()`.

| Argument | Type | Description |
|---|---|---|
| `arc` | `"simplified"` / `"symmetric"`, default `"simplified"` | The simplified arc (the line through the end points plus an arc; the form that Livingston & Kim, 2009, propose) or the symmetric arc (the circle through the three points; Kim & Livingston, 2010) |
| `midpoint` | str / `NominalWeights` / `LevineObserved`, optional | With an anchor test (required there, not allowed otherwise): the method that equates the mean of form X, `"nominal_weights"`, `"tucker"`, `"braun_holland"`, `"chained_mean"` or `"chained_linear"`, a [`NominalWeights`](#nominalweights) object with the numbers of items, or a [`LevineObserved`](#levineobserved) object. Livingston & Kim (2009) propose `"chained_linear"` |
| `low_point`, `high_point` | `(float, float)`, optional | The end points as pairs (form-X score, form-Y score). By default the lowest possible scores and the highest possible scores of the two forms. Livingston & Kim (2009) take the lowest *meaningful* scores as the low point and recommend the scores expected by chance for multiple-choice tests, for example `low_point=(10, 10)` for 40 four-option items on each form |

Scores below a low point that is not the bottom of the scale are equated by the line from the
lowest possible scores to the low point (Livingston & Kim, 2009), and scores above a high point
that is not the top of the scale by the line from the high point to the highest possible scores.

**Raises**: `SpecificationError` if `arc` or `midpoint` is not one of the choices, an end point is
not a pair of finite numbers, or the low point does not lie below the high point on the form-X
scale.

### `Bootstrap`

```text
Bootstrap(*, rng, n_replications=1000, criterion=None)
```

Bootstrap standard errors of equating (Kolen & Brennan, 2014). Pass it as `standard_error` of
[`equate`](#equate). Every replication draws $N$ examinees with replacement from every sample and
repeats the whole procedure.

| Argument | Type | Description |
|---|---|---|
| `rng` | `numpy.random.Generator` / int | Random number generator or non-negative integer seed. Required, so that a result can be reproduced |
| `n_replications` | int, default `1000` | Number of bootstrap samples, at least 2 |
| `criterion` | array-like, optional | Criterion equating function for `bootstrap_bias` and `bootstrap_rmse` of the result: one value per possible score of form X. By default the function estimated from the whole sample |

It is also the `standard_error` of [`standard_error_of_difference`](#standard_error_of_difference),
where `criterion` is not used.

**Raises**: `SpecificationError` if `rng` is neither a generator nor a non-negative integer,
`n_replications` is not an integer of at least 2, or `criterion` is not a one-dimensional array
of finite numbers; from `equate` if its length is not the number of possible scores.

**Checked against**: bias and RMSE against `equate::bootstrap(crit = )`: computed from R's own
replications they agree to rounding error; with flexpyequate's samples, statistically.

### Details of the methods

`EquatingResult.details` is an object of one of these classes. `synthetic_moments` is a
`pandas.DataFrame` with the mean and standard deviation of X and Y in the synthetic population
(rows `x`, `y`; columns `mean`, `sd`); it is left out when two details objects are compared.

#### `TuckerDetails`

| Attribute | Type | Description |
|---|---|---|
| `synthetic_weight` | float | Weight $w_1$ of the population that took form X in the synthetic population |
| `gamma` | `(float, float)` | The regression slopes $(\gamma_1, \gamma_2)$ |
| `synthetic_moments` | `pandas.DataFrame` / `None` | As above; `None` when the method only supplies the middle point of a circle arc |

#### `LevineObservedDetails`

| Attribute | Type | Description |
|---|---|---|
| `anchor` | str | `"internal"` or `"external"` |
| `synthetic_weight` | float | Weight $w_1$ of the population that took form X |
| `gamma` | `(float, float)` | $(\gamma_1, \gamma_2)$ of the Levine method |
| `synthetic_moments` | `pandas.DataFrame` / `None` | As above; `None` for the middle point of a circle arc |

#### `LevineTrueDetails`

| Attribute | Type | Description |
|---|---|---|
| `anchor` | str | `"internal"` or `"external"` |
| `gamma` | `(float, float)` | $(\gamma_1, \gamma_2)$ of the Levine method |

#### `BraunHollandDetails`

| Attribute | Type | Description |
|---|---|---|
| `synthetic_weight` | float | Weight $w_1$ of the population that took form X |
| `synthetic_moments` | `pandas.DataFrame` / `None` | As above; `None` for the middle point of a circle arc |

#### `FrequencyEstimationDetails`

| Attribute | Type | Description |
|---|---|---|
| `synthetic_weight` | float | Weight $w_1$ of the population that took form X |
| `synthetic_moments` | `pandas.DataFrame` | As above |

#### `ChainedEquipercentileDetails`

| Attribute | Type | Description |
|---|---|---|
| `anchor_distributions` | pair of `ScoreDistribution` | The anchor distributions in the population that took X and in the population that took Y |

#### `NominalWeightsDetails`

| Attribute | Type | Description |
|---|---|---|
| `n_items_x`, `n_items_y`, `n_items_anchor` | float | The numbers of items of form X, form Y and the anchor: as given, or the numbers of score steps of the three scales |
| `synthetic_weight` | float | Weight $w_1$ of the population that took form X |
| `gamma` | `(float, float)` | $(\gamma_1, \gamma_2) = (K_X / K_V, K_Y / K_V)$ |
| `synthetic_moments` | `pandas.DataFrame` / `None` | Means of X and Y in the synthetic population (the method estimates no standard deviation, so `sd` is NaN); `None` for the middle point of a circle arc |

#### `CircleArcDetails`

| Attribute | Type | Description |
|---|---|---|
| `arc` | str | `"simplified"` or `"symmetric"` |
| `midpoint_method` | str / `None` | With an anchor test: the method that gave the middle point; `None` otherwise (the middle point is then the pair of means) |
| `low_point`, `midpoint`, `high_point` | `(float, float)` | The three points $(x, y)$ the arc passes through |
| `center` | `(float, float)` / `None` | Center of the circle in the formula (for the simplified arc, of the circle that is added to the line through the end points); `None` when the middle point lies on that line |
| `radius` | float / `None` | Radius of that circle; `None` when the middle point lies on the line |
| `midpoint_details` | details object / `None` | What the method of the middle point used (`NominalWeightsDetails`, `TuckerDetails`, `LevineObservedDetails` or `BraunHollandDetails`, with `synthetic_moments` `None`); `None` without an anchor test and for the chained middle points |

---

## Evaluation

### `standard_error_of_difference`

```text
standard_error_of_difference(x, y=None, *, methods, standard_error="analytic", design=None,
                             ddof=0, synthetic_weight=None) -> pandas.DataFrame
```

Standard error of the difference between two methods of [`equate`](#equate) on the same data
(SEED; von Davier, Holland & Thayer, 2004, define it for kernel equating):

$$
\mathrm{SEED}(x) = \sqrt{\operatorname{Var}\bigl[\hat e_1(x) - \hat e_2(x)\bigr]}
= \sqrt{\operatorname{Var}[\hat e_1(x)] + \operatorname{Var}[\hat e_2(x)]
- 2 \operatorname{Cov}[\hat e_1(x), \hat e_2(x)]} .
$$

The two estimates come from the same samples, so the SEED cannot be obtained from the two
standard errors of equating.

| Argument | Type | Description |
|---|---|---|
| `x`, `y` | distributions | The data, as for [`equate`](#equate) |
| `methods` | tuple of two methods | Each a string or a method object, as `method` of [`equate`](#equate). The difference is the first minus the second |
| `standard_error` | `"analytic"` / `"analytic_normal"` / [`Bootstrap`](#bootstrap), default `"analytic"` | How the SEED is computed (below) |
| `design` | str, optional | The data collection design, as for [`equate`](#equate) |
| `ddof` | int, default `0` | Delta degrees of freedom of the variances and covariances, for both methods |
| `synthetic_weight` | float, optional | Weight of the population that took form X in the synthetic population, for both methods (anchor-test methods that use it) |

**Returns**: `pandas.DataFrame` with the columns `score` (possible scores of form X),
`difference` ($\hat e_1(x) - \hat e_2(x)$) and `seed`.

- `"analytic"`, `"analytic_normal"`: the delta method on the difference. Both methods must be
  functions of the means, variances and covariances $\theta$ of the samples: identity, mean,
  linear, Tucker, Levine, chained linear, nominal weights, and circle arc (not with the
  Braun–Holland middle point). With $g_k(x) = \partial e_k(x)/\partial\theta$ and
  $\Omega = \operatorname{Cov}(\hat\theta)$ as for the standard errors of `equate`,

$$
\mathrm{SEED}(x)^2 = [g_1(x) - g_2(x)]^\top\, \Omega\, [g_1(x) - g_2(x)] .
$$

- `"analytic"` with equipercentile equating of equivalent groups, against the identity, mean,
  linear or circle-arc method (Moses & Zhang, 2011): both functions are differentiated with
  respect to the score probabilities of the two forms, whose covariance is that of two
  independent multinomial samples. With these derivatives the variance of the equipercentile
  equivalent of $x_{j^*}$ has $[F(x_{j^*-1}) + r_{j^*}/4 - p^2]/N_X$ in the term of form X
  ($p$ the percentile rank of $x_{j^*}$ as a proportion, $r_{j^*}$ its relative frequency),
  where the formula of Lord (1982), which `equate` uses for the standard error of equating, has
  $p(1 - p)/N_X$. The SEED of equipercentile equating against the identity is therefore a little
  smaller than that standard error.
- [`Bootstrap`](#bootstrap): every bootstrap sample is equated with both methods, and the SEED is
  the standard deviation (divisor $B - 1$) of the differences. It is available for every pair
  of methods.

**Raises**: `SpecificationError` if `methods` is not a pair, a method is unknown or not
available for the design, or the analytic SEED does not exist for the pair (use the bootstrap).

**Checked against**: the bootstrap SEED against the standard deviation of the differences of
`equate::bootstrap`. R has no analytic SEED for these methods; flexpyequate's is checked against
exact identities (the SEED against the identity equals the standard error of equating), a closed
form, an independent numerical delta method over all cell probabilities, simulation and the
bootstrap.

For the difference between two kernel equating functions see
[`KernelEquatingResult.standard_error_of_difference`](#kernelequatingresult).

### `population_invariance`

```text
population_invariance(total, subgroups, *, weights=None, ddof=0) -> PopulationInvariance
```

How much an equating function depends on the subpopulation (Dorans & Holland, 2000). The
population $P$ is divided into subpopulations $P_j$ with weights $w_j$; $e_P$ is the function
computed on $P$, $e_{P_j}$ the one computed on $P_j$, and $\sigma_{YP}$ the standard deviation
of form Y in $P$:

$$
\mathrm{RMSD}(x) = \frac{\sqrt{\sum_j w_j\,[e_{P_j}(x) - e_P(x)]^2}}{\sigma_{YP}}, \qquad
\mathrm{REMSD} = \frac{\sqrt{\sum_j w_j\, E_P\{[e_{P_j}(X) - e_P(X)]^2\}}}{\sigma_{YP}},
$$

where $E_P$ averages over the distribution of form X in $P$. Both are zero when the function is
the same in every subpopulation. (Dorans & Holland link Y to X and divide by the standard
deviation of X.)

| Argument | Type | Description |
|---|---|---|
| `total` | [`EquatingResult`](#equatingresult) / [`KernelEquatingResult`](#kernelequatingresult) | The function computed on the whole population, for equivalent groups or a single group. Its `x` is the distribution for $E_P$, its `y` gives $\sigma_{YP}$ |
| `subgroups` | sequence of results | The functions computed on the subpopulations, with the same possible scores of form X |
| `weights` | array-like, optional | The weights $w_j$: non-negative, summing to 1. By default proportional to the numbers of examinees of form X in the subgroups |
| `ddof` | int, default `0` | Delta degrees of freedom of $\sigma_{YP}$: 0 or 1 |

**Returns**: [`PopulationInvariance`](#populationinvariance).

**Raises**: `SpecificationError` if a result is not for equivalent groups or a single group, the
possible scores differ, there is no subgroup, or the weights are not as described.

**Checked against**: the formulas written out in R on equatings of `equate` (mean, linear and
equipercentile; two and three subgroups), and the closed forms of Dorans & Holland for linear
functions with the same slope.

### `PopulationInvariance`

Returned by [`population_invariance`](#population_invariance).

| Attribute | Type | Description |
|---|---|---|
| `scores` | array | The possible scores of form X |
| `rmsd` | array | $\mathrm{RMSD}(x)$ at each possible score, in units of the standard deviation of form Y in the whole population |
| `remsd` | float | $\mathrm{REMSD}$, in the same units |
| `weights` | array | The weights $w_j$ of the subpopulations |
| `differences` | array, shape `(n_subgroups, n_scores)` | $e_{P_j}(x) - e_P(x)$, in score units of form Y |
| `sd_y` | float | $\sigma_{YP}$ |
| `table` (property) | `pandas.DataFrame` | Columns `score` and `rmsd` |

### `average_equatings`

```text
average_equatings(functions, *, weights=None) -> CompositeEquatingResult
```

Weighted average of equating functions from form X to form Y (Albano, 2016):

$$
\mathrm{avg}_Y(x) = \sum_h w_h\, e_h(x), \qquad w_h \ge 0, \quad \sum_h w_h = 1
$$

The average of linear functions is linear. In general the average is not symmetric: the inverse
of the average from X to Y is not the average of the functions from Y to X.

| Argument | Type | Description |
|---|---|---|
| `functions` | sequence of [`EquatingResult`](#equatingresult), [`KernelEquatingResult`](#kernelequatingresult) or [`CompositeEquatingResult`](#compositeequatingresult) | Functions with the same possible scores of form X and of form Y |
| `weights` | array-like, optional | One non-negative weight per function, summing to 1. Equal weights by default |

**Returns**: [`CompositeEquatingResult`](#compositeequatingresult) with `kind="average"`.

**Raises**: `SpecificationError` if `functions` is empty or holds something else than equating
results, the possible scores differ, or the weights are not as described.

**Checked against**: `equate::composite`; the average with the identity equals
`equate(..., identity_weight=...)`.

### `compose_equatings`

```text
compose_equatings(links) -> CompositeEquatingResult
```

Chain of equating functions through intermediate forms: $e_1$ from X to $Y_1$, $e_2$ from $Y_1$
to $Y_2$, and so on,

$$
\mathrm{chain}(x) = e_L\bigl(\cdots e_2(e_1(x)) \cdots\bigr) .
$$

Each link is evaluated at the equated scores of the one before it (its `transform`). A chain of
linear functions is linear: two links give the slope $b_2 b_1$ and the intercept $c_2 + b_2 c_1$.

| Argument | Type | Description |
|---|---|---|
| `links` | sequence of [`EquatingResult`](#equatingresult), [`KernelEquatingResult`](#kernelequatingresult) or [`CompositeEquatingResult`](#compositeequatingresult) | At least two functions, in the order in which they are applied. The possible scores of form Y of every link must be the possible scores of form X of the next |

**Returns**: [`CompositeEquatingResult`](#compositeequatingresult) with `kind="chain"`.

**Raises**: `SpecificationError` if there are fewer than two links, something else than an
equating result is given, or the score scales of consecutive links do not match.

**Checked against**: R `equate`, converting the equated scores of one equating with the next
(`equate(scores, y = equating)`), for linear, equipercentile and mixed chains of two and three
links.

### `CompositeEquatingResult`

A weighted average or a chain of equating functions. Returned by
[`average_equatings`](#average_equatings) and [`compose_equatings`](#compose_equatings).

| Attribute | Type | Description |
|---|---|---|
| `kind` | str | `"average"` or `"chain"` |
| `components` | tuple | The functions that were combined, in the order given |
| `weights` | tuple of float / `None` | The weights of an average; `None` for a chain |
| `scores` | array | The possible scores of form X (of the first link of a chain) |
| `equated` | array | The equivalents of `scores` on the scale of form Y (of the last link of a chain) |
| `slope`, `intercept` | float / `None` | Coefficients of $e(x) = \mathrm{intercept} + \mathrm{slope}\,x$ when every component is linear; `None` otherwise |
| `target_scores` | array | The possible scores of the form that the function leads to |

| Member | Returns | Description |
|---|---|---|
| `table` (property) | `pandas.DataFrame` | Columns `score` and `equated` |
| `transform(values)` | array | Equivalents of arbitrary form-X scores, same shape as `values` |

Standard errors of averages and chains are not provided.

---

## Presmoothing

### `presmooth`

```text
presmooth(distribution, *, degree=None, cross_terms=((1, 1),), indicators=(),
          additional_terms=None, max_iterations=100, tolerance=1e-12) -> LoglinearResult
```

Presmooth a score distribution with a polynomial log-linear model (Holland & Thayer, 2000),
fitted by maximum likelihood (Newton's method). For one score with frequencies $n_j$,

$$
\log m_j = \beta_0 + \sum_{i=1}^{C} \beta_i\, x_j^{\,i},
$$

and for the joint distribution of two scores

$$
\log m_{jk} = \beta_0 + \sum_{i=1}^{C_X} \beta_{Xi}\, x_j^{\,i}
              + \sum_{i=1}^{C_Y} \beta_{Yi}\, y_k^{\,i}
              + \sum_{(a, b)} \beta_{ab}\, x_j^{\,a} y_k^{\,b} .
$$

The fitted distribution has the observed total and the same first $C$ moments as the observed
one; the bivariate model also preserves the cross moments $E[X^a Y^b]$ of the included cross
terms.

| Argument | Type | Description |
|---|---|---|
| `distribution` | `ScoreDistribution` / `BivariateScoreDistribution` | The observed distribution |
| `degree` | int / `(int, int)`, optional | Polynomial degree $C$ (default 6) for one score, or $(C_X, C_Y)$ (default `(6, 6)`) for a joint distribution. It is R `equate`'s `degrees` and the degree of the polynomial in a `glm` formula |
| `cross_terms` | sequence of `(int, int)`, default `((1, 1),)` | Joint distributions only: the powers $(a, b)$ of the cross terms $x^a y^b$. An empty sequence gives a model in which the two scores are independent |
| `indicators` | sequence of scores or of sequences of scores, default `()` | One score only: indicator terms $\beta_S\, 1\{x_j \in S\}$ for sets $S$ of scores that the polynomial cannot follow, such as the score 0 or the multiples of 5. Each element is one term: a score, or several scores that share the term, e.g. `[0, (5, 10, 15)]`. The fitted total over $S$ equals the observed one; for a single score the fitted frequency equals the observed frequency |
| `additional_terms` | mapping of str to array, optional | Joint distributions only: further terms $\gamma_t\, u_{t,jk}$ of the model (Wiberg & Bränberg, 2015). Each key is the name of a term and each value an array of shape `(n_x_scores, n_y_scores)` with its value in every cell, used as given. They are for a second variable that is not a score, such as the index of a combination of covariates: indicators of the levels of a covariate, powers of an ordered covariate, products with powers of the score. The fitted distribution preserves the observed totals $\sum_{jk} u_{t,jk}\, n_{jk}$. With additional terms the second element of `degree` may be 0 (no powers of the second variable) |
| `max_iterations` | int, default `100` | Maximum number of Newton iterations |
| `tolerance` | float, default `1e-12` | Convergence tolerance on the score equations (differences between observed and fitted moments of the orthonormalized terms, as proportions) |

**Returns**: [`LoglinearResult`](#loglinearresult)

**Raises**: `SpecificationError` if a degree is not a positive integer or exceeds what the number
of possible scores supports (one score: at most `n_scores - 2` terms), the cross terms are
invalid, the model has as many parameters as there are cells, or an indicator term is invalid: a
score that is not a possible score, a score in two terms, a set without any examinee (the term
cannot be estimated), terms that are linearly dependent, or indicator terms for a joint
distribution; or an additional term is invalid: not a mapping from names to arrays of the shape
of the table, values that are not finite, a name that repeats a polynomial term, a term that is
zero wherever examinees were observed, or additional terms for one score.

**Warns**: `ConvergenceWarning` if Newton's method does not converge within `max_iterations`.

**Checked against**: R `stats::glm(family = poisson)` and `equate::presmoothing(smoothmethod =
"loglinear")`, also with indicator columns (`scorefun`); additional terms against `glm` with
factor terms and interactions.

### `LoglinearResult`

A fitted polynomial log-linear model, returned by [`presmooth`](#presmooth).

| Attribute | Type | Description |
|---|---|---|
| `distribution` | `ScoreDistribution` / `BivariateScoreDistribution` | The presmoothed distribution: the fitted frequencies on the same possible scores. Its total equals the observed total |
| `observed` | `ScoreDistribution` / `BivariateScoreDistribution` | The distribution that was smoothed |
| `terms` | tuple of str | Names of the terms, e.g. `("x^1", "x^2")`, `("x^1", "y^1", "x^1*y^1")` or, with indicator terms, `("x^1", "x^2", "x=0", "x in {5, 10}")` |
| `design_matrix` | array of shape `(n_cells, n_terms)` | The polynomial terms evaluated at every cell (no intercept column). Scores are rescaled to $[-1, 1]$ before taking powers; this changes neither the model nor the fit. For a joint distribution the cells are in row-major order (X varies slowest) |
| `log_likelihood` | float | Poisson log-likelihood at the fitted frequencies, $\sum_j [n_j \log m_j - m_j - \log n_j!]$ |
| `n_iterations` | int | Number of Newton iterations |
| `converged` | bool | Whether the score equations were solved to the requested tolerance |
| `n_parameters` | int | Number of free parameters: the polynomial terms plus the intercept |
| `degrees_of_freedom` | int | Residual degrees of freedom: number of cells minus number of parameters |

| Property | Returns | Description |
|---|---|---|
| `fit_statistics` | `pandas.Series` | `likelihood_ratio`, `pearson`, `freeman_tukey`, `degrees_of_freedom`, `n_parameters`, `log_likelihood`, `aic`, `bic` and `caic` |
| `freeman_tukey_residuals` | array, shape of the frequencies | Freeman–Tukey residuals $\mathrm{FT}_j = \sqrt{n_j} + \sqrt{n_j + 1} - \sqrt{4 m_j + 1}$, approximately standard normal under the model; the sum of their squares is `freeman_tukey` |
| `c_matrix` | array of shape `(n_cells, n_terms)` | The C-matrix of the fitted probabilities (Holland & Thayer, 1987): $\operatorname{Cov}(\hat r) \approx C C^\top / N$. Kernel equating uses it for its standard errors. Any matrix with the same $C C^\top$ serves equally; the columns themselves are not unique |

With observed frequencies $n_j$, fitted frequencies $m_j$, Poisson log-likelihood $\ell$, $p$
parameters (the terms and the intercept) and $N$ examinees, the fit statistics are

$$
\begin{aligned}
G^2 &= 2 \sum_j n_j \log(n_j / m_j) \\
\chi^2_{\mathrm{Pearson}} &= \sum_j (n_j - m_j)^2 / m_j \\
\chi^2_{\mathrm{FT}} &= \sum_j \bigl(\sqrt{n_j} + \sqrt{n_j + 1} - \sqrt{4 m_j + 1}\bigr)^2 \\
\mathrm{AIC} &= -2 \ell + 2 p \\
\mathrm{BIC} &= -2 \ell + p \log N \\
\mathrm{CAIC} &= -2 \ell + p\,(1 + \log N) .
\end{aligned}
$$

`aic` equals R `glm`'s AIC for the same Poisson model. The sample size of the BIC and the CAIC
is the number of examinees (Schwarz, 1978; Bozdogan, 1987; Liu & Kolen, 2019); R's `BIC()` of the
Poisson `glm` uses the number of cells. Liu & Kolen (2019) add the penalties to $G^2$ instead of
$-2\ell$: that form is `likelihood_ratio` plus the penalty, and differs from the values here by a
constant that is the same for all models of one observed distribution.

### `compare_presmoothing`

```text
compare_presmoothing(models) -> pandas.DataFrame
```

Compare log-linear models fitted to the same observed distribution.

| Argument | Type | Description |
|---|---|---|
| `models` | sequence of `LoglinearResult` | Models fitted with [`presmooth`](#presmooth) to the same observed distribution, e.g. `[presmooth(x, degree=d) for d in range(1, 9)]` |

**Returns**: a `pandas.DataFrame` with one row per model, in the order given (index `model`,
from 0), and the columns `n_parameters`, `degrees_of_freedom`, `likelihood_ratio`, `pearson`,
`freeman_tukey`, `aic`, `bic`, `caic`, `difference`, `difference_df` and `p_value`. The last three
are the likelihood-ratio test against the model before it in the sequence,

$$
\Delta G^2_k = G^2_{k-1} - G^2_k, \qquad \Delta\mathrm{df}_k = p_k - p_{k-1}, \qquad
P_k = \Pr\bigl(\chi^2_{\Delta\mathrm{df}_k} > \Delta G^2_k\bigr) .
$$

They are given only where the model before is nested in the model (its terms lie in the span of
the terms of the model) and has fewer parameters; otherwise, and for the first model, they are
NaN.

**Raises**: `SpecificationError` if `models` is empty or the models are not fitted to the same
observed distribution.

**Checked against**: R `stats::glm` (deviances, `logLik`, `AIC`, `pchisq`) and
`equate::presmoothing(compare = TRUE)`. The BIC and the CAIC are compared with values rebuilt in R
from `logLik` and the number of parameters with the number of examinees.

### `select_presmoothing`

```text
select_presmoothing(models, *, criterion="aic", significance_level=0.05) -> PresmoothingSelection
```

Choose one of several log-linear models fitted to the same observed distribution.

| Argument | Type | Description |
|---|---|---|
| `models` | sequence of `LoglinearResult` | As for [`compare_presmoothing`](#compare_presmoothing). For `"likelihood_ratio"` each model must be nested in the next and have fewer parameters |
| `criterion` | `"aic"` / `"bic"` / `"caic"` / `"likelihood_ratio"`, default `"aic"` | `"aic"`, `"bic"`, `"caic"`: the model with the smallest value (the first one on ties). `"likelihood_ratio"`: the last model that is significantly better than the one before it, $\max\{k : P_k < \alpha\}$, or the first model if there is none; this is the smallest model after which no step is significant |
| `significance_level` | float, default `0.05` | `"likelihood_ratio"` only: the level $\alpha$ of each test. R `equate`'s default is $1 - 0.95^{1/(M-1)}$ for $M$ models |

**Returns**: [`PresmoothingSelection`](#presmoothingselection)

**Raises**: `SpecificationError` if the criterion is unknown, the level is not in (0, 1), the
models are not fitted to the same observed distribution or, for `"likelihood_ratio"`, are not
nested in the order given.

**Checked against**: R `equate::presmoothing(choose = TRUE)` with `choosemethod = "aic"` and
`"chi"`; for the BIC and the CAIC, the choice by the values rebuilt in R with the number of
examinees (`equate`'s own BIC uses the number of cells and can choose another model).

### `PresmoothingSelection`

The model chosen by [`select_presmoothing`](#select_presmoothing).

| Attribute | Type | Description |
|---|---|---|
| `index` | int | Position of the chosen model in the sequence that was passed (from 0) |
| `model` | `LoglinearResult` | The chosen model, `models[index]` |
| `criterion` | str | The criterion that was used |
| `significance_level` | float / `None` | Level of each likelihood-ratio test; `None` for the other criteria |
| `comparison` | `pandas.DataFrame` | The table of [`compare_presmoothing`](#compare_presmoothing) for the models |

---

### `presmooth_beta_binomial`

```python
presmooth_beta_binomial(distribution, *, lord_k=0.0, reliability=None)
```

Presmooth a number-correct score distribution with the four-parameter beta binomial model
(Lord, 1965; Hanson, 1991). For a score on $K$ dichotomous items,

$$
\Pr(X = i) = \int_l^u \Pr(X = i \mid \tau, k)\,
\frac{(\tau - l)^{\alpha - 1} (u - \tau)^{\beta - 1}}{(u - l)^{\alpha + \beta - 1} B(\alpha, \beta)}\, d\tau,
$$

$$
\Pr(X = i \mid \tau, k) = p(i \mid K, \tau) - k \tau (1 - \tau)
\bigl[p(i \mid K - 2, \tau) - 2 p(i - 1 \mid K - 2, \tau) + p(i - 2 \mid K - 2, \tau)\bigr],
$$

where $\tau$ is the proportion-correct true score and $p(\cdot \mid n, \tau)$ the binomial
probability function. With $k = 0$ the conditional distribution is binomial.

The parameters are estimated by the method of moments (Hanson, 1991). The moments about zero of
$\tau$ follow from the factorial moments $\mu_{[i]x} = E[X (X - 1) \cdots (X - i + 1)]$ of the
observed score:

$$
\mu'_{1\tau} = \frac{\mu_{[1]x}}{K}, \qquad
\mu'_{i\tau} = \frac{\mu_{[i]x} / (K - 2)^{[i - 2]} + k\, i (i - 1)\, \mu'_{(i - 1)\tau}}
{K (K - 1) + k\, i (i - 1)}, \qquad j^{[l]} = j (j - 1) \cdots (j - l + 1) .
$$

From their variance $\mu_{2\tau}$, skewness $\gamma_3$ and kurtosis $\gamma_4$:

$$
r = \frac{6 (\gamma_4 - \gamma_3^2 - 1)}{6 + 3 \gamma_3^2 - 2 \gamma_4}, \qquad
\{\alpha, \beta\} = \frac{r}{2} \Bigl(1 \pm
\sqrt{1 - \frac{24 (r + 1)}{(r + 2)(r + 3) \gamma_4 - 3 (r - 6)(r + 1)}}\Bigr),
$$

$$
l = \mu'_{1\tau} - \alpha \sqrt{\frac{\mu_{2\tau} (\alpha + \beta + 1)}{\alpha \beta}}, \qquad
u = \mu'_{1\tau} + \beta \sqrt{\frac{\mu_{2\tau} (\alpha + \beta + 1)}{\alpha \beta}},
$$

the larger root being $\beta$ when $\gamma_3 > 0$. The fitted distribution then has the mean,
variance, skewness and kurtosis of the observed one.

If this solution does not exist or is not valid ($l < 0$, $u > 1$), three moments are fitted:
for a lower limit $l$, the upper limit and the shape parameters follow from the first three
moments, and $l$ is chosen so that the kurtosis of the fitted true-score distribution is as
close as possible to $\gamma_4$. The search covers the solution with $l = 0$, the solution with
$u = 1$ and 1001 equally spaced values of $l$, refined around the best of them.

| Parameter | Type | Description |
|---|---|---|
| `distribution` | `ScoreDistribution` | Distribution of a number-correct score. Its possible scores must be $0, 1, \dots, K$ with $K \ge 4$ |
| `lord_k` | float, default `0.0` | Lord's $k$, not negative. 0 gives the binomial conditional distribution |
| `reliability` | float, optional | Reliability $\rho$ of the score, in $(0, 1]$; an alternative to `lord_k`, which is then computed by the formula below |

$$
k = \frac{K \bigl[(K - 1) \rho\, \sigma_x^2 - K \sigma_x^2 + \mu_x (K - \mu_x)\bigr]}
{2 \bigl[\mu_x (K - \mu_x) - \rho\, \sigma_x^2\bigr]},
$$

with $\mu_x$ and $\sigma_x^2$ the mean and variance of the observed score (Hanson, 1991, with
the error variance $\sigma_x^2 (1 - \rho)$). $k$ is 0 at the reliability KR-21.

**Returns**: [`BetaBinomialResult`](#betabinomialresult). Pass its `distribution` to
[`equate`](#equate).

**Raises**: `SpecificationError` if the possible scores are not $0, \dots, K$ with $K \ge 4$; if
both `lord_k` and `reliability` are given, or one of them is out of range; if the reliability
implies a negative $k$; if the estimated true-score variance is not positive (the observed
variance does not exceed the error variance of the model); if no valid solution exists; or if a
fitted probability is negative (possible only with $k > 0$).

The observed-score probabilities are computed by Gauss–Jacobi quadrature, which is exact here.
The moments use the observed proportions (divisor $N$).

**Checked against**: `betafunctions::HB.beta.tp.fit`, `dBetaBinom`, `dBetacBinom` and `Lords.k`;
`SNSequate::BB.smooth(nparm = 4)`.

### `BetaBinomialResult`

A fitted four-parameter beta binomial model, returned by
[`presmooth_beta_binomial`](#presmooth_beta_binomial).

| Attribute | Type | Description |
|---|---|---|
| `distribution` | `ScoreDistribution` | The presmoothed distribution: the fitted frequencies on the same possible scores. Its total equals the observed total |
| `observed` | `ScoreDistribution` | The distribution that was smoothed |
| `n_items` | int | Number of items $K$, the highest possible score |
| `alpha`, `beta` | float | Shape parameters of the true-score distribution |
| `lower`, `upper` | float | Lower and upper limit of the proportion-correct true score, $0 \le l < u \le 1$ |
| `lord_k` | float | Lord's $k$ of the conditional distribution; 0 is the binomial |
| `n_moments_fitted` | int | 4 if the fitted distribution has the first four moments of the observed one; 3 if the four-moment solution does not exist or is not valid. Where that solution has its lower limit exactly at 0 or its upper limit exactly at 1, rounding decides between 4 and 3; the fitted distribution is the same in both cases |
| `true_score_moments` | `pandas.Series` | `mean`, `variance`, `skewness` and `kurtosis` of the proportion-correct true score, estimated from the observed moments |

| Property | Returns | Description |
|---|---|---|
| `fit_statistics` | `pandas.Series` | `likelihood_ratio`, `pearson` and `freeman_tukey`, defined as for [`LoglinearResult`](#loglinearresult). The model is fitted by the method of moments, not by maximum likelihood, so there are no degrees of freedom and no information criteria |

---

## Kernel equating

### `kernel_equate`

```text
kernel_equate(x, y=None, *, design=None, bandwidth_x=None, bandwidth_y=None,
              anchor_bandwidths=None, penalty_weight=1.0, linear=False, synthetic_weight=None,
              counterbalance_weights=(0.5, 0.5), kernel="gaussian",
              bandwidth_method="penalty") -> KernelEquatingResult
```

Kernel equating of form X to form Y (von Davier, Holland & Thayer, 2004; Lee & von Davier, 2011).
The discrete distributions with score probabilities $r_j$ (X) and $s_k$ (Y) are continuized,

$$
F_{h_X}(x) = \sum_j r_j\, K\!\left(\frac{x - a_X x_j - (1 - a_X)\mu_X}{a_X h_X}\right),
\qquad a_X^2 = \frac{\sigma_X^2}{\sigma_X^2 + \sigma_V^2 h_X^2},
$$

and likewise $G_{h_Y}$, with $K$ the distribution function of the kernel and $\sigma_V^2$ its
variance. The continuized variable keeps the mean and the variance of the discrete one. The
equating function is

$$
e_Y(x) = G_{h_Y}^{-1}\bigl(F_{h_X}(x)\bigr) .
$$

| Argument | Type | Description |
|---|---|---|
| `x` | `ScoreDistribution` / `BivariateScoreDistribution` / `LoglinearResult` | First input of the design (below). Pass the result of [`presmooth`](#presmooth) to equate presmoothed distributions; a plain distribution is used as observed |
| `y` | the same, optional | Second input of the design; omit it for a single group |
| `design` | str, optional | `"equivalent_groups"` and `"single_group"` follow from the inputs. With two joint distributions it is required: `"counterbalanced"`, `"chained"`, `"post_stratification"` or `"covariates"` |
| `bandwidth_x`, `bandwidth_y` | float, optional | Bandwidths $h_X$ and $h_Y$. By default each is chosen by `bandwidth_method` |
| `anchor_bandwidths` | `(float or None, float or None)`, optional | Chained equating: bandwidths of the anchor in the population that took X and in the population that took Y. `None` entries are chosen by `bandwidth_method` |
| `penalty_weight` | float, default `1.0` | Weight $K$ of the second penalty term in the bandwidth selection (see [`penalty_bandwidth`](#penalty_bandwidth)) |
| `linear` | bool, default `False` | Use bandwidths of 1000 standard deviations, which gives the linear equating function of the design (and its standard error). Not together with explicit bandwidths, and not with the uniform kernel |
| `synthetic_weight` | float, optional | Post-stratification and covariates: weight $w$ of the population that took X, between 0 and 1. Default $N_P / (N_P + N_Q)$ |
| `counterbalance_weights` | `(float, float)`, default `(0.5, 0.5)` | Counterbalanced design: $(w_X, w_Y)$, the weights of the sample that took X first in $r$ and in $s$ |
| `kernel` | `"gaussian"` / `"logistic"` / `"uniform"`, default `"gaussian"` | The kernel: standard normal ($\sigma_V^2 = 1$), standard logistic ($\pi^2/3$) or uniform on $(-1/2, 1/2)$ ($1/12$). With the uniform kernel the continuized density is zero outside its support and, for a bandwidth below the score increment, between the possible scores; where the density of Y is zero at an equated score, `see` is `nan` |
| `bandwidth_method` | `"penalty"` / `"rule_of_thumb"` / `"double_smoothing"` / `"cross_validation"`, default `"penalty"` | Rule for the bandwidths that are not given (below) |

**Designs.** The design gives $r$ and $s$ from the estimated (presmoothed or observed)
probabilities.

| `design` | Inputs | $r$ and $s$ |
|---|---|---|
| `"equivalent_groups"` | `x`, `y`: distributions of X and Y in two independent samples | Their probabilities |
| `"single_group"` | `x`: joint distribution of (X, Y) in one sample | Its two margins |
| `"counterbalanced"` | `x`, `y`: joint distributions of (X, Y) in the sample that took X first and in the sample that took Y first, with margins $r_1, s_1$ and $r_2, s_2$ | $r = w_X r_1 + (1 - w_X) r_2$, $s = w_Y s_1 + (1 - w_Y) s_2$ |
| `"post_stratification"` | `x`: joint distribution of (X, anchor) in population P; `y`: joint distribution of (Y, anchor) in population Q | The distributions of X and Y in the synthetic population $T = wP + (1 - w)Q$, assuming that the distribution of each form given the anchor score is the same in P and Q |
| `"covariates"` | `x`: joint distribution of X and the index $l = 0, \dots, L - 1$ of the combination of covariate values in population P; `y`: the same for Y in population Q. No anchor test (Wiberg & Bränberg, 2015) | The distributions of X and Y in $T = wP + (1 - w)Q$, assuming that the distribution of each form given the covariates is the same in P and Q: $r_j = \sum_l [w + (1 - w)\, t_{Ql}/t_{Pl}]\, p_{jl}$ and $s_k = \sum_l [(1 - w) + w\, t_{Pl}/t_{Ql}]\, q_{kl}$, with $t_P$, $t_Q$ the distributions of the combinations. The index is a label; its order and spacing are not used |
| `"chained"` | The same inputs | $e_Y(x) = G_Q^{-1}\bigl(H_Q(H_P^{-1}(F_P(x)))\bigr)$: X is equated to the anchor in P and the anchor to Y in Q, with four continuized distributions |

**Bandwidth rules** (`bandwidth_method`). The last three are defined for the Gaussian kernel.

| Value | Rule |
|---|---|
| `"penalty"` | [`penalty_bandwidth`](#penalty_bandwidth) with `penalty_weight`; any kernel |
| `"rule_of_thumb"` | $h = 9\sigma / \sqrt{100 N^{2/5} - 81}$ (Andersson & von Davier, 2014), with $\sigma$ the standard deviation of the distribution that is continuized and $N$ the size of the sample that took the form. Not for the counterbalanced design |
| `"double_smoothing"` | Minimizes the double-smoothing criterion of Häggström & Wiberg (2014), with a pilot bandwidth of 4 score increments (as in `kequate`). The minimum is searched below the pilot bandwidth |
| `"cross_validation"` | Minimizes the leave-one-out criterion of `kequate`: each score probability is predicted from the others by a kernel-weighted average. This is not the likelihood cross-validation of Liang & von Davier (2014) |

**Standard error of equating.** `see` is computed by the delta method (von Davier et al., 2004,
ch. 5) from the covariance of the estimated probabilities of each sample: the covariance implied
by the log-linear model for a presmoothed input, the multinomial covariance otherwise. The
selected bandwidths are treated as fixed, whatever the rule.

**Returns**: [`KernelEquatingResult`](#kernelequatingresult)

**Raises**: `SpecificationError` if the inputs do not fit the design, a distribution has no
variance, a weight or a bandwidth is out of range, the options do not fit each other (a kernel
other than Gaussian with a bandwidth rule other than the penalty, `linear=True` with explicit
bandwidths or the uniform kernel, the rule of thumb in the counterbalanced design), or
(post-stratification, covariates) an anchor score or a combination of covariates has probability
zero in one population but not in the other.

**Checked against**: R `kequate::kequate` in the designs `"EG"`, `"SG"`, `"CB"`, `"NEAT_PSE"`,
`"NEAT_CE"` and `"NEC"` (covariates; `kequate` fixes $w = 1/2$ there), with `kernel = "logistic"` and `"uniform"`, and with its double-smoothing,
cross-validation and rule-of-thumb bandwidths; `SNSequate::ker.eq` (equivalent groups); an
independent R implementation with finite-difference standard errors.

### `KernelEquatingResult`

A kernel equating function from form X to the scale of form Y, returned by
[`kernel_equate`](#kernel_equate).

| Attribute | Type | Description |
|---|---|---|
| `design` | str | `"equivalent_groups"`, `"single_group"`, `"counterbalanced"`, `"chained"`, `"post_stratification"` or `"covariates"` |
| `x`, `y` | `ScoreDistribution` | The score distributions that were continuized: the score probabilities $r$ and $s$ given by the design (margins, weighted margins, or the synthetic population; for chained equating, X in the population that took it and Y in the population that took it) |
| `scores` | array | The possible scores of form X |
| `equated` | array | Form-Y equivalents $e_Y(x_j)$ |
| `see` | array | Standard error of equating at each possible score |
| `see_vectors` | array of shape `(n_scores, n_columns)` | The vectors whose Euclidean norms are `see`; `standard_error_of_difference()` uses them |
| `bandwidth_x`, `bandwidth_y` | float | Bandwidths $h_X$ and $h_Y$ |
| `penalty_weight` | float | The weight $K$ used when a bandwidth was selected by the penalty |
| `kernel` | str | `"gaussian"`, `"logistic"` or `"uniform"` |
| `bandwidth_method` | str | The rule that selects the bandwidths that were not given |
| `x_presmoothed`, `y_presmoothed` | bool | Whether the first and the second input came from a log-linear model (which determines the covariance used for the standard errors). Equal for a single group |
| `anchor_distributions` | pair of `ScoreDistribution` / `None` | Chained equating: the anchor distributions in the populations that took X and Y |
| `anchor_bandwidths` | `(float, float)` / `None` | Chained equating: the bandwidths of the two anchor distributions |
| `synthetic_weight` | float / `None` | Post-stratification and covariates: weight of the population that took X in the synthetic population |
| `counterbalance_weights` | `(float, float)` / `None` | Counterbalanced design: the weights of the first sample in $r$ and in $s$ |

| Member | Returns | Description |
|---|---|---|
| `table` (property) | `pandas.DataFrame` | Conversion table: `score`, `equated` and `see` |
| `continuized` (property) | `pandas.DataFrame` | Continuized distributions at the possible scores of each form: `form`, `score`, `probability` (discrete), `cdf`, `density`. `form` is `"x"` or `"y"`, and for chained equating also `"anchor_x"` and `"anchor_y"` |
| `percent_relative_error` (property) | `pandas.Series` | Percent relative error in the first ten moments, indexed by the moment order 1..10. Raises `SpecificationError` for chained equating |
| `chain_percent_relative_error` (property) | `pandas.DataFrame` | Chained equating: percent relative error of the two links, columns `x_to_anchor` and `anchor_to_y`. Raises `SpecificationError` for other designs |
| `transform(values)` | array | Form-Y equivalents of arbitrary form-X scores, same shape as `values`. Scores outside the score range are equated with the same continuized distributions, so the equivalents can lie outside the form-Y range. NaN where the score is NaN |
| `standard_error_of_difference(other)` | `pandas.DataFrame` | Standard error of the difference between two equating functions: columns `score`, `difference` (this function minus `other`) and `seed` |

The percent relative error compares the moments of the equated scores with those of form Y:

$$
\mathrm{PRE}(p) = 100\, \frac{\mu_p(e_Y(X)) - \mu_p(Y)}{\mu_p(Y)}, \qquad
\mu_p(e_Y(X)) = \sum_j r_j\, e_Y(x_j)^p, \quad \mu_p(Y) = \sum_k s_k\, y_k^p .
$$

**`standard_error_of_difference(other)`**. For two equating functions $e_1$ and $e_2$ estimated from the same data,

$$
\mathrm{SEED}(x) = \sqrt{\operatorname{Var}\bigl(e_1(x) - e_2(x)\bigr)} .
$$

`other` must be computed **from the same inputs**: the same distributions or presmoothing results,
in the same design or in the other anchor-test design (chained against post-stratification). This
cannot be checked beyond the shapes; with different data the result is meaningless. Typical uses:
kernel against linear equating (`linear=True`), two sets of bandwidths, or chained against
post-stratification equating. It raises `SpecificationError` if the two results do not have the
same X scores and the same sources of sampling variation. The method was called `seed()` in
version 0.1; that name still works, issues a `DeprecationWarning` and is removed in 0.3.0.

### `penalty_bandwidth`

```text
penalty_bandwidth(distribution, *, penalty_weight=1.0, kernel="gaussian") -> float
```

The bandwidth that minimizes the penalty of von Davier et al. (2004, ch. 4),

$$
\mathrm{PEN}(h) = \sum_j \bigl(r_j - f_h(x_j)\bigr)^2 + K \sum_j A_j (1 - B_j) .
$$

The first term makes the continuized density $f_h$ close to the score probabilities at the
possible scores. The second counts the scores around which the density is U-shaped: $A_j = 1$ if
$f_h'(x_j - w) < 0$ and $B_j = 0$ if $f_h'(x_j + w) > 0$, with $w$ a quarter of the score
increment. Scores are measured in units of their increment while the penalty is evaluated, and the
bandwidth is returned on the score scale. The minimum is searched between 0.05 and 10 increments.

| Argument | Type | Description |
|---|---|---|
| `distribution` | `ScoreDistribution` / `LoglinearResult` | The score distribution; for a presmoothing result, the smoothed distribution is used |
| `penalty_weight` | float, default `1.0` | The weight $K$ of the second term (`kequate`'s `KPEN`, `SNSequate`'s `Kp`). 0 drops it |
| `kernel` | `"gaussian"` / `"logistic"` / `"uniform"`, default `"gaussian"` | The kernel of the continuization. The density of the uniform kernel is piecewise constant, so its second penalty term is zero whatever `penalty_weight` |

**Returns**: float, the bandwidth $h$.

**Raises**: `SpecificationError` if `penalty_weight` is negative, the kernel is unknown, or the
distribution is not a univariate one or has no variance.

**Checked against**: R `kequate` (with `KPEN = 0`), `SNSequate::bandwidth` and an independent R
implementation.

---

## Bayesian nonparametric equating

### `dirichlet_process_equate`

```python
dirichlet_process_equate(
    x, y, *, precision_x, precision_y, base_x, base_y, credible_level=0.95
)
```

Equate form X to form Y with independent Dirichlet process priors on the two distribution
functions (the IDP model of Karabatsos & Walker, 2009), for two independent samples.

| Parameter | Type | Description |
|---|---|---|
| `x`, `y` | `ScoreDistribution` | Score distributions of the two samples |
| `precision_x`, `precision_y` | float | Precisions $m_X > 0$, $m_Y > 0$ of the priors (prior sample sizes). No default |
| `base_x`, `base_y` | [`NormalBase`](#normalbase) or [`UniformMixtureBase`](#uniformmixturebase) | Base distributions $G_{0X}$, $G_{0Y}$ on the score scales. No default |
| `credible_level` | float | Probability content of the equal-tailed credible interval. Default 0.95 |

Returns a [`DirichletProcessEquatingResult`](#dirichletprocessequatingresult).

With priors $F_X \sim \mathrm{DP}(m_X, G_{0X})$ and $F_Y \sim \mathrm{DP}(m_Y, G_{0Y})$, sample
sizes $n_X$, $n_Y$ and empirical distribution functions $\hat F_X$, $\hat F_Y$,

$$
F_X(x) \mid \text{data} \sim \mathrm{Beta}\bigl(a_X(x), b_X(x)\bigr), \qquad
a_X(x) = m_X G_{0X}(x) + n_X \hat F_X(x), \quad
b_X(x) = m_X [1 - G_{0X}(x)] + n_X [1 - \hat F_X(x)],
$$

and likewise for $F_Y(y)$, independently. The equating function is
$e_Y(x) = F_Y^{-1}(F_X(x))$ with $F_Y^{-1}(u) = \inf\{y : F_Y(y) \ge u\}$, and its posterior
distribution function is

$$
H_x(y) = \Pr\bigl(e_Y(x) \le y \mid \text{data}\bigr)
= \int_0^1 \bigl[1 - I_u(a_Y(y), b_Y(y))\bigr]\, \beta\bigl(u; a_X(x), b_X(x)\bigr)\, du,
$$

with $I$ the regularised incomplete beta function and $\beta$ the beta density. The posterior
mean is $y_{\min} + \int [1 - H_x(y)]\, dy$ and the quantiles are $\inf\{y : H_x(y) \ge p\}$;
both are computed numerically (Gauss–Legendre quadrature and bisection), without random
numbers. The article gives the conditional form of $H_x$ and describes a sampling procedure,
which leaves out the continuous part of the distribution; that procedure is not used. The
posterior median and the credible interval are not in the article.

With large precisions the posterior concentrates on the base distributions (Theorem 1 of the
article): normal base distributions give linear equating (mean equating if their standard
deviations are equal), uniform mixtures give equipercentile equating. With precisions near 0
the posterior is the Bayesian bootstrap of the two samples.

Raises `SpecificationError` if an argument is of the wrong type or out of range, or if $F_X$
is 0 or 1 with certainty at a possible score of form X ($a_X(x) = 0$ or $b_X(x) = 0$).

### `DirichletProcessEquatingResult`

Returned by [`dirichlet_process_equate`](#dirichlet_process_equate).

| Attribute | Type | Description |
|---|---|---|
| `scores` | `numpy.ndarray` | The possible scores of form X |
| `equated` | `numpy.ndarray` | The posterior means of the equated scores (the point estimate of the article) |
| `median` | `numpy.ndarray` | The posterior medians. Not in the article |
| `lower`, `upper` | `numpy.ndarray` | The ends of the equal-tailed credible interval. Not in the article |
| `table` | `pandas.DataFrame` (property) | One row per possible score of form X: `score`, `equated`, `median`, `lower`, `upper` |
| `x`, `y` | `ScoreDistribution` | The two samples |
| `precision_x`, `precision_y` | float | The precisions |
| `base_x`, `base_y` | `NormalBase` or `UniformMixtureBase` | The base distributions |
| `credible_level` | float | Probability content of the credible interval |

| Method | Returns | Description |
|---|---|---|
| `transform(values)` | `numpy.ndarray` | The posterior mean of the equated score at any scores of form X (real numbers); at a possible score it is `equated`. Between two possible scores only the base distribution moves, so the function jumps at the observed scores and is not an interpolation by percentile ranks. `SpecificationError` where $F_X$ is 0 or 1 with certainty. One numerical integration per value |
| `posterior_cdf(score, values)` | `numpy.ndarray` | $H_x(y)$: the posterior probability that the equated score of `score` (any real number) is at most each of `values` |

### `NormalBase`

```python
NormalBase(mean, sd)
NormalBase.from_distribution(distribution, *, ddof=0)
```

A normal base distribution $N(\mu, \sigma^2)$ on the score scale; `sd` must be positive.
`from_distribution()` takes the mean and the standard deviation of a `ScoreDistribution`
(variance divided by $n$ − `ddof`). `cdf(values)` returns the distribution function.

### `UniformMixtureBase`

```python
UniformMixtureBase(scores, probabilities)
UniformMixtureBase.from_distribution(distribution)
```

A base distribution that spreads each possible score uniformly over its interval,

$$
G_0 = \sum_k g_k\, \mathrm{Uniform}\bigl(s_k - d/2,\ s_k + d/2\bigr),
$$

with $s_k$ the `scores` (strictly increasing, equally spaced with increment $d$) and $g_k$ the
`probabilities` (not negative, summing to 1). `from_distribution()` takes the possible scores
and the relative frequencies of a `ScoreDistribution`. `cdf(values)` returns the distribution
function, which is piecewise linear.

### `latent_equate`

```python
latent_equate(
    x, y, *, rng, prior=None, position="midpoint", n_iterations=6000, n_burn_in=3000,
    thinning=5, n_chains=3, credible_level=0.95
)
```

Equate form X to form Y with the Bayesian nonparametric latent model of Varas, González &
Quintana (2020), for equivalent groups.

| Parameter | Type | Description |
|---|---|---|
| `x`, `y` | `ScoreDistribution` | Score distributions of the two groups, with integer frequencies and the same number of possible scores |
| `rng` | `numpy.random.Generator` or int | Random number generator or seed. Required |
| `prior` | [`LatentPrior`](#latentprior) or `None` | Hyperparameters. Default: the values of the article |
| `position` | str | `"midpoint"` (default): a score of form X is placed at the midpoint of its interval of the latent scale. `"left"`: at the left end, the formula printed in the article |
| `n_iterations` | int | Iterations of each chain, burn-in included. Default 6000 |
| `n_burn_in` | int | Iterations discarded at the start of each chain. Default 3000 |
| `thinning` | int | Every `thinning`-th iteration after the burn-in is kept. Default 5 |
| `n_chains` | int | Chains per form; chain $c$ of form X is paired with chain $c$ of form Y. Default 3 |
| `credible_level` | float | Probability content of the highest posterior density interval. Default 0.95 |

Returns a [`LatentEquatingResult`](#latentequatingresult).

A score with categories $\delta_0 < \dots < \delta_C$ is an interval of a continuous latent
variable, $X = \delta_h \iff Z \in (\gamma_h, \gamma_{h+1}]$, with fixed thresholds
$\gamma_k = -10 + 20k / (C + 1)$; in the likelihood the two outer thresholds are
$\mp\infty$. $Z$ has a Dirichlet process mixture of normals truncated to $N = C + 1$
components,

$$
F_Z(z) = \sum_{k=1}^{N} p_k\, \Phi\bigl((z - \mu_k) \sqrt{s_k}\bigr), \qquad
p_k = V_k \prod_{l < k} (1 - V_l), \quad V_l \sim \mathrm{Beta}(1, M),\ V_N = 1,
$$

with the priors of [`LatentPrior`](#latentprior). Each form is fitted separately with a
blocked Gibbs sampler (Ishwaran & James, 2001; appendix G of the article). For draw $t$,
$\varphi^{(t)}(z) = F_{Z_Y}^{-1(t)}\bigl(F_{Z_X}^{(t)}(z)\bigr)$ is evaluated at the position
$\delta^*_h$ of every score of form X: $(\gamma_h + \gamma_{h+1}) / 2$, or $\gamma_h$ with
`position="left"`. The discrete equated score is the score of form Y whose interval
$(\gamma_k, \gamma_{k+1}]$ holds most of the values $\varphi^{(t)}(\delta^*_h)$, and the
standard error of equating is their standard deviation.

Three steps of the sampler use the conditional distributions of the model where the appendix
prints other formulas. With $n_l$ observations in component $l$, their mean $\bar z_l$ and sum
of squared deviations $SS_l$:

$$
s_l \sim \mathrm{Gamma}\Bigl(\alpha_0 + \frac{n_l}{2},\
\beta + \frac{SS_l}{2} + \frac{n_l (\bar z_l - \lambda)^2}{2 (n_l \tau + 1)}\Bigr), \qquad
\mu_l \mid s_l \sim N\Bigl(\frac{\lambda / \tau + n_l \bar z_l}{n_l + 1 / \tau},\
\frac{1}{s_l (n_l + 1 / \tau)}\Bigr),
$$

$$
M \sim \mathrm{Gamma}\Bigl(a_0 + N - 1,\ b_0 - \sum_{k < N} \log(1 - V_k)\Bigr) .
$$

Raises `SpecificationError` if the two forms have different numbers of possible scores, a
frequency is not an integer, or an argument is out of range. Issues a `ConvergenceWarning` if
`r_hat` is above 1.1 at some score.

### `LatentEquatingResult`

Returned by [`latent_equate`](#latent_equate).

| Attribute | Type | Description |
|---|---|---|
| `scores` | `numpy.ndarray` | The possible scores of form X |
| `equated` | `numpy.ndarray` | The equated scores (the column `equated` below) |
| `see`, `latent_scores`, `latent_equated`, `latent_see`, `latent_lower`, `latent_upper`, `r_hat`, `effective_sample_size` | `numpy.ndarray` | The other columns of the table, as arrays (`latent_scores` is the column `latent_score`) |
| `table` | `pandas.DataFrame` (property) | One row per score of form X; the columns are below |
| `draws` | `numpy.ndarray` of shape (chains, draws, scores) | The draws of $\varphi(\delta^*_h)$ |
| `x_probabilities`, `y_probabilities` | `numpy.ndarray` | Posterior means of the probabilities of the scores under the model |
| `x`, `y` | `ScoreDistribution` | The two samples |
| `prior` | `LatentPrior` | The hyperparameters |
| `position` | str | `"midpoint"` or `"left"` |
| `credible_level` | float | Probability content of the interval |
| `n_iterations`, `n_burn_in`, `thinning`, `n_chains` | int | Settings of the sampler |

| Column of `table` | Description |
|---|---|
| `score` | Score of form X |
| `equated` | Score of form Y whose interval holds most of the draws; ties go to the lower score |
| `see` | Standard error of equating in units of the scores of form Y: `latent_see` times the increment of the scores of form Y over $20 / (C + 1)$, the width of a category on the latent scale. Not in the article |
| `latent_score` | Position $\delta^*_h$ of the score on the latent scale |
| `latent_equated` | Mean of the draws of $\varphi(\delta^*_h)$, on the latent scale. `equated` is not this value on the score scale: it is the category that holds most of the draws |
| `latent_see` | Standard deviation of the draws (divisor: number of draws − 1), on the latent scale: the standard error of equating of the article |
| `latent_lower`, `latent_upper` | Highest posterior density interval, on the latent scale: the shortest interval that holds the share `credible_level` of the draws |
| `r_hat` | Potential scale reduction factor of the draws, with every chain split in two (Gelman et al., 2013) |
| `effective_sample_size` | Effective sample size of the draws (Gelman et al., 2013) |

A column without a prefix is in units of the scores, as in the other results; the columns on the
latent scale begin with `latent_`. There is no interval in units of the scores, and no
`transform()`: the model is defined for the possible scores, and a value between two scores has
no position on the latent scale.

### `LatentPrior`

```python
LatentPrior(
    precision_shape=3.0,
    lambda_mean=0.0,
    lambda_variance=49.0,
    tau_shape=3.0,
    tau_scale=49.0,
    beta_shape=20.0,
    beta_rate=2.0,
    mass_shape=4.0,
    mass_rate=2.0,
)
```

Hyperparameters of [`latent_equate`](#latent_equate):

$$
\mu_l \mid s_l \sim N(\lambda, \tau / s_l), \quad s_l \sim \mathrm{Gamma}(\alpha_0, \beta), \quad
\lambda \sim N(q_0, Q_0), \quad \tau \sim \mathrm{IG}(w_0, W_0), \quad
\beta \sim \mathrm{Gamma}(c_0, C_0), \quad M \sim \mathrm{Gamma}(a_0, b_0),
$$

with $s_l$ the precision of component $l$, the second argument of $N$ a variance, Gamma with
shape and rate, and IG (inverse gamma) with shape and scale. The defaults are the values of
Varas, González & Quintana (2020); the article gives $C_0 = 2$ with the model and $C_0 = 10$ in
its application. All values except `lambda_mean` must be positive.

| Argument | Symbol | Role |
|---|---|---|
| `precision_shape` | $\alpha_0$ | Shape of the precisions $s_l$ |
| `lambda_mean` | $q_0$ | Mean of $\lambda$ |
| `lambda_variance` | $Q_0$ | Variance of $\lambda$ |
| `tau_shape` | $w_0$ | Shape of $\tau$ |
| `tau_scale` | $W_0$ | Scale of $\tau$ |
| `beta_shape` | $c_0$ | Shape of $\beta$ |
| `beta_rate` | $C_0$ | Rate of $\beta$ |
| `mass_shape` | $a_0$ | Shape of the precision $M$ of the Dirichlet process |
| `mass_rate` | $b_0$ | Rate of $M$ |

---

## `flexpyequate.errors`

Exception and warning classes. All errors raised intentionally by the library derive from
`FlexpyequateError`, and all warnings from `FlexpyequateWarning`, so they can be caught as a
family.

```text
from flexpyequate import errors
```

### `FlexpyequateError`

Base class for all errors raised by flexpyequate (an `Exception`).

### `ScoreDistributionError`

Scores or frequencies do not form a valid score distribution. Examples: possible scores that are
not equally spaced, negative frequencies, an observed score that is not one of the possible
scores, or a distribution without any observation. Derives from `FlexpyequateError` and
`ValueError`.

### `SpecificationError`

The arguments of a call are inconsistent with each other or with the data. Examples: a
single-group method given two separate distributions, an unknown method name, or a polynomial
degree that the number of possible scores cannot support. Derives from `FlexpyequateError` and
`ValueError`.

### `FlexpyequateWarning`

Base class for all warnings issued by flexpyequate (a `UserWarning`).

### `ConvergenceWarning`

An iterative procedure stopped before reaching its convergence criterion (log-linear
presmoothing). Derives from `FlexpyequateWarning`.

### `SparseDataWarning`

The data are too sparse for part of a computation, which was done on what is available. Example:
an anchor score observed in only one of two populations, so that a conditional distribution given
that score cannot be estimated. Derives from `FlexpyequateWarning`.

---

## `__version__`

The installed version of flexpyequate, as a string (`flexpyequate.__version__`).

---

## References

- Albano, A. D. (2016). equate: An R package for observed-score linking and equating. *Journal of
  Statistical Software, 74*(8).
- Andersson, B., & von Davier, A. A. (2014). Improving the bandwidth selection in kernel
  equating. *Journal of Educational Measurement, 51*, 223–238.
- Akaike, H. (1974). A new look at the statistical model identification. *IEEE Transactions on
  Automatic Control, 19*(6), 716–723.
- Babcock, B., Albano, A., & Raymond, M. (2012). Nominal weights mean equating: A method for
  very small samples. *Educational and Psychological Measurement, 72*, 608–628.
- Bozdogan, H. (1987). Model selection and Akaike's Information Criterion (AIC): The general
  theory and its analytical extensions. *Psychometrika, 52*(3), 345–370.
- Braun, H. I., & Holland, P. W. (1982). Observed-score test equating: A mathematical analysis
  of some ETS equating procedures. In P. W. Holland & D. B. Rubin (Eds.), *Test equating*
  (pp. 9–49). Academic Press.
- Dorans, N. J., & Holland, P. W. (2000). Population invariance and the equatability of tests:
  Basic theory and the linear case. *Journal of Educational Measurement, 37*(4), 281–306.
- Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A., & Rubin, D. B. (2013).
  *Bayesian data analysis* (3rd ed.). CRC Press.
- Häggström, J., & Wiberg, M. (2014). Optimal bandwidth selection in observed-score kernel
  equating. *Journal of Educational Measurement, 51*, 201–211.
- Hanson, B. A. (1991). *Method of moments estimates for the four-parameter beta compound
  binomial model and the calculation of classification consistency indexes* (ACT Research
  Report 91-5). American College Testing.
- Holland, P. W., & Thayer, D. T. (1987). *Notes on the use of log-linear models for fitting
  discrete probability distributions* (ETS RR-87-31).
- Holland, P. W., & Thayer, D. T. (2000). Univariate and bivariate loglinear models for discrete
  test score distributions. *Journal of Educational and Behavioral Statistics, 25*, 133–183.
- Ishwaran, H., & James, L. F. (2001). Gibbs sampling methods for stick-breaking priors.
  *Journal of the American Statistical Association, 96*(453), 161–173.
- Karabatsos, G., & Walker, S. G. (2009). A Bayesian nonparametric approach to test equating.
  *Psychometrika, 74*(2), 211–232.
- Kim, S., & Livingston, S. A. (2010). Comparisons among small sample equating methods in a
  common-item design. *Journal of Educational Measurement, 47*, 286–298.
- Kim, S., von Davier, A. A., & Haberman, S. (2008). Small-sample equating using a synthetic
  linking function. *Journal of Educational Measurement, 45*, 325–342.
- Kolen, M. J. (1985). Standard errors of Tucker equating. *Applied Psychological Measurement,
  9*, 209–223.
- Kolen, M. J., & Brennan, R. L. (2014). *Test equating, scaling, and linking* (3rd ed.). Springer.
- Lee, Y.-H., & von Davier, A. A. (2011). Equating through alternative kernels. In A. A. von
  Davier (Ed.), *Statistical models for test equating, scaling, and linking* (pp. 159–173).
  Springer.
- Liang, T., & von Davier, A. A. (2014). Cross-validation: An alternative bandwidth selection
  method in kernel equating. *Applied Psychological Measurement, 38*, 281–295.
- Liu, C., & Kolen, M. J. (2019). A new statistic for selecting the smoothing parameter for
  polynomial loglinear equating under the random groups design. *Journal of Educational
  Measurement, 57*(3), 458–479.
- Livingston, S. A., & Kim, S. (2009). The circle-arc method for equating in small samples.
  *Journal of Educational Measurement, 46*, 330–343.
- Lord, F. M. (1965). A strong true-score theory, with applications. *Psychometrika, 30*(3),
  239–270.
- Lord, F. M. (1982). The standard error of equipercentile equating. *Journal of Educational
  Statistics, 7*, 165–174.
- Schwarz, G. (1978). Estimating the dimension of a model. *The Annals of Statistics, 6*(2),
  461–464.
- Moses, T., & Zhang, W. (2011). Standard errors of equating differences: Prior developments,
  extensions, and simulations. *Journal of Educational and Behavioral Statistics, 36*(6),
  779–803.
- Varas, I. M., González, J., & Quintana, F. A. (2020). A Bayesian nonparametric latent approach
  for score distributions in test equating. *Journal of Educational and Behavioral Statistics,
  45*(6), 639–666.
- von Davier, A. A., Holland, P. W., & Thayer, D. T. (2004). *The kernel method of test equating*.
  Springer.
- Wiberg, M., & Bränberg, K. (2015). Kernel equating under the non-equivalent groups with
  covariates design. *Applied Psychological Measurement, 39*(5), 349–361.
- Zu, J., & Yuan, K.-H. (2012). Standard error of linear observed-score equating for the NEAT
  design with nonnormally distributed data. *Journal of Educational Measurement, 49*, 190–213.
