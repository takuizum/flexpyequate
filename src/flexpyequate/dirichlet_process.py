"""Bayesian nonparametric equating with independent Dirichlet processes.

The IDP model of Karabatsos & Walker (2009, section 2.1): the posterior distribution of the
equipercentile equating function, computed by numerical integration (no sampling).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.special import betainc, betaincinv, betaln, ndtr, ndtri, roots_legendre

from flexpyequate.distributions import FloatArray, ScoreDistribution, _freeze
from flexpyequate.errors import SpecificationError

__all__ = [
    "DirichletProcessEquatingResult",
    "NormalBase",
    "UniformMixtureBase",
    "dirichlet_process_equate",
]

# Gauss-Legendre rule on (0, 1) for the integral over the probability scale of a beta
# distribution, and the rule for the pieces of the integral that gives the posterior mean.
_NODES, _WEIGHTS = (lambda t, w: ((t + 1) / 2, w / 2))(*roots_legendre(128))
_PIECE_NODES, _PIECE_WEIGHTS = (lambda t, w: ((t + 1) / 2, w / 2))(*roots_legendre(16))
# The quantiles of the equating function at these levels are break points of that integral.
_LOWER_LEVELS = (1e-9, 1e-4, 0.01, 0.05, 0.2, 0.4)
_LEVELS = np.array([*_LOWER_LEVELS, 0.5, *(1 - level for level in reversed(_LOWER_LEVELS))])
# A normal base distribution is cut at these two probabilities.
_TAIL = 1e-12
_BISECTION_TOLERANCE = 1e-9
# Below this logarithm a beta quantile is computed from the leading term of I_u(a, b).
_LOG_TINY = float(np.log(1e-200))


def _is_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float, np.integer, np.floating))


@dataclass(frozen=True)
class NormalBase:
    r"""Normal base distribution :math:`G_0 = N(\mu, \sigma^2)` of a Dirichlet process prior.

    With normal base distributions for both forms and precisions going to infinity, the model
    gives linear equating (Karabatsos & Walker, 2009, Theorem 1).

    Parameters
    ----------
    mean : float
        Mean :math:`\mu`, on the score scale.
    sd : float
        Standard deviation :math:`\sigma > 0`.
    """

    mean: float
    sd: float

    def __post_init__(self) -> None:
        """Validate the parameters."""
        if not (_is_number(self.mean) and np.isfinite(self.mean)):
            raise SpecificationError("mean must be a finite number.")
        if not (_is_number(self.sd) and np.isfinite(self.sd) and self.sd > 0):
            raise SpecificationError("sd must be a positive finite number.")

    @classmethod
    def from_distribution(cls, distribution: ScoreDistribution, *, ddof: int = 0) -> NormalBase:
        """Take the mean and the standard deviation of a score distribution.

        Parameters
        ----------
        distribution : ScoreDistribution
            The sample.
        ddof : int, default 0
            The variance is divided by ``n - ddof``.
        """
        if not isinstance(distribution, ScoreDistribution):
            raise SpecificationError("from_distribution() takes a ScoreDistribution.")
        return cls(mean=distribution.mean, sd=distribution.sd(ddof=ddof))

    def cdf(self, values: ArrayLike) -> FloatArray:
        """Distribution function :math:`G_0` at ``values``."""
        result: FloatArray = ndtr((np.asarray(values, dtype=np.float64) - self.mean) / self.sd)
        return result

    def _range(self) -> tuple[float, float]:
        width = float(ndtri(1 - _TAIL)) * self.sd
        return self.mean - width, self.mean + width

    def _kinks(self) -> FloatArray:
        return np.empty(0)


@dataclass(frozen=True, eq=False, init=False)
class UniformMixtureBase:
    r"""Base distribution that spreads each possible score uniformly over its interval.

    .. math::

        G_0 = \sum_k g_k\, \mathrm{Uniform}(s_k - d/2,\ s_k + d/2),

    with :math:`s_k` the possible scores and :math:`d` their increment. With such base
    distributions for both forms and precisions going to infinity, the model gives
    equipercentile equating (Karabatsos & Walker, 2009, Theorem 1, which has consecutive
    integers).

    Parameters
    ----------
    scores : array_like of shape (n_scores,)
        Possible scores, strictly increasing and equally spaced.
    probabilities : array_like of shape (n_scores,)
        Weights :math:`g_k`: not negative, summing to 1.
    """

    scores: FloatArray
    probabilities: FloatArray

    def __init__(self, scores: ArrayLike, probabilities: ArrayLike) -> None:
        """Validate, copy and freeze the arrays."""
        try:
            scores = np.array(scores, dtype=np.float64)
            probabilities = np.array(probabilities, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise SpecificationError("scores and probabilities must be numeric.") from error
        if scores.ndim != 1 or scores.size < 2 or probabilities.shape != scores.shape:
            raise SpecificationError(
                "scores and probabilities must be vectors of the same length (at least 2)."
            )
        steps = np.diff(scores)
        if not (np.all(np.isfinite(scores)) and np.all(steps > 0)):
            raise SpecificationError("scores must be finite and strictly increasing.")
        if not np.allclose(steps, steps[0], rtol=1e-9, atol=0):
            raise SpecificationError("scores must be equally spaced.")
        if not (np.all(np.isfinite(probabilities)) and np.all(probabilities >= 0)):
            raise SpecificationError("probabilities must be finite and not negative.")
        if abs(probabilities.sum() - 1) > 1e-9:
            raise SpecificationError("probabilities must sum to 1.")
        object.__setattr__(self, "scores", _freeze(scores))
        object.__setattr__(self, "probabilities", _freeze(probabilities / probabilities.sum()))

    @classmethod
    def from_distribution(cls, distribution: ScoreDistribution) -> UniformMixtureBase:
        """Take the possible scores and the relative frequencies of a score distribution."""
        if not isinstance(distribution, ScoreDistribution):
            raise SpecificationError("from_distribution() takes a ScoreDistribution.")
        return cls(scores=distribution.scores, probabilities=distribution.probabilities)

    def cdf(self, values: ArrayLike) -> FloatArray:
        """Distribution function :math:`G_0` at ``values`` (piecewise linear)."""
        knots = self._kinks()
        heights = np.concatenate([[0.0], np.cumsum(self.probabilities)])
        heights[-1] = 1.0
        result: FloatArray = np.interp(np.asarray(values, dtype=np.float64), knots, heights)
        return result

    def _range(self) -> tuple[float, float]:
        knots = self._kinks()
        return float(knots[0]), float(knots[-1])

    def _kinks(self) -> FloatArray:
        half = (self.scores[1] - self.scores[0]) / 2
        return np.concatenate([[self.scores[0] - half], self.scores + half])


BaseDistribution = NormalBase | UniformMixtureBase


def _log_quantiles(a: FloatArray, b: FloatArray) -> FloatArray:
    """Logarithms of the quantiles of Beta(a, b) at the nodes: one row per element.

    A quantile below 1e-200 is taken from the leading term of the distribution function,
    I_u(a, b) = u^a / (a B(a, b)), whose relative error is of the order of u.
    """
    a, b = a[:, None], b[:, None]
    with np.errstate(divide="ignore"):
        direct = np.log(betaincinv(a, b, _NODES))
    leading = (np.log(_NODES) + np.log(a) + betaln(a, b)) / a
    result: FloatArray = np.where(direct < _LOG_TINY, leading, direct)
    return result


def _cdf_at(a: FloatArray, b: FloatArray, log_points: FloatArray) -> FloatArray:
    """Distribution function of Beta(a, b) at exp(log_points) (rows), with the same leading term."""
    a, b = a[:, None], b[:, None]
    direct = betainc(a, b, np.exp(log_points))
    leading = np.exp(np.minimum(a * log_points - np.log(a) - betaln(a, b), 0.0))
    result: FloatArray = np.where(log_points < _LOG_TINY, leading, direct)
    return result


def _x_points(a_x: FloatArray, b_x: FloatArray) -> FloatArray:
    """Log quantiles at the nodes of B_X, or of 1 - B_X where B_X has its mean above 1/2."""
    flip = a_x > b_x
    return _log_quantiles(np.where(flip, b_x, a_x), np.where(flip, a_x, b_x))


def _probability_not_below(
    a_x: FloatArray, b_x: FloatArray, x_points: FloatArray, a_y: FloatArray, b_y: FloatArray
) -> FloatArray:
    r"""Probability that :math:`B_Y \ge B_X` for independent beta variables (elementwise).

    The integral is taken over the probability scale of the variable with the smaller
    variance. Where :math:`B_X` has its mean above 1/2, both variables are replaced by their
    complements, so that a distribution concentrated at 1 is treated like one concentrated at
    0. A first parameter of 0 means the variable is 0 with probability 1, a second parameter
    of 0 that it is 1; :math:`B_X` is never degenerate here. ``x_points`` comes from
    :func:`_x_points` (one row per element, or one row for all).
    """
    a_x, b_x, a_y, b_y = np.broadcast_arrays(a_x, b_x, a_y, b_y)
    x_points = np.broadcast_to(x_points, (a_x.size, _NODES.size))
    result = np.empty(a_x.shape)
    zero, one = a_y <= 0, b_y <= 0
    result[zero] = 0.0
    result[one & ~zero] = 1.0
    regular = ~(zero | one)
    if not np.any(regular):
        return result
    ax, bx, ay, by = (values[regular] for values in (a_x, b_x, a_y, b_y))
    flip = ax > bx
    # After the exchange: first = B_X (or 1 - B_X), second = B_Y (or 1 - B_Y).
    a1, b1 = np.where(flip, bx, ax), np.where(flip, ax, bx)
    a2, b2 = np.where(flip, by, ay), np.where(flip, ay, by)
    variance1 = a1 * b1 / ((a1 + b1) ** 2 * (a1 + b1 + 1))
    variance2 = a2 * b2 / ((a2 + b2) ** 2 * (a2 + b2 + 1))
    by_first = variance1 <= variance2
    values = np.empty(ax.shape[0])  # P(second >= first)
    if np.any(by_first):
        points = x_points[regular][by_first]
        values[by_first] = (1.0 - _cdf_at(a2[by_first], b2[by_first], points)) @ _WEIGHTS
    if np.any(~by_first):
        points = _log_quantiles(a2[~by_first], b2[~by_first])
        values[~by_first] = _cdf_at(a1[~by_first], b1[~by_first], points) @ _WEIGHTS
    values = np.clip(values, 0.0, 1.0)
    result[regular] = np.where(flip, 1.0 - values, values)
    return result


@dataclass(frozen=True, eq=False)
class _Posterior:
    """Posterior of one distribution function: the beta parameters at any value."""

    scores: FloatArray
    cumulative_counts: FloatArray
    n: float
    precision: float
    base: BaseDistribution

    def parameters(self, values: FloatArray) -> tuple[FloatArray, FloatArray]:
        index = np.searchsorted(self.scores, values, side="right")
        below = np.concatenate([[0.0], self.cumulative_counts])[index]
        prior = self.base.cdf(values)
        return (
            self.precision * prior + below,
            self.precision * (1.0 - prior) + (self.n - below),
        )


def _posterior(
    distribution: ScoreDistribution, precision: float, base: BaseDistribution
) -> _Posterior:
    counts = np.cumsum(distribution.frequencies)
    counts[-1] = distribution.n
    return _Posterior(distribution.scores, counts, distribution.n, precision, base)


@dataclass(frozen=True, eq=False)
class DirichletProcessEquatingResult:
    r"""Posterior of the equating function under independent Dirichlet process priors.

    Attributes
    ----------
    scores : numpy.ndarray
        The possible scores of form X.
    equated : numpy.ndarray
        The posterior means of :math:`e_Y(x) = F_Y^{-1}(F_X(x))` at the scores (the point
        estimate of Karabatsos & Walker, 2009).
    median : numpy.ndarray
        The posterior medians. Not in the article.
    lower, upper : numpy.ndarray
        The ends of the equal-tailed credible interval. Not in the article.
    x, y : ScoreDistribution
        The two samples.
    precision_x, precision_y : float
        Precisions :math:`m_X`, :math:`m_Y` of the priors.
    base_x, base_y : NormalBase or UniformMixtureBase
        Base distributions of the priors.
    credible_level : float
        Probability content of the credible interval.
    """

    scores: FloatArray
    equated: FloatArray
    median: FloatArray = field(repr=False)
    lower: FloatArray = field(repr=False)
    upper: FloatArray = field(repr=False)
    x: ScoreDistribution
    y: ScoreDistribution
    precision_x: float
    precision_y: float
    base_x: BaseDistribution
    base_y: BaseDistribution
    credible_level: float

    @property
    def table(self) -> pd.DataFrame:
        """One row per possible score of form X.

        Columns ``score``, ``equated`` (posterior mean), ``median``, ``lower`` and ``upper``.
        """
        return pd.DataFrame(
            {
                "score": self.scores,
                "equated": self.equated,
                "median": self.median,
                "lower": self.lower,
                "upper": self.upper,
            }
        )

    def transform(self, values: ArrayLike) -> FloatArray:
        r"""Posterior mean of the equated score at arbitrary scores of form X.

        The posterior of :math:`F_X(x)` is :math:`\mathrm{Beta}(a_X(x), b_X(x))` with
        :math:`a_X(x) = m_X G_{0X}(x) + n_X \hat F_X(x)` at every real :math:`x`, so the
        posterior mean of :math:`e_Y(x) = F_Y^{-1}(F_X(x))` is defined there, and at a possible
        score it is ``equated``. Between two possible scores :math:`\hat F_X` is constant and
        only the base distribution moves: this is not the interpolation by percentile ranks of
        :meth:`flexpyequate.EquatingResult.transform`. The function jumps at the observed
        scores of form X, and with small precisions it is nearly a step function.

        Parameters
        ----------
        values : array_like
            Scores of form X (any real numbers).

        Returns
        -------
        numpy.ndarray
            The posterior means, same shape as ``values``.

        Raises
        ------
        SpecificationError
            If a value is not finite, or if :math:`F_X` is 0 or 1 with probability 1 at a value
            (:math:`a_X(x) = 0` or :math:`b_X(x) = 0`, for example outside the support of a
            ``UniformMixtureBase`` beyond the observed scores).

        Notes
        -----
        Every value takes one numerical integration (about 0.1 s).
        """
        points = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(points)):
            raise SpecificationError("The scores must be finite numbers.")
        means, _ = _summaries(
            self.x,
            self.y,
            self.precision_x,
            self.precision_y,
            self.base_x,
            self.base_y,
            points.ravel(),
            self.credible_level,
        )
        return means.reshape(points.shape)

    def posterior_cdf(self, score: float, values: ArrayLike) -> FloatArray:
        r"""Posterior distribution function of the equated score of one score of form X.

        .. math::

            H_x(y) = \Pr\bigl(e_Y(x) \le y \mid \text{data}\bigr)
            = \int_0^1 \bigl[1 - I_u(a_Y(y), b_Y(y))\bigr]\,
            \beta\bigl(u; a_X(x), b_X(x)\bigr)\, du .

        Parameters
        ----------
        score : float
            A score :math:`x` of form X (any real number).
        values : array_like
            Values :math:`y` on the scale of form Y.

        Returns
        -------
        numpy.ndarray
            :math:`H_x(y)`, with the shape of ``values``.
        """
        if not (_is_number(score) and np.isfinite(score)):
            raise SpecificationError("score must be a finite number.")
        targets = np.asarray(values, dtype=np.float64)
        a_x, b_x = _posterior(self.x, self.precision_x, self.base_x).parameters(
            np.array([float(score)])
        )
        if a_x[0] <= 0 or b_x[0] <= 0:
            raise SpecificationError(
                f"F_X({score}) is 0 or 1 with probability 1; the equating function is not "
                "defined there."
            )
        a_y, b_y = _posterior(self.y, self.precision_y, self.base_y).parameters(targets.ravel())
        return _probability_not_below(a_x, b_x, _x_points(a_x, b_x), a_y, b_y).reshape(
            targets.shape
        )

    def __repr__(self) -> str:
        """Summarise the result."""
        return (
            f"DirichletProcessEquatingResult(precision_x={self.precision_x:g}, "
            f"precision_y={self.precision_y:g}, base_x={type(self.base_x).__name__}, "
            f"base_y={type(self.base_y).__name__}, n_scores={self.scores.size})"
        )


def _quantiles(
    a_x: FloatArray,
    b_x: FloatArray,
    posterior_y: _Posterior,
    levels: FloatArray,
    lower: float,
    upper: float,
) -> FloatArray:
    """Quantiles inf{y : H_x(y) >= p} for every score (rows) and level (columns)."""
    shape = (a_x.size, levels.size)
    a = np.broadcast_to(a_x[:, None], shape).ravel()
    b = np.broadcast_to(b_x[:, None], shape).ravel()
    target = np.broadcast_to(levels[None, :], shape).ravel()
    points = np.repeat(_x_points(a_x, b_x), levels.size, axis=0)

    def cdf(values: FloatArray) -> FloatArray:
        return _probability_not_below(a, b, points, *posterior_y.parameters(values))

    low = np.full(a.size, lower)
    high = np.full(a.size, upper)
    at_lower = cdf(low) >= target
    # Invariant of the bisection: H(low) < p <= H(high), or the end of the range.
    while np.max(high - low) > _BISECTION_TOLERANCE:
        middle = (low + high) / 2
        reached = cdf(middle) >= target
        high = np.where(reached, middle, high)
        low = np.where(reached, low, middle)
    # A jump of H (an observed score of Y) inside the last bracket is the quantile itself.
    scores = posterior_y.scores
    following = scores[np.minimum(np.searchsorted(scores, low, side="right"), scores.size - 1)]
    high = np.where((following > low) & (following <= high), following, high)
    return np.where(at_lower, lower, high).reshape(shape)


def _posterior_mean(
    a_x: float,
    b_x: float,
    posterior_y: _Posterior,
    breaks: FloatArray,
) -> float:
    """Mean of the equated score: the integral of 1 - H_x between the break points."""
    left, width = breaks[:-1], np.diff(breaks)
    keep = width > 0
    points = left[keep, None] + width[keep, None] * _PIECE_NODES
    a_y, b_y = posterior_y.parameters(points.ravel())
    first, second = np.array([a_x]), np.array([b_x])
    survival = 1.0 - _probability_not_below(first, second, _x_points(first, second), a_y, b_y)
    return float(breaks[0] + (survival.reshape(points.shape) @ _PIECE_WEIGHTS) @ width[keep])


def _summaries(
    x: ScoreDistribution,
    y: ScoreDistribution,
    precision_x: float,
    precision_y: float,
    base_x: BaseDistribution,
    base_y: BaseDistribution,
    points: FloatArray,
    credible_level: float,
) -> tuple[FloatArray, FloatArray]:
    """Posterior means and quantiles (break levels, then the two ends of the interval)."""
    posterior_x = _posterior(x, float(precision_x), base_x)
    posterior_y = _posterior(y, float(precision_y), base_y)
    a_x, b_x = posterior_x.parameters(points)
    if np.any(a_x <= 0) or np.any(b_x <= 0):
        score = points[np.argmax((a_x <= 0) | (b_x <= 0))]
        raise SpecificationError(
            f"F_X({score:g}) is 0 or 1 with probability 1 (no observation and no prior "
            "probability on one side of that score); the equating function is not defined "
            "there."
        )

    base_lower, base_upper = base_y._range()
    lower = min(base_lower, float(y.scores[0]))
    upper = max(base_upper, float(y.scores[-1]))
    tail = (1 - float(credible_level)) / 2
    levels = np.concatenate([_LEVELS, [tail, 1 - tail]])
    quantiles = _quantiles(a_x, b_x, posterior_y, levels, lower, upper)
    fixed = np.concatenate([[lower, upper], y.scores, base_y._kinks()])
    fixed = fixed[(fixed >= lower) & (fixed <= upper)]
    means = np.array(
        [
            _posterior_mean(
                float(a_x[row]),
                float(b_x[row]),
                posterior_y,
                np.unique(np.concatenate([fixed, quantiles[row, : _LEVELS.size]])),
            )
            for row in range(points.size)
        ]
    )
    return means, quantiles


def dirichlet_process_equate(
    x: ScoreDistribution,
    y: ScoreDistribution,
    *,
    precision_x: float,
    precision_y: float,
    base_x: BaseDistribution,
    base_y: BaseDistribution,
    credible_level: float = 0.95,
) -> DirichletProcessEquatingResult:
    r"""Equate form X to form Y with independent Dirichlet process priors (IDP model).

    The distribution functions of the two forms have independent priors
    :math:`F_X \sim \mathrm{DP}(m_X, G_{0X})` and :math:`F_Y \sim \mathrm{DP}(m_Y, G_{0Y})`
    (Karabatsos & Walker, 2009, section 2.1). Given samples of sizes :math:`n_X`, :math:`n_Y`
    with empirical distribution functions :math:`\hat F_X`, :math:`\hat F_Y`,

    .. math::

        F_X(x) \mid \text{data} \sim \mathrm{Beta}\bigl(a_X(x), b_X(x)\bigr), \qquad
        a_X(x) = m_X G_{0X}(x) + n_X \hat F_X(x), \quad
        b_X(x) = m_X [1 - G_{0X}(x)] + n_X [1 - \hat F_X(x)],

    and likewise for :math:`F_Y(y)`, independently. For the equating function
    :math:`e_Y(x) = F_Y^{-1}(F_X(x))` with :math:`F_Y^{-1}(u) = \inf\{y : F_Y(y) \ge u\}`, the
    article gives :math:`\Pr(e_Y(x) > y \mid F_X, \text{data}) = I_{F_X(x)}(a_Y(y), b_Y(y))`.
    Integrating over :math:`F_X(x)`,

    .. math::

        H_x(y) = \Pr\bigl(e_Y(x) \le y \mid \text{data}\bigr)
        = \int_0^1 \bigl[1 - I_u(a_Y(y), b_Y(y))\bigr]\,
        \beta\bigl(u; a_X(x), b_X(x)\bigr)\, du,

    from which the posterior mean :math:`y_{\min} + \int [1 - H_x(y)]\, dy` and the quantiles
    :math:`\inf\{y : H_x(y) \ge p\}` are computed by numerical integration and bisection. The
    sampling procedure of the article, which leaves out the continuous part of this
    distribution, is not used.

    With precisions going to infinity the posterior concentrates on the base distributions
    (Theorem 1 of the article): normal base distributions give linear equating (mean equating
    if their standard deviations are equal), and base distributions that spread every score
    uniformly over its interval give equipercentile equating. With precisions going to 0 the
    posterior is the Bayesian bootstrap of the two samples.

    Parameters
    ----------
    x, y : ScoreDistribution
        Score distributions of two independent samples, one per form.
    precision_x, precision_y : float
        Precisions :math:`m_X > 0` and :math:`m_Y > 0` of the priors (prior sample sizes).
        There is no default.
    base_x, base_y : NormalBase or UniformMixtureBase
        Base distributions :math:`G_{0X}` and :math:`G_{0Y}`, on the score scales. There is no
        default.
    credible_level : float, default 0.95
        Probability content of the equal-tailed credible interval.

    Returns
    -------
    DirichletProcessEquatingResult
        The posterior mean, median and credible interval of the equated score of every
        possible score of form X.

    Raises
    ------
    SpecificationError
        If an argument has the wrong type or is out of range, or if :math:`F_X(x)` is 0 or 1
        with probability 1 at a possible score of form X (:math:`a_X(x) = 0` or
        :math:`b_X(x) = 0`).

    Notes
    -----
    The posterior median and the credible interval are not in the article. No random numbers
    are used. The integral over :math:`u` uses 128 Gauss-Legendre nodes on the probability
    scale of the beta distribution with the smaller variance; a normal base distribution of
    form Y is cut at its quantiles :math:`10^{-12}` and :math:`1 - 10^{-12}`.

    References
    ----------
    Karabatsos, G., & Walker, S. G. (2009). A Bayesian nonparametric approach to test equating.
    *Psychometrika, 74*(2), 211-232.
    """
    for name, distribution in (("x", x), ("y", y)):
        if not isinstance(distribution, ScoreDistribution):
            raise SpecificationError(f"{name} must be a ScoreDistribution.")
    for name, precision in (("precision_x", precision_x), ("precision_y", precision_y)):
        if not (_is_number(precision) and np.isfinite(precision) and precision > 0):
            raise SpecificationError(f"{name} must be a positive finite number.")
    for name, base in (("base_x", base_x), ("base_y", base_y)):
        if not isinstance(base, (NormalBase, UniformMixtureBase)):
            raise SpecificationError(f"{name} must be a NormalBase or a UniformMixtureBase.")
    if not (_is_number(credible_level) and 0 < credible_level < 1):
        raise SpecificationError("credible_level must be in (0, 1).")

    means, quantiles = _summaries(
        x, y, float(precision_x), float(precision_y), base_x, base_y, x.scores, credible_level
    )
    return DirichletProcessEquatingResult(
        scores=_freeze(x.scores),
        equated=_freeze(means),
        median=_freeze(quantiles[:, _LEVELS.size // 2]),
        lower=_freeze(quantiles[:, -2]),
        upper=_freeze(quantiles[:, -1]),
        x=x,
        y=y,
        precision_x=float(precision_x),
        precision_y=float(precision_y),
        base_x=base_x,
        base_y=base_y,
        credible_level=float(credible_level),
    )
