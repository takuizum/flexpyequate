"""Bayesian nonparametric equating with a latent variable model.

The model of Varas, González & Quintana (2020): every score is an interval of a continuous
latent variable whose distribution is a truncated Dirichlet process mixture of normals, fitted
with a blocked Gibbs sampler; the equating function is the equipercentile function of the two
latent distributions.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.special import ndtr, ndtri

from flexpyequate.distributions import FloatArray, ScoreDistribution, _freeze
from flexpyequate.errors import ConvergenceWarning, SpecificationError
from flexpyequate.methods import _as_generator

__all__ = ["LatentEquatingResult", "LatentPrior", "latent_equate"]

IntArray = NDArray[np.intp]

# The latent scale: the outer thresholds that place the scores (the model has -inf and inf).
_LOWER, _UPPER = -10.0, 10.0
_BISECTION_TOLERANCE = 1e-10
_R_HAT_LIMIT = 1.1
_SMALLEST = 1e-300


def _is_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float, np.integer, np.floating))


@dataclass(frozen=True)
class LatentPrior:
    r"""Hyperparameters of the latent model of Varas, González & Quintana (2020).

    .. math::

        \mu_l \mid s_l \sim N(\lambda, \tau / s_l), \quad
        s_l \sim \mathrm{Gamma}(\alpha_0, \beta), \quad
        \lambda \sim N(q_0, Q_0), \quad \tau \sim \mathrm{IG}(w_0, W_0), \quad
        \beta \sim \mathrm{Gamma}(c_0, C_0), \quad M \sim \mathrm{Gamma}(a_0, b_0),

    with :math:`s_l` the precision of component :math:`l`, the second argument of :math:`N` a
    variance, Gamma with shape and rate, and IG (inverse gamma) with shape and scale. The
    defaults are the values of the article; it gives :math:`C_0 = 2` with the model and
    :math:`C_0 = 10` in its application, and 2 is used here. The argument names are the
    parameter that a prior belongs to, followed by the role of the hyperparameter:

    =================== ================ ==========================
    Argument            Symbol           Role
    =================== ================ ==========================
    ``precision_shape`` :math:`\alpha_0` shape of :math:`s_l`
    ``lambda_mean``     :math:`q_0`      mean of :math:`\lambda`
    ``lambda_variance`` :math:`Q_0`      variance of :math:`\lambda`
    ``tau_shape``       :math:`w_0`      shape of :math:`\tau`
    ``tau_scale``       :math:`W_0`      scale of :math:`\tau`
    ``beta_shape``      :math:`c_0`      shape of :math:`\beta`
    ``beta_rate``       :math:`C_0`      rate of :math:`\beta`
    ``mass_shape``      :math:`a_0`      shape of :math:`M`
    ``mass_rate``       :math:`b_0`      rate of :math:`M`
    =================== ================ ==========================

    Parameters
    ----------
    precision_shape : float, default 3.0
        Shape :math:`\alpha_0` of the precisions :math:`s_l` of the components.
    lambda_mean, lambda_variance : float, default 0.0 and 49.0
        Mean :math:`q_0` and variance :math:`Q_0` of :math:`\lambda`.
    tau_shape, tau_scale : float, default 3.0 and 49.0
        Shape :math:`w_0` and scale :math:`W_0` of :math:`\tau`.
    beta_shape, beta_rate : float, default 20.0 and 2.0
        Shape :math:`c_0` and rate :math:`C_0` of :math:`\beta`.
    mass_shape, mass_rate : float, default 4.0 and 2.0
        Shape :math:`a_0` and rate :math:`b_0` of the precision :math:`M` of the Dirichlet
        process.
    """

    precision_shape: float = 3.0
    lambda_mean: float = 0.0
    lambda_variance: float = 49.0
    tau_shape: float = 3.0
    tau_scale: float = 49.0
    beta_shape: float = 20.0
    beta_rate: float = 2.0
    mass_shape: float = 4.0
    mass_rate: float = 2.0

    def __post_init__(self) -> None:
        """Validate the hyperparameters."""
        if not (_is_number(self.lambda_mean) and np.isfinite(self.lambda_mean)):
            raise SpecificationError("lambda_mean must be a finite number.")
        for name in (
            "precision_shape",
            "lambda_variance",
            "tau_shape",
            "tau_scale",
            "beta_shape",
            "beta_rate",
            "mass_shape",
            "mass_rate",
        ):
            value = getattr(self, name)
            if not (_is_number(value) and np.isfinite(value) and value > 0):
                raise SpecificationError(f"{name} must be a positive finite number.")


def _thresholds(n_categories: int) -> FloatArray:
    r"""Thresholds :math:`\gamma_k = -10 + 20 k / (C + 1)`, :math:`k = 0, \dots, C + 1`."""
    return np.linspace(_LOWER, _UPPER, n_categories + 1)


def _precision_parameters(
    n: FloatArray,
    mean: FloatArray,
    sum_of_squares: FloatArray,
    lam: float,
    tau: float,
    beta: float,
    precision_shape: float,
) -> tuple[FloatArray, FloatArray]:
    r"""Shape and rate of the precision of a component, its mean integrated out.

    .. math::

        s_l \sim \mathrm{Gamma}\Bigl(\alpha_0 + \frac{n_l}{2},\
        \beta + \frac{SS_l}{2} + \frac{n_l (\bar z_l - \lambda)^2}{2 (n_l \tau + 1)}\Bigr)

    (a correction of the form printed in appendix G of Varas et al., 2020).
    """
    shape = precision_shape + n / 2
    rate = beta + sum_of_squares / 2 + n * (mean - lam) ** 2 / (2 * (n * tau + 1))
    return shape, rate


def _mean_parameters(
    n: FloatArray, mean: FloatArray, precision: FloatArray, lam: float, tau: float
) -> tuple[FloatArray, FloatArray]:
    r"""Mean and variance of the mean of a component given its precision.

    .. math::

        \mu_l \mid s_l \sim N\Bigl(\frac{\lambda / \tau + n_l \bar z_l}{n_l + 1 / \tau},\
        \frac{1}{s_l (n_l + 1 / \tau)}\Bigr)

    (the variance is a correction of the form printed in appendix G of Varas et al., 2020).
    """
    weight = n + 1 / tau
    return (lam / tau + n * mean) / weight, 1 / (precision * weight)


def _tau_parameters(
    means: FloatArray, precisions: FloatArray, lam: float, prior: LatentPrior
) -> tuple[float, float]:
    """Shape and scale of the inverse gamma distribution of tau."""
    return (
        prior.tau_shape + means.size / 2,
        prior.tau_scale + float(np.sum(precisions * (means - lam) ** 2)) / 2,
    )


def _lambda_parameters(
    means: FloatArray, precisions: FloatArray, tau: float, prior: LatentPrior
) -> tuple[float, float]:
    """Mean and variance of lambda."""
    variance = 1 / (float(np.sum(precisions)) / tau + 1 / prior.lambda_variance)
    return variance * (
        prior.lambda_mean / prior.lambda_variance + float(np.sum(means * precisions)) / tau
    ), variance


def _beta_parameters(precisions: FloatArray, prior: LatentPrior) -> tuple[float, float]:
    """Shape and rate of beta."""
    return prior.beta_shape + precisions.size * prior.precision_shape, prior.beta_rate + float(
        np.sum(precisions)
    )


def _mass_parameters(sticks: FloatArray, prior: LatentPrior) -> tuple[float, float]:
    r"""Shape and rate of the precision :math:`M` of the Dirichlet process.

    .. math::

        M \sim \mathrm{Gamma}\Bigl(a_0 + N - 1,\ b_0 - \sum_{k < N} \log(1 - V_k)\Bigr)

    (appendix G of Varas et al., 2020, prints the weights :math:`p_k` in place of the sticks
    :math:`V_k`).
    """
    remaining = np.maximum(1 - sticks[:-1], _SMALLEST)
    return prior.mass_shape + sticks.size - 1, prior.mass_rate - float(np.sum(np.log(remaining)))


def _weights(sticks: FloatArray) -> FloatArray:
    """Weights of the truncated stick-breaking construction."""
    weights: FloatArray = sticks * np.concatenate([[1.0], np.cumprod(1 - sticks[:-1])])
    return weights


class _Chain:
    """State of one chain of the blocked Gibbs sampler for one form."""

    def __init__(
        self,
        categories: IntArray,
        n_components: int,
        prior: LatentPrior,
        rng: np.random.Generator,
    ) -> None:
        self.prior = prior
        self.rng = rng
        self.n_components = n_components
        thresholds = _thresholds(n_components)
        self.midpoints = (thresholds[:-1] + thresholds[1:]) / 2
        self.lower = thresholds[:-1].copy()
        self.upper = thresholds[1:].copy()
        self.lower[0], self.upper[-1] = -np.inf, np.inf
        # Starting values: the parameters from the prior, Z at the midpoints of its intervals.
        self.mass = rng.gamma(prior.mass_shape) / prior.mass_rate
        self.beta = rng.gamma(prior.beta_shape) / prior.beta_rate
        self.tau = prior.tau_scale / rng.gamma(prior.tau_shape)
        self.lam = prior.lambda_mean + np.sqrt(prior.lambda_variance) * rng.standard_normal()
        self.precisions = rng.gamma(prior.precision_shape, size=n_components) / self.beta
        self.means = self.lam + np.sqrt(self.tau / self.precisions) * rng.standard_normal(
            n_components
        )
        self.sticks = np.append(rng.beta(1.0, self.mass, size=n_components - 1), 1.0)
        self.weights = _weights(self.sticks)
        self.set_categories(categories)
        self.z = self.midpoints[self.categories]
        self.labels = np.zeros(self.categories.size, dtype=np.intp)
        self._draw_labels()

    def set_categories(self, categories: IntArray) -> None:
        self.categories = categories
        self.z_lower = self.lower[categories]
        self.z_upper = self.upper[categories]

    def _draw_z(self) -> None:
        """Step 1: Z from the normal of its component, truncated to the interval of its score."""
        mean = self.means[self.labels]
        scale = 1 / np.sqrt(self.precisions[self.labels])
        low = (self.z_lower - mean) / scale
        high = (self.z_upper - mean) / scale
        # Work in the lower tail, where the normal distribution function keeps its precision.
        flip = low > 0
        first = np.where(flip, -high, low)
        second = np.where(flip, -low, high)
        p_first, p_second = ndtr(first), ndtr(second)
        uniform = self.rng.random(mean.size)
        with np.errstate(divide="ignore"):
            standard = ndtri(p_first + uniform * (p_second - p_first))
        standard = np.clip(standard, first, second)
        # An interval far in a tail has no probability in floating point: take its nearer end.
        standard = np.where(np.isfinite(standard), standard, np.where(flip, first, second))
        self.z = mean + scale * np.where(flip, -standard, standard)

    def _draw_labels(self) -> None:
        """Step 2: the component of every observation."""
        with np.errstate(divide="ignore"):
            log_weights = np.log(self.weights) + 0.5 * np.log(self.precisions)
        log_probability = log_weights - 0.5 * self.precisions * (self.z[:, None] - self.means) ** 2
        log_probability -= log_probability.max(axis=1, keepdims=True)
        cumulative = np.cumsum(np.exp(log_probability), axis=1)
        uniform = self.rng.random(self.z.size) * cumulative[:, -1]
        labels = np.sum(cumulative < uniform[:, None], axis=1)
        self.labels = np.minimum(labels, self.n_components - 1)

    def _draw_parameters(self) -> None:
        """Draw the parameters: steps 3 to 8."""
        prior, rng, size = self.prior, self.rng, self.n_components
        counts = np.bincount(self.labels, minlength=size).astype(np.float64)
        sums = np.bincount(self.labels, weights=self.z, minlength=size)
        occupied = counts > 0
        means = np.where(occupied, sums / np.maximum(counts, 1), 0.0)
        deviations = self.z - means[self.labels]
        sum_of_squares = np.bincount(self.labels, weights=deviations**2, minlength=size)
        # Step 3: the sticks.
        after = counts.sum() - np.cumsum(counts)
        self.sticks = np.append(rng.beta(1 + counts[:-1], self.mass + after[:-1]), 1.0)
        self.weights = _weights(self.sticks)
        # Step 4: the precisions (means integrated out), then the means.
        shape, rate = _precision_parameters(
            counts, means, sum_of_squares, self.lam, self.tau, self.beta, prior.precision_shape
        )
        self.precisions = np.maximum(rng.gamma(shape) / rate, _SMALLEST)
        location, variance = _mean_parameters(counts, means, self.precisions, self.lam, self.tau)
        self.means = location + np.sqrt(variance) * rng.standard_normal(size)
        # Steps 5 to 8.
        shape_tau, scale_tau = _tau_parameters(self.means, self.precisions, self.lam, prior)
        self.tau = scale_tau / rng.gamma(shape_tau)
        mean_lam, variance_lam = _lambda_parameters(self.means, self.precisions, self.tau, prior)
        self.lam = mean_lam + np.sqrt(variance_lam) * rng.standard_normal()
        shape_beta, rate_beta = _beta_parameters(self.precisions, prior)
        self.beta = rng.gamma(shape_beta) / rate_beta
        shape_mass, rate_mass = _mass_parameters(self.sticks, prior)
        self.mass = rng.gamma(shape_mass) / rate_mass

    def sweep(self) -> None:
        """One iteration: steps 1 to 8 of appendix G."""
        self._draw_z()
        self._draw_labels()
        self._draw_parameters()


def _mixture_cdf(
    values: FloatArray,
    weights: FloatArray,
    means: FloatArray,
    precisions: FloatArray,
    *,
    upper: bool = False,
) -> FloatArray:
    """Distribution function of the mixture of every draw (rows) at ``values`` (columns).

    With ``upper`` the survival function, which keeps its precision in the upper tail.
    """
    standard = (values[..., None] - means[:, None, :]) * np.sqrt(precisions)[:, None, :]
    tail = ndtr(-standard) if upper else ndtr(standard)
    result: FloatArray = np.einsum("tjk,tk->tj", tail, weights)
    return result


def _mixture_quantile(
    probabilities: FloatArray,
    survival: FloatArray,
    weights: FloatArray,
    means: FloatArray,
    precisions: FloatArray,
) -> FloatArray:
    """Inverse of the mixture distribution function of every draw, by bisection.

    ``survival`` is 1 minus ``probabilities``, computed without rounding; above the median
    the survival function is inverted.
    """
    by_upper = probabilities > 0.5
    spread = 40 / np.sqrt(precisions)
    low = np.broadcast_to(np.min(means - spread, axis=1)[:, None], probabilities.shape).copy()
    high = np.broadcast_to(np.max(means + spread, axis=1)[:, None], probabilities.shape).copy()
    while np.max(high - low) > _BISECTION_TOLERANCE:
        middle = (low + high) / 2
        below = np.where(
            by_upper,
            _mixture_cdf(middle, weights, means, precisions, upper=True) > survival,
            _mixture_cdf(middle, weights, means, precisions) < probabilities,
        )
        low = np.where(below, middle, low)
        high = np.where(below, high, middle)
    return (low + high) / 2


def _split_r_hat(draws: FloatArray) -> FloatArray:
    r"""Potential scale reduction factor with split chains (Gelman et al., 2013, section 11.4).

    ``draws`` has the shape (chains, draws, quantities).
    """
    half = draws.shape[1] // 2
    sequences = np.concatenate([draws[:, :half], draws[:, half : 2 * half]], axis=0)
    n = sequences.shape[1]
    within = np.mean(np.var(sequences, axis=1, ddof=1), axis=0)
    between = n * np.var(np.mean(sequences, axis=1), axis=0, ddof=1)
    pooled = (n - 1) / n * within + between / n
    with np.errstate(divide="ignore", invalid="ignore"):
        result: FloatArray = np.sqrt(pooled / within)
    return result


def _effective_sample_size(draws: FloatArray) -> FloatArray:
    r"""Effective sample size (Gelman et al., 2013, section 11.5), with split chains.

    :math:`m n / (1 + 2 \sum_t \hat\rho_t)`, :math:`\hat\rho_t = 1 - V_t / (2\,
    \widehat{\mathrm{var}}^+)` with :math:`V_t` the variogram at lag :math:`t`; the sum stops
    before the first odd lag at which the sum of two successive autocorrelations is negative.
    """
    half = draws.shape[1] // 2
    sequences = np.concatenate([draws[:, :half], draws[:, half : 2 * half]], axis=0)
    m, n, n_quantities = sequences.shape
    within = np.mean(np.var(sequences, axis=1, ddof=1), axis=0)
    between = n * np.var(np.mean(sequences, axis=1), axis=0, ddof=1)
    pooled = (n - 1) / n * within + between / n
    result = np.full(n_quantities, float(m * n))
    for column in range(n_quantities):
        if not pooled[column] > 0:
            result[column] = np.nan
            continue
        total, lag = 0.0, 1
        while lag + 1 < n:
            pair = 0.0
            for step in (lag, lag + 1):
                difference = sequences[:, step:, column] - sequences[:, :-step, column]
                pair += 1 - float(np.mean(difference**2)) / (2 * pooled[column])
            if pair < 0:
                break
            total += pair
            lag += 2
        result[column] = min(m * n / (1 + 2 * total), float(m * n))
    return result


def _highest_density_interval(draws: FloatArray, level: float) -> tuple[FloatArray, FloatArray]:
    """Shortest interval that holds the share ``level`` of the draws (columns)."""
    ordered = np.sort(draws, axis=0)
    n = ordered.shape[0]
    held = min(max(int(np.ceil(level * n)), 1), n)
    widths = ordered[held - 1 :] - ordered[: n - held + 1]
    start = np.argmin(widths, axis=0)
    columns = np.arange(ordered.shape[1])
    return ordered[start, columns], ordered[start + held - 1, columns]


@dataclass(frozen=True)
class _Draws:
    """Kept draws of the mixture of one form: arrays of shape (draws, components)."""

    weights: FloatArray
    means: FloatArray
    precisions: FloatArray


def _sample(
    distribution: ScoreDistribution,
    prior: LatentPrior,
    rng: np.random.Generator,
    n_iterations: int,
    n_burn_in: int,
    thinning: int,
) -> _Draws:
    """Run one chain and keep every ``thinning``-th draw after the burn-in."""
    counts = np.rint(distribution.frequencies).astype(np.intp)
    categories = np.repeat(np.arange(counts.size, dtype=np.intp), counts)
    chain = _Chain(categories, counts.size, prior, rng)
    kept: list[tuple[FloatArray, FloatArray, FloatArray]] = []
    for iteration in range(1, n_iterations + 1):
        chain.sweep()
        if iteration > n_burn_in and (iteration - n_burn_in) % thinning == 0:
            kept.append((chain.weights, chain.means, chain.precisions))
    return _Draws(*(np.array(values) for values in zip(*kept, strict=True)))


@dataclass(frozen=True, eq=False)
class LatentEquatingResult:
    r"""Result of equating with the latent model of Varas, González & Quintana (2020).

    Attributes
    ----------
    scores : numpy.ndarray
        The possible scores of form X.
    equated : numpy.ndarray
        For every score, the score of form Y whose interval holds most of the draws of the
        latent equated score (equation 19 of the article; ties go to the lower score).
    see : numpy.ndarray
        The standard errors of equating in units of the scores of form Y: ``latent_see`` times
        the increment of the scores over the width :math:`20 / (C + 1)` of a category. Not in
        the article.
    latent_scores : numpy.ndarray
        The positions :math:`\delta^*_h` of the scores on the latent scale.
    latent_equated : numpy.ndarray
        The means of the draws of :math:`\varphi(\delta^*_h)` (latent scale). ``equated`` is
        not this value on the score scale: it is the category that holds most of the draws.
    latent_see : numpy.ndarray
        The standard deviations of the draws (latent scale): the standard error of equating of
        the article.
    latent_lower, latent_upper : numpy.ndarray
        The ends of the highest posterior density interval of :math:`\varphi(\delta^*_h)`
        (latent scale).
    r_hat, effective_sample_size : numpy.ndarray
        The convergence diagnostics of :math:`\varphi(\delta^*_h)`. Not in the article.
    draws : numpy.ndarray of shape (n_chains, n_draws, n_scores)
        The draws of :math:`\varphi(\delta^*_h)`.
    x_probabilities, y_probabilities : numpy.ndarray of shape (n_scores,)
        Posterior means of the probabilities of the scores under the model.
    x, y : ScoreDistribution
        The two samples.
    prior : LatentPrior
        The hyperparameters.
    position : {"midpoint", "left"}
        Where a score of form X was placed in its interval.
    credible_level : float
        Probability content of the highest posterior density interval.
    n_iterations, n_burn_in, thinning, n_chains : int
        Settings of the sampler.

    Notes
    -----
    There is no ``transform()``: the model is defined for the possible scores (ordered
    categories), and the article gives a value between two scores no position on the latent
    scale. A name without a prefix is in units of the scores, as in the other results; the
    quantities on the latent scale have the prefix ``latent_``. There is no interval in units of
    the scores.
    """

    scores: FloatArray
    equated: FloatArray
    see: FloatArray = field(repr=False)
    latent_scores: FloatArray = field(repr=False)
    latent_equated: FloatArray = field(repr=False)
    latent_see: FloatArray = field(repr=False)
    latent_lower: FloatArray = field(repr=False)
    latent_upper: FloatArray = field(repr=False)
    r_hat: FloatArray = field(repr=False)
    effective_sample_size: FloatArray = field(repr=False)
    draws: FloatArray = field(repr=False)
    x_probabilities: FloatArray = field(repr=False)
    y_probabilities: FloatArray = field(repr=False)
    x: ScoreDistribution
    y: ScoreDistribution
    prior: LatentPrior
    position: Literal["midpoint", "left"]
    credible_level: float
    n_iterations: int
    n_burn_in: int
    thinning: int
    n_chains: int

    @property
    def table(self) -> pd.DataFrame:
        """One row per score of form X.

        Columns ``score``, ``equated``, ``see``, ``latent_score``, ``latent_equated``,
        ``latent_see``, ``latent_lower``, ``latent_upper``, ``r_hat`` and
        ``effective_sample_size``.
        """
        return pd.DataFrame(
            {
                "score": self.scores,
                "equated": self.equated,
                "see": self.see,
                "latent_score": self.latent_scores,
                "latent_equated": self.latent_equated,
                "latent_see": self.latent_see,
                "latent_lower": self.latent_lower,
                "latent_upper": self.latent_upper,
                "r_hat": self.r_hat,
                "effective_sample_size": self.effective_sample_size,
            }
        )

    def __repr__(self) -> str:
        """Summarise the result."""
        return (
            f"LatentEquatingResult(n_scores={self.scores.size}, position={self.position!r}, "
            f"n_chains={self.n_chains}, n_draws={self.draws.shape[1]} per chain, "
            f"max_r_hat={np.nanmax(self.r_hat):.3f})"
        )


def _category_probabilities(draws: _Draws) -> FloatArray:
    inner = _thresholds(draws.weights.shape[1])[1:-1]
    values = np.broadcast_to(inner, (draws.weights.shape[0], inner.size))
    cumulative = _mixture_cdf(values, draws.weights, draws.means, draws.precisions)
    edges = np.concatenate(
        [np.zeros((cumulative.shape[0], 1)), cumulative, np.ones((cumulative.shape[0], 1))],
        axis=1,
    )
    result: FloatArray = np.mean(np.diff(edges, axis=1), axis=0)
    return result


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise SpecificationError(f"{name} must be a positive integer.")
    return int(value)


def latent_equate(
    x: ScoreDistribution,
    y: ScoreDistribution,
    *,
    rng: np.random.Generator | int,
    prior: LatentPrior | None = None,
    position: Literal["midpoint", "left"] = "midpoint",
    n_iterations: int = 6000,
    n_burn_in: int = 3000,
    thinning: int = 5,
    n_chains: int = 3,
    credible_level: float = 0.95,
) -> LatentEquatingResult:
    r"""Equate form X to form Y with a Bayesian nonparametric latent model (equivalent groups).

    The model of Varas, González & Quintana (2020). A score with categories
    :math:`\delta_0 < \dots < \delta_C` is an interval of a continuous latent variable,
    :math:`X = \delta_h \iff Z \in (\gamma_h, \gamma_{h+1}]`, with fixed thresholds
    :math:`\gamma_k = -10 + 20 k / (C + 1)` (the two outer ones are :math:`\mp\infty` in the
    likelihood). :math:`Z` has a truncated Dirichlet process mixture of normals with
    :math:`N = C + 1` components,

    .. math::

        F_Z(z) = \sum_{k=1}^{N} p_k\, \Phi\bigl((z - \mu_k) \sqrt{s_k}\bigr), \qquad
        p_k = V_k \prod_{l < k} (1 - V_l), \quad V_l \sim \mathrm{Beta}(1, M),\ V_N = 1,

    with the priors of :class:`LatentPrior`. Each form is fitted separately with the blocked
    Gibbs sampler of appendix G of the article (after Ishwaran & James, 2001). For draw
    :math:`t`,

    .. math::

        \varphi^{(t)}(z) = F_{Z_Y}^{-1(t)}\bigl(F_{Z_X}^{(t)}(z)\bigr),

    evaluated at the position :math:`\delta^*_h` of every score of form X on the latent scale.
    The discrete equated score is the score of form Y whose interval holds most of the values
    :math:`\varphi^{(t)}(\delta^*_h)` (equation 19), and the standard error of equating is
    their standard deviation.

    Parameters
    ----------
    x, y : ScoreDistribution
        Score distributions of the two groups, with integer frequencies and the same number of
        possible scores.
    rng : numpy.random.Generator or int
        Random number generator or seed. The same seed gives the same result.
    prior : LatentPrior, optional
        Hyperparameters; the values of the article by default.
    position : {"midpoint", "left"}, default "midpoint"
        Where a score of form X is placed in its interval of the latent scale: the midpoint
        :math:`(\gamma_h + \gamma_{h+1}) / 2`, or the left end :math:`\gamma_h`, which is the
        formula printed in the article.
    n_iterations : int, default 6000
        Iterations of each chain, the burn-in included.
    n_burn_in : int, default 3000
        Iterations discarded at the start of each chain.
    thinning : int, default 5
        Every ``thinning``-th iteration after the burn-in is kept.
    n_chains : int, default 3
        Number of chains per form; chain :math:`c` of form X is paired with chain :math:`c` of
        form Y.
    credible_level : float, default 0.95
        Probability content of the highest posterior density interval.

    Returns
    -------
    LatentEquatingResult
        The equated scores, their standard errors and the convergence diagnostics.

    Raises
    ------
    SpecificationError
        If the forms have different numbers of possible scores (the article does not treat
        that case), a frequency is not an integer, or an argument is out of range.

    Warns
    -----
    ConvergenceWarning
        If the potential scale reduction factor of :math:`\varphi(\delta^*_h)` exceeds 1.1 at
        some score.

    Notes
    -----
    Three formulas of the sampler differ from the ones printed in appendix G, which are not
    the conditional distributions of the model: the variance of :math:`\mu_l`, the update of
    :math:`s_l`, and the rate of :math:`M` (see ``_mean_parameters``, ``_precision_parameters``
    and ``_mass_parameters``). The article reports 60,000 iterations, a burn-in of 30,000 and
    thinning of 25 for its simulation; the defaults here are smaller, and ``r_hat`` and
    ``effective_sample_size`` show whether they are enough. With ``position="left"`` and
    equal distributions the latent equated score lies on the border between two scores of
    form Y. The equated scores need not increase with the score.

    References
    ----------
    Varas, I. M., González, J., & Quintana, F. A. (2020). A Bayesian nonparametric latent
    approach for score distributions in test equating. *Journal of Educational and Behavioral
    Statistics, 45*(6), 639-666.

    Ishwaran, H., & James, L. F. (2001). Gibbs sampling methods for stick-breaking priors.
    *Journal of the American Statistical Association, 96*(453), 161-173.

    Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A., & Rubin, D. B. (2013).
    *Bayesian data analysis* (3rd ed.). CRC Press.
    """
    for name, distribution in (("x", x), ("y", y)):
        if not isinstance(distribution, ScoreDistribution):
            raise SpecificationError(f"{name} must be a ScoreDistribution.")
        frequencies = distribution.frequencies
        if not np.allclose(frequencies, np.rint(frequencies), rtol=0, atol=1e-9):
            raise SpecificationError(f"The frequencies of {name} must be integers.")
    if x.n_scores != y.n_scores:
        raise SpecificationError(
            "x and y must have the same number of possible scores "
            f"({x.n_scores} and {y.n_scores} given)."
        )
    if x.n_scores < 2:
        raise SpecificationError("At least two possible scores are needed.")
    if prior is None:
        prior = LatentPrior()
    elif not isinstance(prior, LatentPrior):
        raise SpecificationError("prior must be a LatentPrior.")
    if position not in ("midpoint", "left"):
        raise SpecificationError('position must be "midpoint" or "left".')
    n_iterations = _positive_integer(n_iterations, "n_iterations")
    thinning = _positive_integer(thinning, "thinning")
    n_chains = _positive_integer(n_chains, "n_chains")
    if isinstance(n_burn_in, bool) or not isinstance(n_burn_in, (int, np.integer)) or n_burn_in < 0:
        raise SpecificationError("n_burn_in must be a non-negative integer.")
    n_draws = (n_iterations - int(n_burn_in)) // thinning
    if n_draws < 4:
        raise SpecificationError(
            "n_iterations, n_burn_in and thinning must leave at least 4 draws per chain."
        )
    if not (_is_number(credible_level) and 0 < credible_level < 1):
        raise SpecificationError("credible_level must be in (0, 1).")
    if not isinstance(rng, np.random.Generator) and (
        isinstance(rng, bool) or not isinstance(rng, (int, np.integer)) or rng < 0
    ):
        raise SpecificationError(
            "rng must be a numpy.random.Generator or a non-negative integer seed."
        )
    generator = _as_generator(rng)

    n_scores = x.n_scores
    thresholds = _thresholds(n_scores)
    latent_scores = (
        (thresholds[:-1] + thresholds[1:]) / 2 if position == "midpoint" else thresholds[:-1]
    )
    chains: list[FloatArray] = []
    x_probabilities = np.zeros(n_scores)
    y_probabilities = np.zeros(n_scores)
    for _ in range(n_chains):
        draws_x = _sample(x, prior, generator, n_iterations, int(n_burn_in), thinning)
        draws_y = _sample(y, prior, generator, n_iterations, int(n_burn_in), thinning)
        points = np.broadcast_to(latent_scores, (n_draws, n_scores))
        mixture_x = (draws_x.weights, draws_x.means, draws_x.precisions)
        chains.append(
            _mixture_quantile(
                _mixture_cdf(points, *mixture_x),
                _mixture_cdf(points, *mixture_x, upper=True),
                draws_y.weights,
                draws_y.means,
                draws_y.precisions,
            )
        )
        x_probabilities += _category_probabilities(draws_x) / n_chains
        y_probabilities += _category_probabilities(draws_y) / n_chains
    draws = np.array(chains)
    pooled = draws.reshape(-1, n_scores)

    # Equation 19: the interval of form Y that holds most of the draws; ties to the lower one.
    inner = thresholds[1:-1]
    equated = np.array(
        [
            y.scores[
                np.argmax(np.bincount(np.searchsorted(inner, pooled[:, h]), minlength=n_scores))
            ]
            for h in range(n_scores)
        ]
    )
    see = np.std(pooled, axis=0, ddof=1)
    lower, upper = _highest_density_interval(pooled, float(credible_level))
    r_hat = _split_r_hat(draws)
    if np.any(r_hat > _R_HAT_LIMIT):
        warnings.warn(
            f"The potential scale reduction factor is above {_R_HAT_LIMIT} at "
            f"{int(np.sum(r_hat > _R_HAT_LIMIT))} score(s) (largest: {np.nanmax(r_hat):.2f}); "
            "increase n_iterations.",
            ConvergenceWarning,
            stacklevel=2,
        )
    return LatentEquatingResult(
        scores=_freeze(x.scores.copy()),
        equated=_freeze(equated.astype(np.float64)),
        see=_freeze(see * y.increment / ((_UPPER - _LOWER) / n_scores)),
        latent_scores=_freeze(np.array(latent_scores, dtype=np.float64)),
        latent_equated=_freeze(np.mean(pooled, axis=0)),
        latent_see=_freeze(see),
        latent_lower=_freeze(lower),
        latent_upper=_freeze(upper),
        r_hat=_freeze(r_hat),
        effective_sample_size=_freeze(_effective_sample_size(draws)),
        draws=_freeze(draws),
        x_probabilities=_freeze(x_probabilities),
        y_probabilities=_freeze(y_probabilities),
        x=x,
        y=y,
        prior=prior,
        position=position,
        credible_level=float(credible_level),
        n_iterations=n_iterations,
        n_burn_in=int(n_burn_in),
        thinning=thinning,
        n_chains=n_chains,
    )
