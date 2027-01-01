"""Presmoothing with the four-parameter beta binomial strong true-score model (Hanson, 1991)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import eigh_tridiagonal
from scipy.special import roots_jacobi
from scipy.stats import binom

from flexpyequate.distributions import FloatArray, ScoreDistribution
from flexpyequate.errors import SpecificationError

__all__ = ["BetaBinomialResult", "presmooth_beta_binomial"]

# Values of the lower limit tried when three moments are fitted: a first grid, then finer grids
# between the neighbours of the best value.
_GRID_SIZE = 1001
_REFINED_GRID_SIZE = 201
_REFINEMENTS = 4
# Fitted probabilities above minus this value are rounding error and are set to zero.
_NEGATIVE_TOLERANCE = 1e-12


@dataclass(frozen=True, eq=False)
class BetaBinomialResult:
    r"""A fitted four-parameter beta binomial model for a number-correct score distribution.

    Attributes
    ----------
    distribution : ScoreDistribution
        The presmoothed distribution: the fitted frequencies on the same possible scores. Its
        total equals the observed total.
    observed : ScoreDistribution
        The distribution that was smoothed.
    n_items : int
        Number of items :math:`K`, the highest possible score.
    alpha, beta : float
        Shape parameters of the true-score distribution.
    lower, upper : float
        Lower and upper limit of the proportion-correct true score, :math:`0 \le l < u \le 1`.
    lord_k : float
        Lord's :math:`k` of the conditional distribution; 0 is the binomial.
    n_moments_fitted : int
        4 if the fitted distribution has the first four moments of the observed one; 3 if the
        four-moment solution does not exist or is not valid, and the lower limit was chosen to
        bring the kurtosis of the true score as close as possible to its estimate. Where the
        four-moment solution has its lower limit exactly at 0 or its upper limit exactly at 1,
        rounding decides between 4 and 3; the fitted distribution is the same in both cases.
    true_score_moments : pandas.Series
        ``mean``, ``variance``, ``skewness`` and ``kurtosis`` of the proportion-correct true
        score, estimated from the observed moments (not those of the fitted true-score
        distribution, which differ in the kurtosis when ``n_moments_fitted`` is 3).
    """

    distribution: ScoreDistribution
    observed: ScoreDistribution
    n_items: int
    alpha: float
    beta: float
    lower: float
    upper: float
    lord_k: float
    n_moments_fitted: int
    true_score_moments: pd.Series

    @property
    def fit_statistics(self) -> pd.Series:
        r"""Statistics of the distance between the observed and the fitted frequencies.

        With observed frequencies :math:`n_j` and fitted frequencies :math:`m_j`:

        .. math::

            G^2 &= 2 \sum_j n_j \log(n_j / m_j) \\
            \chi^2_{\mathrm{Pearson}} &= \sum_j (n_j - m_j)^2 / m_j \\
            \chi^2_{\mathrm{FT}} &= \sum_j \bigl(\sqrt{n_j} + \sqrt{n_j + 1}
                                    - \sqrt{4 m_j + 1}\bigr)^2

        The model is fitted by the method of moments, not by maximum likelihood, so no degrees
        of freedom and no information criteria are given. A fitted frequency of zero (possible
        only with ``lord_k > 0``) makes ``likelihood_ratio`` or ``pearson`` infinite.

        Returns
        -------
        pandas.Series
            ``likelihood_ratio``, ``pearson`` and ``freeman_tukey``.
        """
        observed = self.observed.frequencies
        fitted = self.distribution.frequencies
        positive = observed > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            likelihood_ratio = 2.0 * float(
                np.sum(observed[positive] * np.log(observed[positive] / fitted[positive]))
            )
            differs = observed != fitted
            pearson = float(np.sum((observed[differs] - fitted[differs]) ** 2 / fitted[differs]))
        freeman_tukey = float(
            np.sum((np.sqrt(observed) + np.sqrt(observed + 1) - np.sqrt(4 * fitted + 1)) ** 2)
        )
        return pd.Series(
            {
                "likelihood_ratio": likelihood_ratio,
                "pearson": pearson,
                "freeman_tukey": freeman_tukey,
            }
        )

    def __repr__(self) -> str:
        """Summarise the fitted model."""
        return (
            f"BetaBinomialResult(n_items={self.n_items}, alpha={self.alpha:.4g}, "
            f"beta={self.beta:.4g}, lower={self.lower:.4g}, upper={self.upper:.4g}, "
            f"lord_k={self.lord_k:.4g}, n_moments_fitted={self.n_moments_fitted})"
        )


def _lord_k(mean: float, variance: float, n_items: int, reliability: float) -> float:
    """Lord's k from a reliability (Hanson, 1991, eq. 6)."""
    true_variance = variance * reliability
    binomial = mean * (n_items - mean)
    denominator = 2.0 * (binomial - true_variance)
    if not denominator > 0:
        raise SpecificationError(
            "Lord's k cannot be computed from this reliability: the true-score variance it "
            "implies is not below mean * (n_items - mean)."
        )
    return n_items * ((n_items - 1) * true_variance - n_items * variance + binomial) / denominator


# A true-score variance up to this multiple of the mean is rounding error of the moments.
_VARIANCE_RTOL = 1e-13


def _true_score_moments(probabilities: FloatArray, n_items: int, lord_k: float) -> FloatArray:
    """Moments about zero of the proportion-correct true score (Hanson, 1991, eqs. 7-8)."""
    scores = np.arange(n_items + 1, dtype=np.float64)
    moments = np.empty(4)
    product = scores.copy()
    moments[0] = probabilities @ product / n_items
    descending = 1.0
    for order in range(2, 5):
        product = product * (scores - (order - 1))
        if order > 2:
            descending *= n_items - order + 1
        pairs = lord_k * order * (order - 1)
        moments[order - 1] = (probabilities @ product / descending + pairs * moments[order - 2]) / (
            n_items * (n_items - 1) + pairs
        )
    return moments


def _standardised(moments: FloatArray) -> tuple[float, float, float, float]:
    """Mean, variance, skewness and kurtosis from the moments about zero."""
    first, second, third, fourth = (float(value) for value in moments)
    variance = second - first**2
    if not variance > _VARIANCE_RTOL * first:
        raise SpecificationError(
            "The estimated true-score variance is not positive: the observed variance does not "
            "exceed the error variance of the model."
        )
    third_central = third - 3 * first * second + 2 * first**3
    fourth_central = fourth - 4 * first * third + 6 * first**2 * second - 3 * first**4
    return first, variance, third_central / variance**1.5, fourth_central / variance**2


def _beta_kurtosis(alpha: float, beta: float) -> float:
    """Kurtosis of a beta distribution (Hanson, 1991, eq. 9)."""
    total = alpha + beta
    return (
        3.0
        * (total + 1)
        * (2 * total**2 + alpha * beta * (total - 6))
        / (alpha * beta * (total + 2) * (total + 3))
    )


def _is_valid(alpha: float, beta: float, lower: float, upper: float) -> bool:
    values = (alpha, beta, lower, upper)
    return bool(
        all(np.isfinite(value) for value in values)
        and alpha > 0
        and beta > 0
        and 0 <= lower < upper <= 1
    )


def _four_moments(
    mean: float, variance: float, skewness: float, kurtosis: float
) -> tuple[float, float, float, float] | None:
    """Solution that fits four moments (Hanson, 1991, eqs. 10-13), or None if there is none."""
    with np.errstate(divide="ignore", invalid="ignore"):
        numerator = np.float64(6.0) * (kurtosis - skewness**2 - 1)
        total = numerator / (6 + 3 * skewness**2 - 2 * kurtosis)
        # Equal to 1 - 24 (r + 1) / [(r + 2)(r + 3) kurtosis - 3 (r - 6)(r + 1)] of equation 13,
        # without the cancellation at zero skewness (DESIGN, section 4.14).
        weighted = (total + 2) ** 2 * skewness**2
        inside = weighted / (16 * (total + 1) + weighted)
        if not (np.isfinite(inside) and inside >= 0):
            return None
        larger = float(total / 2 * (1 + np.sqrt(inside)))
        smaller = float(total / 2 * (1 - np.sqrt(inside)))
        alpha, beta = (smaller, larger) if skewness > 0 else (larger, smaller)
        if not (alpha > 0 and beta > 0):
            return None
        scale = float(np.sqrt(variance * (alpha + beta + 1) / (alpha * beta)))
    solution = (alpha, beta, mean - alpha * scale, mean + beta * scale)
    return solution if _is_valid(*solution) else None


def _other_limit(limit: float, moments: FloatArray) -> float:
    """Upper limit for a lower limit, or the reverse (Hanson, 1991, eqs. 21 and 24)."""
    first, second, third = (float(value) for value in moments[:3])
    numerator = (
        limit * (first**2 * second - 2 * second**2 + first * third)
        + first * second**2
        - 2 * first**2 * third
        + second * third
    )
    denominator = (
        limit * (2 * first**3 - 3 * first * second + third)
        + 2 * second**2
        - first**2 * second
        - first * third
    )
    return numerator / denominator if denominator != 0 else float("nan")


def _shapes(lower: float, upper: float, moments: FloatArray) -> tuple[float, float]:
    """Shape parameters for given limits (Hanson, 1991, eq. 23)."""
    width = upper - lower
    if not (np.isfinite(width) and width > 0):
        return float("nan"), float("nan")
    first = (float(moments[0]) - lower) / width
    second = (float(moments[1]) - 2 * lower * float(moments[0]) + lower**2) / width**2
    spread = second - first**2
    if spread == 0:
        return float("nan"), float("nan")
    return first * (first - second) / spread, (1 - first) * (first - second) / spread


def _three_moments(moments: FloatArray, kurtosis: float) -> tuple[float, float, float, float]:
    """Solution that fits three moments, with the kurtosis as close as possible (eqs. 14-24)."""

    def for_lower(lower: float) -> tuple[float, tuple[float, float, float, float]]:
        upper = _other_limit(lower, moments)
        alpha, beta = _shapes(lower, upper, moments)
        if not _is_valid(alpha, beta, lower, upper):
            return float("inf"), (alpha, beta, lower, upper)
        return (_beta_kurtosis(alpha, beta) - kurtosis) ** 2, (alpha, beta, lower, upper)

    candidates: list[tuple[float, tuple[float, float, float, float]]] = []
    left, right = 0.0, float(moments[0])
    grid = np.linspace(left, right, _GRID_SIZE, endpoint=False)
    for _ in range(1 + _REFINEMENTS):
        distances = np.array([for_lower(float(lower))[0] for lower in grid])
        if not np.any(np.isfinite(distances)):
            break
        best = int(np.argmin(distances))
        candidates.append(for_lower(float(grid[best])))
        left = float(grid[max(best - 1, 0)])
        right = float(grid[best + 1]) if best + 1 < grid.size else right
        grid = np.linspace(left, right, _REFINED_GRID_SIZE)
    candidates.append(for_lower(0.0))
    lower_at_one = _other_limit(1.0, moments)
    alpha, beta = _shapes(lower_at_one, 1.0, moments)
    if _is_valid(alpha, beta, lower_at_one, 1.0):
        candidates.append(
            ((_beta_kurtosis(alpha, beta) - kurtosis) ** 2, (alpha, beta, lower_at_one, 1.0))
        )
    distance, solution = min(candidates, key=lambda candidate: candidate[0])
    if not np.isfinite(distance):
        raise SpecificationError(
            "The four-parameter beta binomial model has no valid method-of-moments solution "
            "for this distribution."
        )
    return solution


def _beta_quadrature(alpha: float, beta: float, n_nodes: int) -> tuple[FloatArray, FloatArray]:
    """Gauss-Jacobi nodes on (0, 1) and weights that sum to 1, for a beta distribution.

    ``roots_jacobi`` scales the weights by the integral of the weight function, which overflows
    when ``alpha + beta`` exceeds about 1000. The scale is not needed here, so the nodes and
    weights then come from the recurrence coefficients (Golub & Welsch, 1969).
    """
    a, b = beta - 1, alpha - 1
    total = a + b
    if total < 1000:
        nodes, weights = roots_jacobi(n_nodes, a, b)
        return (nodes + 1) / 2, weights / weights.sum()
    order = np.arange(n_nodes, dtype=np.float64)
    diagonal = (b - a) * (total / (2 * order + total)) / (2 * order + total + 2)
    k = order[1:]
    square = (
        (4 * k * (k + a) * (k + b) * (k + total))
        / (2 * k + total) ** 2
        / ((2 * k + total + 1) * (2 * k + total - 1))
    )
    nodes, vectors = eigh_tridiagonal(diagonal, np.sqrt(square))
    return (nodes + 1) / 2, vectors[0] ** 2


def _fitted_probabilities(
    alpha: float, beta: float, lower: float, upper: float, n_items: int, lord_k: float
) -> FloatArray:
    """Observed-score probabilities of the model (Hanson, 1991, eqs. 1-3) by exact quadrature."""
    nodes, weights = _beta_quadrature(alpha, beta, n_items // 2 + 1)
    true_scores = lower + (upper - lower) * nodes
    scores = np.arange(n_items + 1)[:, None]
    conditional = binom.pmf(scores, n_items, true_scores)
    if lord_k != 0:
        shorter = binom.pmf(np.arange(-2, n_items + 1)[:, None], n_items - 2, true_scores)
        conditional = conditional - lord_k * true_scores * (1 - true_scores) * (
            shorter[2:] - 2 * shorter[1:-1] + shorter[:-2]
        )
    fitted: FloatArray = conditional @ weights
    return fitted


def presmooth_beta_binomial(
    distribution: ScoreDistribution,
    *,
    lord_k: float = 0.0,
    reliability: float | None = None,
) -> BetaBinomialResult:
    r"""Presmooth a number-correct score distribution with the four-parameter beta binomial model.

    The model (Lord, 1965; Hanson, 1991, eqs. 1-3) for a score on :math:`K` dichotomous items is

    .. math::

        \Pr(X = i) = \int_l^u \Pr(X = i \mid \tau, k)\,
        \frac{(\tau - l)^{\alpha - 1} (u - \tau)^{\beta - 1}}
        {(u - l)^{\alpha + \beta - 1} B(\alpha, \beta)}\, d\tau,

    .. math::

        \Pr(X = i \mid \tau, k) = p(i \mid K, \tau) - k \tau (1 - \tau)
        \bigl[p(i \mid K - 2, \tau) - 2 p(i - 1 \mid K - 2, \tau) + p(i - 2 \mid K - 2, \tau)\bigr],

    where :math:`\tau` is the proportion-correct true score and :math:`p(\cdot \mid n, \tau)` the
    binomial probability function. With :math:`k = 0` the conditional distribution is binomial.

    The parameters are estimated by the method of moments (Hanson, 1991). The moments about zero
    of :math:`\tau` follow from the factorial moments
    :math:`\mu_{[i]x} = E[X (X - 1) \cdots (X - i + 1)]` of the observed score (eqs. 7-8):

    .. math::

        \mu'_{1\tau} = \frac{\mu_{[1]x}}{K}, \qquad
        \mu'_{i\tau} = \frac{\mu_{[i]x} / (K - 2)^{[i - 2]} + k\, i (i - 1) \mu'_{(i - 1)\tau}}
        {K (K - 1) + k\, i (i - 1)},

    with :math:`j^{[l]} = j (j - 1) \cdots (j - l + 1)`. From their variance :math:`\mu_{2\tau}`,
    skewness :math:`\gamma_3` and kurtosis :math:`\gamma_4` (eqs. 10-13):

    .. math::

        r = \frac{6 (\gamma_4 - \gamma_3^2 - 1)}{6 + 3 \gamma_3^2 - 2 \gamma_4}, \qquad
        \{\alpha, \beta\} = \frac{r}{2} \Bigl(1 \pm
        \sqrt{1 - \frac{24 (r + 1)}{(r + 2)(r + 3) \gamma_4 - 3 (r - 6)(r + 1)}}\Bigr),

    .. math::

        l = \mu'_{1\tau} - \alpha \sqrt{\frac{\mu_{2\tau} (\alpha + \beta + 1)}{\alpha \beta}},
        \qquad
        u = \mu'_{1\tau} + \beta \sqrt{\frac{\mu_{2\tau} (\alpha + \beta + 1)}{\alpha \beta}},

    the larger root being :math:`\beta` when :math:`\gamma_3 > 0`. The fitted distribution then
    has the mean, variance, skewness and kurtosis of the observed one. The expression under the
    square root is computed as :math:`(r + 2)^2 \gamma_3^2 / [16 (r + 1) + (r + 2)^2
    \gamma_3^2]`, the same function without the cancellation at :math:`\gamma_3 = 0`.

    If this solution does not exist or is not valid (:math:`l < 0`, :math:`u > 1`), three
    moments are fitted (eqs. 14-24): for a lower limit :math:`l`, the upper limit and the shape
    parameters follow from the first three moments, and :math:`l` is chosen so that the kurtosis
    of the fitted true-score distribution is as close as possible to :math:`\gamma_4`. The search
    covers the solution with :math:`l = 0`, the solution with :math:`u = 1` and 1001 equally
    spaced values of :math:`l`, refined around the best of them.

    Parameters
    ----------
    distribution : ScoreDistribution
        Distribution of a number-correct score. Its possible scores must be
        :math:`0, 1, \dots, K` with :math:`K \ge 4`.
    lord_k : float, default 0.0
        Lord's :math:`k`, not negative. 0 gives the binomial conditional distribution.
    reliability : float, optional
        Reliability :math:`\rho` of the score, in :math:`(0, 1]`; an alternative to ``lord_k``,
        which is then computed as (Hanson, 1991, eq. 6, with error variance
        :math:`\sigma_x^2 (1 - \rho)`)

        .. math::

            k = \frac{K \bigl[(K - 1) \rho \sigma_x^2 - K \sigma_x^2 + \mu_x (K - \mu_x)\bigr]}
            {2 \bigl[\mu_x (K - \mu_x) - \rho \sigma_x^2\bigr]} .

    Returns
    -------
    BetaBinomialResult
        The fitted model. Pass its ``distribution`` to :func:`flexpyequate.equate`.

    Raises
    ------
    SpecificationError
        If the possible scores are not :math:`0, \dots, K` with :math:`K \ge 4`; if both
        ``lord_k`` and ``reliability`` are given, or one of them is out of range; if the
        reliability implies a negative :math:`k`; if the estimated true-score variance is not
        positive; if no valid solution exists; or if a fitted probability is negative (possible
        only with :math:`k > 0`).

    Notes
    -----
    The observed-score probabilities are computed by Gauss-Jacobi quadrature, which is exact
    here because the integrand is a polynomial of degree :math:`K` times the beta density.
    The moments use the observed proportions (divisor :math:`N`).

    References
    ----------
    Hanson, B. A. (1991). *Method of moments estimates for the four-parameter beta compound
    binomial model and the calculation of classification consistency indexes* (ACT Research
    Report 91-5). American College Testing.

    Lord, F. M. (1965). A strong true-score theory, with applications. *Psychometrika, 30*(3),
    239-270.
    """
    if not isinstance(distribution, ScoreDistribution):
        raise SpecificationError(
            "presmooth_beta_binomial() takes a ScoreDistribution (one number-correct score)."
        )
    scores = distribution.scores
    n_items = scores.size - 1
    if n_items < 4 or not np.array_equal(scores, np.arange(n_items + 1)):
        raise SpecificationError(
            "The possible scores must be 0, 1, ..., K with K >= 4 (a number-correct score)."
        )
    if isinstance(lord_k, bool) or not isinstance(lord_k, (int, float, np.integer, np.floating)):
        raise SpecificationError("lord_k must be a number.")
    if not (np.isfinite(lord_k) and lord_k >= 0):
        raise SpecificationError("lord_k must be finite and not negative.")
    probabilities = distribution.probabilities
    if reliability is not None:
        if lord_k != 0:
            raise SpecificationError("Give lord_k or reliability, not both.")
        if isinstance(reliability, bool) or not isinstance(
            reliability, (int, float, np.integer, np.floating)
        ):
            raise SpecificationError("reliability must be a number.")
        if not 0 < reliability <= 1:
            raise SpecificationError("reliability must be in (0, 1].")
        lord_k = _lord_k(distribution.mean, distribution.variance(), n_items, float(reliability))
        if lord_k < 0:
            raise SpecificationError(
                f"This reliability gives a negative Lord's k ({lord_k:.6g}): it is below the "
                "reliability of the binomial error model (KR-21)."
            )
    lord_k = float(lord_k)

    moments = _true_score_moments(probabilities, n_items, lord_k)
    mean, variance, skewness, kurtosis = _standardised(moments)
    solution = _four_moments(mean, variance, skewness, kurtosis)
    n_moments_fitted = 4
    if solution is None:
        solution = _three_moments(moments, kurtosis)
        n_moments_fitted = 3
    alpha, beta, lower, upper = solution

    fitted = _fitted_probabilities(alpha, beta, lower, upper, n_items, lord_k)
    if np.any(fitted < -_NEGATIVE_TOLERANCE):
        raise SpecificationError(
            "The fitted model has negative probabilities (the two-term approximation with "
            f"lord_k={lord_k:.6g}); use a smaller lord_k."
        )
    fitted = np.clip(fitted, 0.0, None)
    fitted = fitted / fitted.sum() * distribution.n
    return BetaBinomialResult(
        distribution=ScoreDistribution(scores=scores, frequencies=fitted),
        observed=distribution,
        n_items=n_items,
        alpha=alpha,
        beta=beta,
        lower=lower,
        upper=upper,
        lord_k=lord_k,
        n_moments_fitted=n_moments_fitted,
        true_score_moments=pd.Series(
            {"mean": mean, "variance": variance, "skewness": skewness, "kurtosis": kurtosis}
        ),
    )
