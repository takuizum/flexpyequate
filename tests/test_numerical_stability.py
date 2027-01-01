"""Rounding and underflow: results where a naive computation loses its precision."""

import warnings
from fractions import Fraction

import numpy as np
import pytest
from numpy.typing import ArrayLike
from scipy.special import gammaln, roots_jacobi
from scipy.stats import betabinom, binom

from flexpyequate import (
    BivariateScoreDistribution,
    ScoreDistribution,
    equate,
    kernel_equate,
    presmooth,
    presmooth_beta_binomial,
    select_presmoothing,
)
from flexpyequate.beta_binomial import _beta_quadrature
from flexpyequate.distributions import _snap_to_flat_levels
from flexpyequate.errors import SpecificationError
from flexpyequate.kernel import Kernel

# --- equipercentile equating where a percentile rank falls on a flat stretch ---------------------


def _exact_equipercentile(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Kolen & Brennan (2014, ch. 2) in rational arithmetic, for integer scores from 0."""
    n_x, n_y = int(x.sum()), int(y.sum())
    cumulative = [Fraction(int(c), n_y) for c in np.cumsum(y)]
    extended = [Fraction(0), *cumulative]
    half = Fraction(1, 2)
    result = []
    for j in range(x.size):
        p = Fraction(2 * int(x[:j].sum()) + int(x[j]), 2 * n_x)
        above = [k for k, value in enumerate(cumulative) if value > p]
        below = [k for k, value in enumerate(extended) if value < p]
        upper = Fraction(y.size) - half
        if above:
            k = above[0]
            upper = k - half + (p - extended[k]) / (extended[k + 1] - extended[k])
        lower = -half
        if below:
            k = below[-1]
            lower = k - half + (p - extended[k]) / (extended[k + 1] - extended[k])
        result.append(float((upper + lower) / 2))
    return np.array(result)


def _distribution(frequencies: ArrayLike) -> ScoreDistribution:
    return ScoreDistribution(
        scores=np.arange(np.size(frequencies), dtype=np.float64),
        frequencies=np.asarray(frequencies, dtype=np.float64),
    )


def test_percentile_rank_on_a_flat_stretch() -> None:
    # P(3) = (1 + 2/2) / 3 = 2/3 = 8/12 = G(1) = G(2): the middle of the flat stretch is 2.
    result = equate(_distribution([0, 1, 0, 2]), _distribution([3, 5, 0, 4]))
    assert result.equated[3] == pytest.approx(2.0, abs=1e-12)


@pytest.mark.parametrize(("n", "n_scores"), [(30, 21), (100, 41), (300, 61), (2000, 41)])
def test_equipercentile_equals_rational_arithmetic(n: int, n_scores: int) -> None:
    rng = np.random.default_rng(20270101)
    for _ in range(100):
        samples = [
            np.bincount(
                np.clip(np.rint(rng.normal(n_scores * m, n_scores / 6, n)), 0, n_scores - 1).astype(
                    int
                ),
                minlength=n_scores,
            )
            for m in (0.5, 0.55)
        ]
        equated = equate(_distribution(samples[0]), _distribution(samples[1])).equated
        np.testing.assert_allclose(equated, _exact_equipercentile(*samples), atol=1e-9)


def test_standard_errors_do_not_depend_on_rounding_at_a_flat_stretch() -> None:
    # Multiplying both samples by 3 leaves every proportion unchanged but rounds it differently.
    x, y = np.array([0, 1, 0, 2]), np.array([3, 5, 0, 4])
    one, three = (
        equate(_distribution(k * x), _distribution(k * y), standard_error="analytic").see
        for k in (1, 3)
    )
    assert one is not None and three is not None
    np.testing.assert_allclose(one, np.sqrt(3) * three, rtol=1e-9)


def test_proportions_next_to_a_flat_stretch_are_kept() -> None:
    cumulative = np.array([1e-20, 0.25, 0.25, 1 - 1e-13, 1 - 1e-15, 1.0, 1.0])
    near = np.array([0.0, 3e-21, 0.1, 0.25 - 1e-10, 0.25 + 1e-10, 1 - 5e-14, np.nan])
    np.testing.assert_array_equal(_snap_to_flat_levels(near, cumulative), near)
    rounded = np.array([np.nextafter(0.25, 0), 0.25, np.nextafter(0.25, 1)])
    np.testing.assert_array_equal(_snap_to_flat_levels(rounded, cumulative), 0.25)


# --- kernel equating in the upper tail ----------------------------------------------------------


def _normal_frequencies(mean: float, sd: float, n_scores: int = 101) -> np.ndarray:
    return 500 * _normal_weights(mean, sd, n_scores)


def _normal_weights(mean: float, sd: float, n_scores: int) -> np.ndarray:
    weights = np.exp(-0.5 * ((np.arange(n_scores) - mean) / sd) ** 2)
    return np.asarray(weights / weights.sum())


@pytest.mark.parametrize("kernel", ["gaussian", "logistic"])
@pytest.mark.parametrize("linear", [False, True])
def test_upper_tail_mirrors_the_lower_tail(kernel: Kernel, linear: bool) -> None:
    x = presmooth(_distribution(_normal_frequencies(25, 7)), degree=2)
    y = presmooth(_distribution(_normal_frequencies(27, 6)), degree=2)
    mirrored = [
        presmooth(_distribution(_normal_frequencies(mean, sd)[::-1]), degree=2)
        for mean, sd in ((25, 7), (27, 6))
    ]
    upper = kernel_equate(x, y, kernel=kernel, linear=linear)
    lower = kernel_equate(*mirrored, kernel=kernel, linear=linear)
    np.testing.assert_allclose(upper.equated, 100 - lower.equated[::-1], atol=1e-5)
    # Scores of probability 1e-25 enter with the few digits the C-matrix (a QR) has there, in
    # both tails alike.
    np.testing.assert_allclose(upper.see, lower.see[::-1], rtol=0.03)
    np.testing.assert_allclose(upper.see[:80], lower.see[::-1][:80], rtol=1e-6)


def test_linear_kernel_equating_is_linear_in_the_upper_tail() -> None:
    x, y = (_distribution(_normal_frequencies(m, s)) for m, s in ((25, 7), (27, 6)))
    kernel = kernel_equate(x, y, linear=True)
    np.testing.assert_allclose(kernel.equated, equate(x, y, method="linear").equated, atol=0.05)


def test_chained_upper_tail_mirrors_the_lower_tail() -> None:
    scores, anchor = np.arange(61.0), np.arange(21.0)
    z = np.exp(-0.5 * ((scores[:, None] - 15) / 4) ** 2) * np.exp(
        -0.5 * ((anchor[None, :] - scores[:, None] / 3) / 2) ** 2
    )
    w = np.exp(-0.5 * ((scores[:, None] - 16) / 4.5) ** 2) * np.exp(
        -0.5 * ((anchor[None, :] - scores[:, None] / 3) / 2) ** 2
    )

    def joint(table: np.ndarray) -> BivariateScoreDistribution:
        return BivariateScoreDistribution(
            x_scores=scores, y_scores=anchor, frequencies=1000 * table / table.sum()
        )

    upper = kernel_equate(joint(z), joint(w), design="chained")
    lower = kernel_equate(joint(z[::-1, ::-1]), joint(w[::-1, ::-1]), design="chained")
    np.testing.assert_allclose(upper.equated, 60 - lower.equated[::-1], atol=1e-4)
    np.testing.assert_allclose(upper.transform(scores), upper.equated, atol=1e-9)


def test_kernel_transform_keeps_nan() -> None:
    x, y = (_distribution(_normal_frequencies(m, 7)) for m in (50, 52))
    result = kernel_equate(x, y)
    equated = result.transform([[np.nan, 50.0], [60.0, np.nan]])
    np.testing.assert_array_equal(np.isnan(equated), [[True, False], [False, True]])
    assert equated[0, 1] == pytest.approx(float(result.transform(50.0)), abs=1e-9)


# --- log-linear models with fitted frequencies that underflow -----------------------------------


def test_information_criteria_are_finite_when_fitted_frequencies_underflow() -> None:
    frequencies = np.array([0] * 50 + [1, 3, 5, 8, 14, 20, 25, 18, 9, 4, 2] + [0] * 40)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        models = [presmooth(_distribution(frequencies), degree=d) for d in range(1, 7)]
        for criterion in ("aic", "bic", "caic"):
            selection = select_presmoothing(models, criterion=criterion)
            values = selection.comparison[criterion].to_numpy()
            assert np.all(np.isfinite(values))
            assert selection.index == int(np.argmin(values))
    assert min(model.distribution.frequencies.min() for model in models) == 0
    observed = frequencies > 0
    for model in models:
        fitted = model.distribution.frequencies
        # 0 log m = 0 for the empty cells.
        expected = (
            frequencies[observed] @ np.log(fitted[observed])
            - fitted.sum()
            - gammaln(frequencies + 1).sum()
        )
        assert model.log_likelihood == pytest.approx(expected, rel=1e-10)


# --- four-parameter beta binomial model close to the binomial -----------------------------------


@pytest.mark.parametrize("n_items", [10, 20, 40, 100])
@pytest.mark.parametrize("p", [0.1, 0.3, 0.5, 0.6, 0.9])
def test_binomial_distribution_is_refused_in_spite_of_rounding(n_items: int, p: float) -> None:
    frequencies = binom.pmf(np.arange(n_items + 1), n_items, p) * 1000
    with pytest.raises(SpecificationError, match="variance is not positive"):
        presmooth_beta_binomial(_distribution(frequencies))


def test_beta_quadrature_for_large_parameters() -> None:
    nodes, weights = _beta_quadrature(450.0, 560.0, 21)  # from the recurrence coefficients
    reference_nodes, reference_weights = roots_jacobi(21, 559.0, 449.0)  # does not overflow yet
    np.testing.assert_allclose(nodes, (reference_nodes + 1) / 2, rtol=1e-12)
    np.testing.assert_allclose(weights, reference_weights / reference_weights.sum(), atol=1e-13)
    for alpha, beta in ((450.0, 7000.0), (1e6, 1e6), (1e11, 2e11)):
        nodes, weights = _beta_quadrature(alpha, beta, 21)
        mean = alpha / (alpha + beta)
        variance = mean * (1 - mean) / (alpha + beta + 1)
        assert weights.sum() == pytest.approx(1.0, abs=1e-12)
        assert weights @ nodes == pytest.approx(mean, rel=1e-10)
        assert weights @ (nodes - mean) ** 2 == pytest.approx(variance, rel=1e-2)


@pytest.mark.parametrize("shape", [300.0, 600.0, 1e4, 1e6])
def test_fit_close_to_the_binomial(shape: float) -> None:
    probabilities = betabinom.pmf(np.arange(41), 40, shape, 1.3 * shape)
    result = presmooth_beta_binomial(_distribution(1000 * probabilities))
    np.testing.assert_allclose(result.distribution.probabilities, probabilities, atol=1e-6)
