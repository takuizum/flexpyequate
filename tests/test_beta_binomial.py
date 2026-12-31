"""Theory tests of the four-parameter beta binomial model (DESIGN.md §7, case T10)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.special import beta as beta_function
from scipy.stats import beta as beta_distribution
from scipy.stats import betabinom, binom

import flexpyequate as fe
from flexpyequate import (
    BetaBinomialResult,
    BivariateScoreDistribution,
    ScoreDistribution,
    presmooth_beta_binomial,
)
from flexpyequate.beta_binomial import (
    _beta_kurtosis,
    _fitted_probabilities,
    _four_moments,
    _is_valid,
    _lord_k,
    _other_limit,
    _shapes,
    _standardised,
    _true_score_moments,
)
from flexpyequate.errors import SpecificationError

from ._reference import load_reference

CASES = load_reference("e12_beta_binomial")["cases"]


def _model(
    alpha: float, beta: float, lower: float, upper: float, n_items: int, lord_k: float = 0.0
) -> ScoreDistribution:
    probabilities = _fitted_probabilities(alpha, beta, lower, upper, n_items, lord_k)
    return ScoreDistribution.from_frequencies(
        scores=range(n_items + 1), frequencies=probabilities * 1e6
    )


def _moments(distribution: ScoreDistribution) -> list[float]:
    return [
        distribution.mean,
        distribution.variance(),
        distribution.skewness,
        distribution.kurtosis,
    ]


def _case(name: str) -> ScoreDistribution:
    case = CASES[name]
    return ScoreDistribution.from_frequencies(
        scores=range(case["n_items"] + 1), frequencies=case["frequencies"]
    )


# --- the fitted probabilities -----------------------------------------------------------------


def test_probabilities_equal_the_beta_binomial_for_limits_zero_and_one() -> None:
    fitted = _fitted_probabilities(0.9, 1.8, 0.0, 1.0, 40, 0.0)
    np.testing.assert_allclose(fitted, betabinom.pmf(np.arange(41), 40, 0.9, 1.8), atol=1e-14)


@pytest.mark.parametrize(
    ("alpha", "beta", "lower", "upper", "n_items", "lord_k"),
    [
        (3.0, 2.0, 0.25, 0.9, 30, 0.0),
        (0.9, 1.8, 0.1, 1.0, 40, 0.0),
        (4.5, 0.7, 0.0, 0.95, 40, 0.0),
        (3.0, 2.0, 0.25, 0.9, 30, 2.0),
        (2.2, 3.1, 0.15, 0.85, 61, 3.5),
    ],
)
def test_probabilities_equal_the_integral_of_equation_1(
    alpha: float, beta: float, lower: float, upper: float, n_items: int, lord_k: float
) -> None:
    def conditional(score: int, tau: float) -> float:
        value = binom.pmf(score, n_items, tau)
        if lord_k:
            value -= (
                lord_k
                * tau
                * (1 - tau)
                * (
                    binom.pmf(score, n_items - 2, tau)
                    - 2 * binom.pmf(score - 1, n_items - 2, tau)
                    + binom.pmf(score - 2, n_items - 2, tau)
                )
            )
        return float(value)

    constant = (upper - lower) ** (alpha + beta - 1) * beta_function(alpha, beta)
    integral = [
        quad(
            lambda tau, score=score: conditional(score, tau) / constant,
            lower,
            upper,
            weight="alg",
            wvar=(alpha - 1, beta - 1),
            epsabs=1e-15,
            epsrel=1e-13,
        )[0]
        for score in range(n_items + 1)
    ]
    fitted = _fitted_probabilities(alpha, beta, lower, upper, n_items, lord_k)
    np.testing.assert_allclose(fitted, integral, atol=1e-14)
    assert fitted.sum() == pytest.approx(1.0, abs=1e-13)


# --- equations 7 and 8 -------------------------------------------------------------------------


@pytest.mark.parametrize("lord_k", [0.0, 1.5, 3.0])
def test_true_score_moments_are_recovered_from_the_factorial_moments(lord_k: float) -> None:
    # Descending factorial moments in equation 8, also for k > 0.
    alpha, beta, lower, upper, n_items = 3.0, 2.0, 0.25, 0.9, 30
    probabilities = _fitted_probabilities(alpha, beta, lower, upper, n_items, lord_k)
    moments = _true_score_moments(probabilities, n_items, lord_k)
    true_score = beta_distribution(alpha, beta, loc=lower, scale=upper - lower)
    np.testing.assert_allclose(
        moments, [true_score.moment(order) for order in range(1, 5)], rtol=1e-11
    )
    mean, variance, skewness, kurtosis = _standardised(moments)
    expected = true_score.stats(moments="mvsk")
    assert mean == pytest.approx(float(expected[0]), rel=1e-12)
    assert variance == pytest.approx(float(expected[1]), rel=1e-10)
    assert skewness == pytest.approx(float(expected[2]), rel=1e-8)
    assert kurtosis == pytest.approx(float(expected[3]) + 3, rel=1e-8)
    assert _beta_kurtosis(alpha, beta) == pytest.approx(float(expected[3]) + 3, rel=1e-12)


# --- recovery of the parameters ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("alpha", "beta", "lower", "upper"),
    [(3.0, 2.0, 0.25, 0.9), (2.0, 4.0, 0.1, 0.8), (1.5, 1.2, 0.2, 0.95), (0.7, 5.0, 0.05, 0.6)],
)
def test_four_moment_solution_equals_the_printed_form(
    alpha: float, beta: float, lower: float, upper: float
) -> None:
    # Issue 17: the expression under the square root of equation 13 is computed in a form
    # without cancellation; here it is compared with the printed one.
    true_score = beta_distribution(alpha, beta, loc=lower, scale=upper - lower)
    mean, variance, skewness, excess = (float(value) for value in true_score.stats(moments="mvsk"))
    kurtosis = excess + 3
    total = 6 * (kurtosis - skewness**2 - 1) / (6 + 3 * skewness**2 - 2 * kurtosis)
    printed = 1 - 24 * (total + 1) / (
        (total + 2) * (total + 3) * kurtosis - 3 * (total - 6) * (total + 1)
    )
    solution = _four_moments(mean, variance, skewness, kurtosis)
    assert solution is not None
    assert ((solution[1] - solution[0]) / (solution[0] + solution[1])) ** 2 == pytest.approx(
        printed, rel=1e-9
    )
    np.testing.assert_allclose(solution, [alpha, beta, lower, upper], rtol=1e-9)


@pytest.mark.parametrize(
    ("shape", "lower", "upper", "n_items", "lord_k"),
    [
        (2.0, 0.3, 0.7, 20, 1.0),
        (2.0, 0.3, 0.7, 20, 0.0),
        (1.0, 0.1, 0.9, 30, 0.0),
        (5.0, 0.2, 0.8, 60, 2.0),
        (20.0, 0.1, 0.9, 30, 0.0),
    ],
)
def test_symmetric_distribution_is_fitted_with_four_moments_under_rounding(
    shape: float, lower: float, upper: float, n_items: int, lord_k: float
) -> None:
    # Issue 17: with zero skewness the expression under the square root is exactly 0 in theory,
    # and rounding made it negative on some machines, so that three moments were fitted. Noise of
    # a few units in the last place stands for the differences between machines.
    probabilities = _fitted_probabilities(shape, shape, lower, upper, n_items, lord_k)
    rng = np.random.default_rng(17)
    for _ in range(200):
        noisy = probabilities * (1 + rng.uniform(-1, 1, probabilities.size) * 1e-15)
        population = ScoreDistribution.from_frequencies(
            scores=range(n_items + 1), frequencies=noisy * 1e6
        )
        fit = presmooth_beta_binomial(population, lord_k=lord_k)
        assert fit.n_moments_fitted == 4
        np.testing.assert_allclose(
            fit.distribution.probabilities, population.probabilities, atol=1e-9
        )


def test_four_moment_solution_at_zero_skewness_is_symmetric() -> None:
    solution = _four_moments(0.5, 0.01, 0.0, 2.5)
    assert solution is not None
    alpha, beta, lower, upper = solution
    assert alpha == beta == pytest.approx(4.5)  # kurtosis 3 (r + 1) / (r + 3) with r = 9
    assert 0.5 - lower == pytest.approx(upper - 0.5)


@pytest.mark.parametrize(("lower", "upper"), [(0.0, 0.8), (0.2, 1.0), (0.0, 1.0)])
def test_fit_is_continuous_where_a_limit_is_at_its_border(lower: float, upper: float) -> None:
    # A limit exactly at 0 or 1 is at the border of the valid four-moment solutions: rounding
    # decides whether four or three moments are fitted, and the fitted distribution is the same.
    probabilities = _fitted_probabilities(2.0, 3.0, lower, upper, 30, 0.0)
    rng = np.random.default_rng(18)
    counts = set()
    for _ in range(50):
        noisy = probabilities * (1 + rng.uniform(-1, 1, probabilities.size) * 1e-15)
        population = ScoreDistribution.from_frequencies(scores=range(31), frequencies=noisy * 1e6)
        fit = presmooth_beta_binomial(population)
        counts.add(fit.n_moments_fitted)
        np.testing.assert_allclose(
            fit.distribution.probabilities, population.probabilities, atol=1e-7
        )
        np.testing.assert_allclose(
            [fit.alpha, fit.beta, fit.lower, fit.upper], [2.0, 3.0, lower, upper], atol=1e-4
        )
    assert counts <= {3, 4}


@pytest.mark.parametrize(
    ("alpha", "beta", "lower", "upper", "n_items", "lord_k"),
    [
        (3.0, 2.0, 0.25, 0.9, 30, 0.0),
        (2.0, 4.0, 0.1, 0.8, 50, 0.0),
        (1.5, 1.2, 0.2, 0.95, 40, 0.0),
        (3.0, 2.0, 0.25, 0.9, 30, 2.0),
        (2.0, 2.0, 0.3, 0.7, 20, 1.0),
    ],
)
def test_parameters_of_a_model_distribution_are_recovered(
    alpha: float, beta: float, lower: float, upper: float, n_items: int, lord_k: float
) -> None:
    population = _model(alpha, beta, lower, upper, n_items, lord_k)
    fit = presmooth_beta_binomial(population, lord_k=lord_k)
    assert fit.n_moments_fitted == 4
    np.testing.assert_allclose(
        [fit.alpha, fit.beta, fit.lower, fit.upper], [alpha, beta, lower, upper], rtol=1e-6
    )
    np.testing.assert_allclose(fit.distribution.probabilities, population.probabilities, atol=1e-10)
    assert fit.fit_statistics["pearson"] == pytest.approx(0.0, abs=1e-8)
    assert fit.fit_statistics["likelihood_ratio"] == pytest.approx(0.0, abs=1e-8)


@pytest.mark.parametrize(
    ("alpha", "beta", "lower", "upper"),
    [(2.0, 1.5, 0.0, 0.8), (1.5, 2.5, 0.3, 1.0), (2.0, 3.0, 0.0, 1.0)],
)
def test_parameters_on_the_boundary_are_recovered(
    alpha: float, beta: float, lower: float, upper: float
) -> None:
    fit = presmooth_beta_binomial(_model(alpha, beta, lower, upper, 30))
    np.testing.assert_allclose(
        [fit.alpha, fit.beta, fit.lower, fit.upper], [alpha, beta, lower, upper], atol=2e-5
    )


# --- moments of the fitted distribution --------------------------------------------------------


@pytest.mark.parametrize("name", ["act_y", "simulated", "simulated_k2"])
def test_four_moments_of_the_observed_distribution_are_kept(name: str) -> None:
    observed = _case(name)
    fit = presmooth_beta_binomial(observed, lord_k=CASES[name]["lord_k"])
    assert fit.n_moments_fitted == 4
    np.testing.assert_allclose(_moments(fit.distribution), _moments(observed), rtol=1e-10)
    assert fit.distribution.n == pytest.approx(observed.n)


@pytest.mark.parametrize("lord_k", [0.0, 1.0])
def test_three_moments_are_kept_when_the_four_moment_solution_is_invalid(lord_k: float) -> None:
    observed = _case("act_x")
    fit = presmooth_beta_binomial(observed, lord_k=lord_k)
    assert fit.n_moments_fitted == 3
    assert 0 <= fit.lower < fit.upper <= 1
    np.testing.assert_allclose(_moments(fit.distribution)[:3], _moments(observed)[:3], rtol=1e-10)
    assert fit.distribution.kurtosis != pytest.approx(observed.kurtosis, rel=1e-4)


def test_three_moment_solution_minimises_the_kurtosis_distance() -> None:
    observed = _case("act_x")
    fit = presmooth_beta_binomial(observed)
    target = fit.true_score_moments["kurtosis"]
    best = (_beta_kurtosis(fit.alpha, fit.beta) - target) ** 2
    moments = _true_score_moments(observed.probabilities, fit.n_items, 0.0)
    for lower in np.linspace(0.0, moments[0], 400, endpoint=False):
        upper = _other_limit(float(lower), moments)
        alpha, beta = _shapes(float(lower), upper, moments)
        if _is_valid(alpha, beta, float(lower), upper):
            assert (_beta_kurtosis(alpha, beta) - target) ** 2 >= best - 1e-12


def test_true_score_moments_are_those_of_the_fitted_beta_distribution() -> None:
    fit = presmooth_beta_binomial(_case("simulated"))
    true_score = beta_distribution(fit.alpha, fit.beta, loc=fit.lower, scale=fit.upper - fit.lower)
    mean, variance, skewness, excess = (float(value) for value in true_score.stats(moments="mvsk"))
    expected = pd.Series(
        {"mean": mean, "variance": variance, "skewness": skewness, "kurtosis": excess + 3}
    )
    pd.testing.assert_series_equal(fit.true_score_moments, expected, rtol=1e-8)


# --- Lord's k ----------------------------------------------------------------------------------


def test_lord_k_is_zero_at_the_reliability_of_the_binomial_error_model() -> None:
    # KR-21: with k = 0 the true-score variance of equation 4 over the observed variance.
    observed = _case("act_y")
    n_items, mean, variance = 40, observed.mean, observed.variance()
    kr21 = n_items / (n_items - 1) * (1 - mean * (n_items - mean) / (n_items * variance))
    assert _lord_k(mean, variance, n_items, kr21) == pytest.approx(0.0, abs=1e-10)


@pytest.mark.parametrize("lord_k", [0.5, 2.0])
def test_reliability_and_lord_k_are_consistent(lord_k: float) -> None:
    # Equation 4: number-correct true-score variance for a given k.
    observed = _case("simulated")
    n_items, mean, variance = 30, observed.mean, observed.variance()
    true_variance = (n_items**2 * variance - (n_items - 2 * lord_k) * mean * (n_items - mean)) / (
        n_items * (n_items - 1) + 2 * lord_k
    )
    reliability = true_variance / variance
    assert _lord_k(mean, variance, n_items, reliability) == pytest.approx(lord_k, rel=1e-10)
    by_reliability = presmooth_beta_binomial(observed, reliability=reliability)
    by_k = presmooth_beta_binomial(observed, lord_k=lord_k)
    assert by_reliability.lord_k == pytest.approx(lord_k, rel=1e-10)
    np.testing.assert_allclose(
        by_reliability.distribution.frequencies, by_k.distribution.frequencies, rtol=1e-8
    )
    # The same variance is the one of the estimated true score, on the number-correct scale.
    assert by_k.true_score_moments["variance"] * n_items**2 == pytest.approx(true_variance)


# --- use in equating ---------------------------------------------------------------------------


def test_the_smoothed_distributions_are_equated() -> None:
    x, y = _case("act_x"), _case("act_y")
    fit_x, fit_y = presmooth_beta_binomial(x), presmooth_beta_binomial(y)
    assert isinstance(fit_x, BetaBinomialResult)
    smoothed = fe.equate(fit_x.distribution, fit_y.distribution, method="equipercentile")
    raw = fe.equate(x, y, method="equipercentile")
    assert np.all(np.diff(smoothed.table["equated"]) > 0)
    assert np.max(np.abs(smoothed.table["equated"] - raw.table["equated"])) < 1.5
    # Smoother than the unsmoothed function: smaller second differences.
    assert (
        np.abs(np.diff(smoothed.table["equated"], 2)).sum()
        < np.abs(np.diff(raw.table["equated"], 2)).sum()
    )
    assert "n_moments_fitted=3" in repr(fit_x)


def test_the_result_is_not_accepted_as_a_loglinear_fit() -> None:
    fit = presmooth_beta_binomial(_case("act_y"))
    with pytest.raises(SpecificationError):
        fe.compare_presmoothing([fit, fit])  # type: ignore[list-item]


# --- errors ------------------------------------------------------------------------------------


def test_scores_must_be_number_correct_scores() -> None:
    frequencies = np.arange(1.0, 12.0)
    with pytest.raises(SpecificationError, match="number-correct"):
        presmooth_beta_binomial(
            ScoreDistribution.from_frequencies(scores=range(1, 12), frequencies=frequencies)
        )
    with pytest.raises(SpecificationError, match="number-correct"):
        presmooth_beta_binomial(
            ScoreDistribution.from_frequencies(scores=np.arange(11) * 2.0, frequencies=frequencies)
        )
    with pytest.raises(SpecificationError, match="K >= 4"):
        presmooth_beta_binomial(
            ScoreDistribution.from_frequencies(scores=range(4), frequencies=[1, 2, 3, 4])
        )


def test_a_bivariate_distribution_is_refused() -> None:
    joint = BivariateScoreDistribution.from_frequencies(
        x_scores=range(5), y_scores=range(3), frequencies=np.ones((5, 3))
    )
    with pytest.raises(SpecificationError, match="ScoreDistribution"):
        presmooth_beta_binomial(joint)  # type: ignore[arg-type]


@pytest.mark.parametrize("lord_k", [-0.1, float("nan"), float("inf"), "1", True])
def test_lord_k_is_checked(lord_k: object) -> None:
    with pytest.raises(SpecificationError, match="lord_k"):
        presmooth_beta_binomial(_case("act_y"), lord_k=lord_k)  # type: ignore[arg-type]


@pytest.mark.parametrize("reliability", [0.0, -0.2, 1.2, float("nan"), "0.9", True])
def test_reliability_is_checked(reliability: object) -> None:
    with pytest.raises(SpecificationError, match="reliability"):
        presmooth_beta_binomial(_case("act_y"), reliability=reliability)  # type: ignore[arg-type]


def test_lord_k_and_reliability_exclude_each_other() -> None:
    with pytest.raises(SpecificationError, match="not both"):
        presmooth_beta_binomial(_case("act_y"), lord_k=1.0, reliability=0.9)


def test_a_reliability_below_the_binomial_one_is_refused() -> None:
    with pytest.raises(SpecificationError, match="negative Lord's k"):
        presmooth_beta_binomial(_case("act_y"), reliability=0.85)


def test_negative_fitted_probabilities_are_refused() -> None:
    with pytest.raises(SpecificationError, match="negative probabilities"):
        presmooth_beta_binomial(_case("act_x"), lord_k=4.1)


def test_a_distribution_without_true_score_variance_is_refused() -> None:
    binomial = ScoreDistribution.from_frequencies(
        scores=range(21), frequencies=binom.pmf(np.arange(21), 20, 0.6) * 1000
    )
    narrower = ScoreDistribution.from_frequencies(
        scores=range(21), frequencies=binom.pmf(np.arange(21), 20, 0.6) ** 1.5
    )
    for distribution in (binomial, narrower):
        with pytest.raises(SpecificationError):
            presmooth_beta_binomial(distribution)
