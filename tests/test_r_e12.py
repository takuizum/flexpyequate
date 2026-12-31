"""E12 against R: the four-parameter beta binomial model (DESIGN.md §7, case Q27).

Reference values (``validation/r/equate_e12_reference.R``): ``betafunctions::HB.beta.tp.fit``
(four-moment estimates, Lord's k = 0 and k > 0), ``betafunctions::dBetaBinom`` and
``dBetacBinom`` (probabilities for given parameters), ``betafunctions::Lords.k`` and
``SNSequate::BB.smooth(nparm = 4)`` with the frequencies multiplied by 1e3 (its variance has the
divisor N - 1).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from flexpyequate import ScoreDistribution, presmooth_beta_binomial
from flexpyequate.beta_binomial import _fitted_probabilities, _four_moments, _lord_k

from ._reference import load_reference

REFERENCE = load_reference("e12_beta_binomial")
CASES = REFERENCE["cases"]

PARAMETER_RTOL = 1e-10
SNSEQUATE_PARAMETER_RTOL = 2e-6  # frequencies times 1e3: N / (N - 1) is within 3e-7 of 1
SNSEQUATE_PROBABILITY_TOL = 1e-7
PROBABILITY_TOL = 1e-14
# betafunctions integrates numerically; with a shape parameter below 1, or a long test, its
# probabilities do not sum to 1 (they are off by up to 2e-6 and 1e-7).
LOOSE_PROBABILITY_TOL = 2e-6
LORD_K_RTOL = 1e-12

VALID_FOUR_MOMENT_CASES = ["act_y", "simulated", "simulated_k2", "act_y_reliability"]
PARAMETERS = ("alpha", "beta", "lower", "upper")


def _distribution(case: dict[str, Any]) -> ScoreDistribution:
    return ScoreDistribution.from_frequencies(
        scores=range(case["n_items"] + 1), frequencies=case["frequencies"]
    )


def _relative(values: Any, reference: Any) -> float:
    values, reference = np.asarray(values, float), np.asarray(reference, float)
    return float(np.max(np.abs(values - reference) / np.abs(reference)))


@pytest.mark.parametrize("name", VALID_FOUR_MOMENT_CASES)
def test_four_moment_estimates_match_betafunctions(name: str) -> None:
    case = CASES[name]
    fit = presmooth_beta_binomial(_distribution(case), lord_k=case["lord_k"])
    assert fit.n_moments_fitted == 4
    assert (
        _relative(
            [getattr(fit, parameter) for parameter in PARAMETERS],
            [case["four_moments"][parameter] for parameter in PARAMETERS],
        )
        < PARAMETER_RTOL
    )


@pytest.mark.parametrize("name", ["act_x", "act_x_reliability"])
def test_invalid_four_moment_solution_is_the_one_of_betafunctions(name: str) -> None:
    # betafunctions does not check the limits: its upper limit is above 1 here. The same
    # numbers come out of equations 10-13 before the check.
    case = CASES[name]
    reference = case["four_moments"]
    assert reference["upper"] > 1
    fit = presmooth_beta_binomial(_distribution(case), lord_k=case["lord_k"])
    assert fit.n_moments_fitted == 3
    moments = fit.true_score_moments
    assert _four_moments(*moments.to_numpy()) is None
    total = reference["alpha"] + reference["beta"]
    skewness = (
        2
        * (reference["beta"] - reference["alpha"])
        * np.sqrt(total + 1)
        / ((total + 2) * np.sqrt(reference["alpha"] * reference["beta"]))
    )
    width = reference["upper"] - reference["lower"]
    mean = reference["lower"] + width * reference["alpha"] / total
    variance = width**2 * reference["alpha"] * reference["beta"] / (total**2 * (total + 1))
    assert moments["mean"] == pytest.approx(mean, rel=1e-10)
    assert moments["variance"] == pytest.approx(variance, rel=1e-10)
    assert moments["skewness"] == pytest.approx(skewness, rel=1e-9)


@pytest.mark.parametrize("name", ["act_x", "act_y"])
def test_estimates_and_probabilities_match_snsequate(name: str) -> None:
    case = CASES[name]
    reference = case["snsequate"]
    fit = presmooth_beta_binomial(_distribution(case))
    assert (
        _relative(
            [getattr(fit, parameter) for parameter in PARAMETERS],
            [reference[parameter] for parameter in PARAMETERS],
        )
        < SNSEQUATE_PARAMETER_RTOL
    )
    np.testing.assert_allclose(
        fit.distribution.probabilities, reference["probabilities"], atol=SNSEQUATE_PROBABILITY_TOL
    )


def test_three_moment_solution_of_act_x_has_upper_limit_one() -> None:
    fit = presmooth_beta_binomial(_distribution(CASES["act_x"]))
    assert fit.n_moments_fitted == 3
    assert fit.upper == 1.0
    assert CASES["act_x"]["snsequate"]["upper"] == 1.0


@pytest.mark.parametrize("index", range(len(REFERENCE["probabilities"])))
def test_probabilities_match_betafunctions(index: int) -> None:
    case = REFERENCE["probabilities"][index]
    fitted = _fitted_probabilities(
        case["alpha"], case["beta"], case["lower"], case["upper"], case["n_items"], case["lord_k"]
    )
    accurate = abs(sum(case["probabilities"]) - 1) < 1e-12
    np.testing.assert_allclose(
        fitted,
        case["probabilities"],
        atol=PROBABILITY_TOL if accurate else LOOSE_PROBABILITY_TOL,
        rtol=0,
    )


@pytest.mark.parametrize("name", ["act_y_reliability", "act_x_reliability"])
def test_lord_k_matches_betafunctions(name: str) -> None:
    # Lords.k uses the variance with divisor N - 1.
    case = CASES[name]
    lord_k = _lord_k(case["mean"], case["variance_n_minus_1"], case["n_items"], case["reliability"])
    assert lord_k == pytest.approx(case["lord_k"], rel=LORD_K_RTOL)
    distribution = _distribution(case)
    assert distribution.mean == pytest.approx(case["mean"], rel=1e-13)
    assert distribution.variance(ddof=1) == pytest.approx(case["variance_n_minus_1"], rel=1e-13)
    fit = presmooth_beta_binomial(distribution, reliability=case["reliability"])
    assert fit.lord_k == pytest.approx(
        _lord_k(distribution.mean, distribution.variance(), case["n_items"], case["reliability"])
    )
    assert fit.lord_k == pytest.approx(case["lord_k"], rel=0.02)
