"""E11 against R: kernel equating with covariates (DESIGN.md §7, case Q26).

Reference values (``validation/r/equate_e11_reference.R``): Poisson ``glm`` fits with factor
terms and interactions, ``kequate("NEC", ...)`` with its N / (N - 1) variance factor removed
(``kequate_book``), the ordinary kequate call (``kequate_default``), and the design function of
Wiberg & Bränberg (2015) written out in R with a finite-difference SEE (``independent``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from flexpyequate import (
    BivariateScoreDistribution,
    LoglinearResult,
    kernel_equate,
    penalty_bandwidth,
    presmooth,
)

from ._reference import load_reference

REFERENCE = load_reference("e11_covariates")
GAUSSIAN = REFERENCE["gaussian"]
H_X, H_Y = REFERENCE["bandwidth_x"], REFERENCE["bandwidth_y"]

PROBABILITY_RTOL = 1e-8
INDEPENDENT_EQUATED_TOL = 1e-9
KEQUATE_EQUATED_TOL = 1e-6  # kequate: uniroot(tol = 1e-6)
SEE_RTOL = 1e-6
SEED_RTOL = 1e-5
LINEAR_EQUATED_TOL = 1e-6
PRE_TOL = 1e-5
BANDWIDTH_TOL = 1e-6
DEFAULT_EQUATED_TOL = 5e-3  # ordinary kequate call: N / (N - 1) variance factor
DEFAULT_SEE_RTOL = 1e-3


def _terms(scores: np.ndarray) -> dict[str, np.ndarray]:
    """Return the covariate terms of the model of the R script, built from their definition.

    Powers of the grade (2), indicators of the kinds of education 2 and 3, and the products
    score:grade, score:education and grade:education. Shape (n_scores, n_combinations).
    """
    grade = np.asarray(REFERENCE["grade"], dtype=float)
    education = np.asarray(REFERENCE["education"])
    ones = np.ones((scores.size, 1))
    terms = {"grade": ones * grade, "grade^2": ones * grade**2}
    for level in (2, 3):
        indicator = (education == level).astype(float)
        terms[f"education={level}"] = ones * indicator
        terms[f"score:education={level}"] = scores[:, None] * indicator
        terms[f"grade:education={level}"] = ones * (grade * indicator)
    terms["score:grade"] = scores[:, None] * grade
    return terms


def _fit(form: str) -> LoglinearResult:
    scores = np.asarray(REFERENCE[f"{form}_scores"], dtype=float)
    frequencies = np.asarray(REFERENCE[f"{form}_frequencies"], dtype=float)
    joint = BivariateScoreDistribution.from_frequencies(
        x_scores=scores, y_scores=np.arange(frequencies.shape[1]), frequencies=frequencies
    )
    return presmooth(
        joint,
        degree=(int(REFERENCE["score_degree"]), 0),
        cross_terms=(),
        additional_terms=_terms(scores),
    )


X_FIT, Y_FIT = _fit("x"), _fit("y")


def test_reference_metadata() -> None:
    assert REFERENCE["meta"]["generator"] == "validation/r/equate_e11_reference.R"
    assert REFERENCE["meta"]["kequate_version"] == "1.6.4"


@pytest.mark.parametrize("form", ["x", "y"])
def test_loglinear_model_with_covariate_terms(form: str) -> None:
    fit = X_FIT if form == "x" else Y_FIT
    assert fit.converged
    assert fit.n_parameters == REFERENCE["n_parameters"]
    np.testing.assert_allclose(
        fit.distribution.probabilities,
        REFERENCE[f"{form}_fitted_probabilities"],
        rtol=PROBABILITY_RTOL,
    )
    assert fit.fit_statistics["likelihood_ratio"] == pytest.approx(
        REFERENCE[f"{form}_deviance"], rel=1e-9
    )


def test_covariates_against_kequate() -> None:
    result = kernel_equate(
        X_FIT,
        Y_FIT,
        design="covariates",
        synthetic_weight=GAUSSIAN["weight"],
        bandwidth_x=H_X,
        bandwidth_y=H_Y,
    )
    assert result.design == "covariates"
    assert result.synthetic_weight == GAUSSIAN["weight"]
    assert result.anchor_distributions is None
    np.testing.assert_allclose(result.x.probabilities, GAUSSIAN["r"], rtol=PROBABILITY_RTOL)
    np.testing.assert_allclose(result.y.probabilities, GAUSSIAN["s"], rtol=PROBABILITY_RTOL)
    independent, book, default = (
        GAUSSIAN["independent"],
        GAUSSIAN["kequate_book"],
        GAUSSIAN["kequate_default"],
    )
    np.testing.assert_allclose(
        result.equated, independent["equated"], rtol=0, atol=INDEPENDENT_EQUATED_TOL
    )
    np.testing.assert_allclose(result.see, independent["see"], rtol=SEE_RTOL)
    np.testing.assert_allclose(result.equated, book["equated"], rtol=0, atol=KEQUATE_EQUATED_TOL)
    np.testing.assert_allclose(result.see, book["see"], rtol=SEE_RTOL)
    np.testing.assert_allclose(result.percent_relative_error, book["pre"], rtol=0, atol=PRE_TOL)
    np.testing.assert_allclose(result.equated, default["equated"], rtol=0, atol=DEFAULT_EQUATED_TOL)
    np.testing.assert_allclose(result.see, default["see"], rtol=DEFAULT_SEE_RTOL)

    linear = kernel_equate(
        X_FIT, Y_FIT, design="covariates", synthetic_weight=GAUSSIAN["weight"], linear=True
    )
    np.testing.assert_allclose(
        linear.equated, book["linear_equated"], rtol=0, atol=LINEAR_EQUATED_TOL
    )
    np.testing.assert_allclose(linear.see, book["linear_see"], rtol=SEED_RTOL)
    np.testing.assert_allclose(
        result.standard_error_of_difference(linear)["seed"], book["seed_linear"], rtol=SEED_RTOL
    )

    automatic = kernel_equate(
        X_FIT, Y_FIT, design="covariates", synthetic_weight=GAUSSIAN["weight"], penalty_weight=0
    )
    assert automatic.bandwidth_x == pytest.approx(book["penalty_bandwidth_x"], abs=BANDWIDTH_TOL)
    assert automatic.bandwidth_y == pytest.approx(book["penalty_bandwidth_y"], abs=BANDWIDTH_TOL)
    assert penalty_bandwidth(result.x, penalty_weight=0) == pytest.approx(
        book["penalty_bandwidth_x"], abs=BANDWIDTH_TOL
    )


@pytest.mark.parametrize("index", range(len(REFERENCE["weights"])))
def test_covariates_with_other_weights(index: int) -> None:
    case: dict[str, Any] = REFERENCE["weights"][index]
    # The last case is N_P / (N_P + N_Q), the default.
    options = {} if index == len(REFERENCE["weights"]) - 1 else {"synthetic_weight": case["weight"]}
    result = kernel_equate(
        X_FIT, Y_FIT, design="covariates", bandwidth_x=H_X, bandwidth_y=H_Y, **options
    )
    assert result.synthetic_weight == pytest.approx(case["weight"], rel=1e-14)
    np.testing.assert_allclose(result.x.probabilities, case["r"], rtol=PROBABILITY_RTOL)
    np.testing.assert_allclose(result.y.probabilities, case["s"], rtol=PROBABILITY_RTOL)
    np.testing.assert_allclose(
        result.equated, case["independent"]["equated"], rtol=0, atol=INDEPENDENT_EQUATED_TOL
    )
    np.testing.assert_allclose(result.see, case["independent"]["see"], rtol=SEE_RTOL)


@pytest.mark.parametrize("index", range(len(REFERENCE["kernels"])))
def test_covariates_with_other_kernels(index: int) -> None:
    case: dict[str, Any] = REFERENCE["kernels"][index]
    result = kernel_equate(
        X_FIT,
        Y_FIT,
        design="covariates",
        synthetic_weight=GAUSSIAN["weight"],
        kernel=case["kernel"],
        bandwidth_x=case["bandwidth_x"],
        bandwidth_y=case["bandwidth_y"],
    )
    np.testing.assert_allclose(
        result.equated, case["independent"]["equated"], rtol=0, atol=INDEPENDENT_EQUATED_TOL
    )
    np.testing.assert_allclose(result.see, case["independent"]["see"], rtol=SEE_RTOL)
    np.testing.assert_allclose(
        result.equated, case["kequate_book"]["equated"], rtol=0, atol=KEQUATE_EQUATED_TOL
    )
    np.testing.assert_allclose(result.see, case["kequate_book"]["see"], rtol=SEE_RTOL)


def test_covariates_without_presmoothing() -> None:
    case = REFERENCE["unsmoothed"]
    result = kernel_equate(
        X_FIT.observed,
        Y_FIT.observed,
        design="covariates",
        synthetic_weight=case["weight"],
        bandwidth_x=H_X,
        bandwidth_y=H_Y,
    )
    np.testing.assert_allclose(
        result.equated, case["equated"], rtol=0, atol=INDEPENDENT_EQUATED_TOL
    )
    np.testing.assert_allclose(result.see, case["see"], rtol=SEE_RTOL)
