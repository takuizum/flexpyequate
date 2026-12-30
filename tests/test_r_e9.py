"""E9 against R: choice of the log-linear model and fit diagnostics (DESIGN.md §7, Q17-Q20).

Reference values (``validation/r/equate_e9_reference.R``): ``stats::glm(family = poisson)`` with
a strict tolerance, R ``equate``'s table of models and its choice (glm's default tolerance),
``kequate::FTres`` and ``kequate::cdist``. Model numbers in the reference are 1-based.

The BIC of flexpyequate uses the number of examinees; R's uses the number of cells. The
references ``bic_examinees`` and ``caic_examinees`` are rebuilt in R from R's log-likelihood and
number of parameters. R ``equate``'s CAIC column has the form G2 + penalty and counts one
parameter more.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from flexpyequate import (
    BivariateScoreDistribution,
    LoglinearResult,
    ScoreDistribution,
    compare_presmoothing,
    presmooth,
    select_presmoothing,
)

from ._reference import load_reference

REFERENCE = load_reference("e9_presmoothing")
UNIVARIATE = REFERENCE["univariate"]
UNIVARIATE_IDS = [case["name"] for case in UNIVARIATE]
INDICATORS = REFERENCE["indicators"]
INDICATOR_IDS = [case["name"] for case in INDICATORS]
BIVARIATE = REFERENCE["bivariate"]

FITTED_RTOL = 1e-8  # glm with epsilon = 1e-13
STATISTIC_RTOL = 1e-7
DIFFERENCE_ATOL = 1e-7  # differences of likelihood-ratio statistics
P_VALUE_RTOL = 1e-6
RESIDUAL_ATOL = 1e-8
EQUATE_TABLE_RTOL = 1e-6  # equate: glm default tolerance
EQUATE_FITTED_RTOL = 1e-5
MOMENT_ATOL = 1e-8
CLAMPED_ATOL = 1e-15  # R's glm clamps fitted frequencies at 2.2e-16


def _univariate_models(case: dict[str, Any]) -> list[LoglinearResult]:
    observed = ScoreDistribution.from_frequencies(
        scores=case["scores"], frequencies=case["frequencies"]
    )
    return [presmooth(observed, degree=model["degree"]) for model in case["models"]]


def _bivariate_models() -> list[LoglinearResult]:
    observed = BivariateScoreDistribution.from_frequencies(
        x_scores=BIVARIATE["x_scores"],
        y_scores=BIVARIATE["y_scores"],
        frequencies=BIVARIATE["joint_frequencies"],
    )
    return [
        presmooth(
            observed,
            degree=(int(model["degree"][0]), int(model["degree"][1])),
            cross_terms=[(int(a), int(b)) for a, b in model["cross_terms"]],
        )
        for model in BIVARIATE["models"]
    ]


def _as_float(values: list[Any]) -> np.ndarray:
    """JSON ``null`` (R's NA and NaN) becomes NaN."""
    return np.array([np.nan if value is None else value for value in values], dtype=float)


def _check_table(
    table: pd.DataFrame, models: list[dict[str, Any]], sequential: dict[str, Any]
) -> None:
    for name in ("likelihood_ratio", "pearson", "freeman_tukey", "aic"):
        np.testing.assert_allclose(
            table[name], [model[name] for model in models], rtol=STATISTIC_RTOL, err_msg=name
        )
    # flexpyequate's BIC against the one rebuilt in R with the number of examinees.
    np.testing.assert_allclose(
        table["bic"], [model["bic_examinees"] for model in models], rtol=STATISTIC_RTOL
    )
    np.testing.assert_allclose(
        table["caic"], [model["caic_examinees"] for model in models], rtol=STATISTIC_RTOL
    )
    # The form of Liu & Kolen (2019), G2 + [1 + log(N)] p, from R's deviance.
    penalty = table["caic"] + 2 * np.array([model["log_likelihood"] for model in models])
    np.testing.assert_allclose(
        table["likelihood_ratio"] + penalty,
        [model["caic_g2_form"] for model in models],
        rtol=STATISTIC_RTOL,
    )
    assert list(table["n_parameters"]) == [model["n_parameters"] for model in models]
    assert list(table["degrees_of_freedom"]) == [model["degrees_of_freedom"] for model in models]
    np.testing.assert_allclose(
        table["difference"], _as_float(sequential["difference"]), rtol=0, atol=DIFFERENCE_ATOL
    )
    np.testing.assert_array_equal(table["difference_df"], _as_float(sequential["difference_df"]))
    np.testing.assert_allclose(
        table["p_value"], _as_float(sequential["p_value"]), rtol=P_VALUE_RTOL, atol=1e-300
    )


@pytest.mark.parametrize("case", UNIVARIATE, ids=UNIVARIATE_IDS)
def test_univariate_models_and_comparison_table(case: dict[str, Any]) -> None:
    models = _univariate_models(case)
    for result, reference in zip(models, case["models"], strict=True):
        assert result.converged and reference["converged"] is True
        np.testing.assert_allclose(
            result.distribution.frequencies, reference["fitted"], rtol=FITTED_RTOL
        )
        assert result.fit_statistics["log_likelihood"] == pytest.approx(
            reference["log_likelihood"], rel=STATISTIC_RTOL
        )
    _check_table(compare_presmoothing(models), case["models"], case["sequential"])


@pytest.mark.parametrize("case", UNIVARIATE, ids=UNIVARIATE_IDS)
def test_r_bic_differs_by_the_sample_size_only(case: dict[str, Any]) -> None:
    """R: -2l + p log(cells). flexpyequate: -2l + p log(examinees)."""
    table = compare_presmoothing(_univariate_models(case))
    cells, examinees = case["models"][0]["n_cells"], case["n"]
    assert cells == len(case["scores"])
    r_bic = np.array([model["bic_cells"] for model in case["models"]])
    np.testing.assert_allclose(
        table["bic"] - r_bic,
        table["n_parameters"] * (np.log(examinees) - np.log(cells)),
        rtol=0,
        atol=1e-7,
    )


@pytest.mark.parametrize("case", UNIVARIATE, ids=UNIVARIATE_IDS)
def test_equate_caic_has_the_other_form_and_one_parameter_more(case: dict[str, Any]) -> None:
    """R ``equate``: G2 + (1 + log N)(p + 1). Liu & Kolen (2019): G2 + (1 + log N) p."""
    models = _univariate_models(case)
    table = compare_presmoothing(models)
    per_parameter = 1 + np.log(case["n"])
    literature_form = table["likelihood_ratio"] + per_parameter * table["n_parameters"]
    np.testing.assert_allclose(
        np.array(case["equate_table"]["caic_one_more_parameter"]) - literature_form,
        per_parameter,
        rtol=0,
        atol=1e-6,
    )
    # A constant difference: the same model has the smallest value.
    chosen = select_presmoothing(models, criterion="caic")
    assert chosen.index + 1 == case["choice"]["caic_equate_column"]
    assert chosen.index + 1 == case["choice"]["caic_examinees_by_hand"]


@pytest.mark.parametrize("case", UNIVARIATE, ids=UNIVARIATE_IDS)
def test_comparison_table_against_equate(case: dict[str, Any]) -> None:
    table = compare_presmoothing(_univariate_models(case))
    reference = case["equate_table"]
    for ours, theirs in (
        ("likelihood_ratio", "likelihood_ratio"),
        ("aic", "aic"),
        ("freeman_tukey", "freeman_tukey"),
    ):
        np.testing.assert_allclose(
            table[ours], reference[theirs], rtol=EQUATE_TABLE_RTOL, err_msg=ours
        )
    np.testing.assert_allclose(
        table["difference"],
        _as_float(reference["difference"]),
        rtol=EQUATE_TABLE_RTOL,
        atol=1e-5,
    )
    np.testing.assert_array_equal(table["difference_df"], _as_float(reference["difference_df"]))
    # equate prints p-values that underflow as 0.
    np.testing.assert_allclose(
        table["p_value"], _as_float(reference["p_value"]), rtol=1e-4, atol=1e-12
    )


@pytest.mark.parametrize("case", UNIVARIATE, ids=UNIVARIATE_IDS)
def test_choice_of_the_model(case: dict[str, Any]) -> None:
    models = _univariate_models(case)
    choice = case["choice"]
    aic = select_presmoothing(models, criterion="aic")
    assert aic.index + 1 == choice["aic_glm"] == choice["aic_equate"]
    assert aic.model is models[aic.index]
    assert aic.significance_level is None
    bic = select_presmoothing(models, criterion="bic")
    assert bic.index + 1 == choice["bic_examinees_by_hand"]
    for level, key in ((0.05, "0.05"), (0.001, "0.001")):
        chosen = select_presmoothing(models, criterion="likelihood_ratio", significance_level=level)
        assert chosen.index + 1 == choice[f"likelihood_ratio_by_hand_{key}"]
        assert chosen.index + 1 == choice[f"likelihood_ratio_equate_{key}"]
        assert chosen.significance_level == level
    # equate's default level, 1 - 0.95^(1 / (M - 1)).
    level = choice["likelihood_ratio_default_level"]
    assert level == pytest.approx(1 - 0.95 ** (1 / (len(models) - 1)))
    chosen = select_presmoothing(models, criterion="likelihood_ratio", significance_level=level)
    assert chosen.index + 1 == choice["likelihood_ratio_equate_default"]


def test_bic_of_examinees_and_of_cells_choose_different_models() -> None:
    """ACTmath form X: R ``equate`` chooses degree 6, flexpyequate degree 4 (DESIGN.md §7)."""
    case = UNIVARIATE[0]
    assert case["name"] == "act_math_x"
    assert case["choice"]["bic_cells_equate"] == 6
    chosen = select_presmoothing(_univariate_models(case), criterion="bic")
    assert chosen.index + 1 == 4


@pytest.mark.parametrize("case", UNIVARIATE, ids=UNIVARIATE_IDS)
def test_freeman_tukey_residuals_univariate(case: dict[str, Any]) -> None:
    for result, reference in zip(_univariate_models(case), case["models"], strict=True):
        np.testing.assert_allclose(
            result.freeman_tukey_residuals,
            reference["freeman_tukey_residuals"],
            rtol=0,
            atol=RESIDUAL_ATOL,
        )


@pytest.mark.parametrize("case", INDICATORS, ids=INDICATOR_IDS)
def test_indicator_terms(case: dict[str, Any]) -> None:
    observed = ScoreDistribution.from_frequencies(
        scores=case["scores"], frequencies=case["frequencies"]
    )
    # jsonlite writes a set of one score as a number and a larger set as a list.
    sets = [tuple(np.atleast_1d(element).tolist()) for element in case["indicators"]]
    result = presmooth(observed, degree=case["degree"], indicators=sets)
    assert result.converged and case["converged"] is True
    assert len(result.terms) == case["degree"] + len(sets)
    np.testing.assert_allclose(result.distribution.frequencies, case["fitted"], rtol=FITTED_RTOL)
    np.testing.assert_allclose(
        result.distribution.frequencies, case["equate_fitted"], rtol=EQUATE_FITTED_RTOL
    )
    statistics = result.fit_statistics
    for name in ("likelihood_ratio", "pearson", "freeman_tukey", "log_likelihood", "aic"):
        assert statistics[name] == pytest.approx(case[name], rel=STATISTIC_RTOL), name
    assert statistics["bic"] == pytest.approx(case["bic_examinees"], rel=STATISTIC_RTOL)
    assert statistics["caic"] == pytest.approx(case["caic_examinees"], rel=STATISTIC_RTOL)
    assert statistics["degrees_of_freedom"] == case["degrees_of_freedom"]
    assert statistics["n_parameters"] == case["n_parameters"]
    np.testing.assert_allclose(
        result.freeman_tukey_residuals,
        case["freeman_tukey_residuals"],
        rtol=0,
        atol=RESIDUAL_ATOL,
    )


def test_bivariate_models_and_comparison_table() -> None:
    models = _bivariate_models()
    for result, reference in zip(models, BIVARIATE["models"], strict=True):
        assert result.converged and reference["converged"] is True
        # glm replaces fitted frequencies below the machine epsilon by the machine epsilon
        # ("fitted rates numerically 0 occurred"), hence the absolute tolerance.
        np.testing.assert_allclose(
            result.distribution.frequencies,
            reference["fitted"],
            rtol=FITTED_RTOL,
            atol=CLAMPED_ATOL,
        )
        residuals = result.freeman_tukey_residuals
        assert residuals.shape == result.observed.frequencies.shape
        np.testing.assert_allclose(
            residuals, reference["freeman_tukey_residuals"], rtol=0, atol=RESIDUAL_ATOL
        )
    _check_table(compare_presmoothing(models), BIVARIATE["models"], BIVARIATE["sequential"])
    choice = BIVARIATE["choice"]
    assert select_presmoothing(models, criterion="aic").index + 1 == choice["aic_glm"]
    assert select_presmoothing(models, criterion="bic").index + 1 == choice["bic_examinees_by_hand"]
    assert (
        select_presmoothing(models, criterion="caic").index + 1 == choice["caic_examinees_by_hand"]
    )
    assert (
        select_presmoothing(models, criterion="likelihood_ratio").index + 1
        == choice["likelihood_ratio_by_hand_0.05"]
    )


def _check_conditional_moments(
    distribution: BivariateScoreDistribution, reference: dict[str, Any]
) -> None:
    """``kequate::cdist`` rows: mean, variance, skewness, kurtosis for each conditioning score."""
    for given, key in (("y", "x_given_y"), ("x", "y_given_x")):
        table = distribution.conditional_moments(given=given)  # type: ignore[arg-type]
        expected = np.array(
            [[np.nan if value is None else value for value in row] for row in reference[key]],
            dtype=float,
        )
        ours = table[["mean", "variance", "skewness", "kurtosis"]].to_numpy()
        assert ours.shape == expected.shape
        # R gives NaN where the conditioning score has no examinee or the variance is zero;
        # where its variance is rounding error instead of zero, it gives huge numbers.
        comparable = ~np.isnan(ours)
        assert not np.any(np.isnan(expected) & comparable)
        np.testing.assert_allclose(
            ours[comparable], expected[comparable], rtol=1e-7, atol=MOMENT_ATOL
        )
        empty = table["n"].to_numpy() == 0
        assert np.all(np.isnan(expected[empty]))
        assert np.all(np.isnan(ours[empty]))


def test_conditional_moments_of_the_observed_distribution() -> None:
    observed = _bivariate_models()[0].observed
    assert isinstance(observed, BivariateScoreDistribution)
    _check_conditional_moments(observed, BIVARIATE["observed_conditional_moments"])


@pytest.mark.parametrize("index", range(len(BIVARIATE["models"])))
def test_conditional_moments_of_the_fitted_distributions(index: int) -> None:
    fitted = _bivariate_models()[index].distribution
    assert isinstance(fitted, BivariateScoreDistribution)
    _check_conditional_moments(fitted, BIVARIATE["models"][index]["conditional_moments"])
