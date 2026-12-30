"""E9 without R: indicator terms, residuals, choice of the model, conditional moments.

Theory and synthetic data (DESIGN.md §7, case T5). The comparison with R is in ``test_r_e9.py``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import flexpyequate as fe
from flexpyequate.errors import SpecificationError

SCORES = np.arange(0, 21)


def _population(degree: int = 3) -> np.ndarray:
    """Probabilities of a log-linear population of the given degree on the scores 0..20."""
    scaled = (SCORES - 10) / 10
    coefficients = [0.4, -2.0, 0.9, -0.5, 0.3][:degree]
    log_density = sum(c * scaled ** (power + 1) for power, c in enumerate(coefficients))
    density = np.exp(log_density)
    return np.asarray(density / density.sum())


def _sample(n: int, seed: int, degree: int = 3) -> fe.ScoreDistribution:
    counts = np.random.default_rng(seed).multinomial(n, _population(degree))
    return fe.ScoreDistribution.from_frequencies(scores=SCORES, frequencies=counts)


def _teeth(seed: int = 3) -> fe.ScoreDistribution:
    """A sample with too many scores at 0 and at the multiples of 5."""
    counts = np.random.default_rng(seed).multinomial(2000, _population()).astype(float)
    counts[0] += 60
    counts[[5, 10, 15, 20]] += 40
    return fe.ScoreDistribution.from_frequencies(scores=SCORES, frequencies=counts)


# ---- indicator terms -----------------------------------------------------------------------


def test_indicator_of_one_score_reproduces_its_frequency() -> None:
    observed = _teeth()
    result = fe.presmooth(observed, degree=3, indicators=[0, 10])
    assert result.terms == ("x^1", "x^2", "x^3", "x=0", "x=10")
    fitted = result.distribution.frequencies
    assert fitted[0] == pytest.approx(observed.frequencies[0], abs=1e-9)
    assert fitted[10] == pytest.approx(observed.frequencies[10], abs=1e-9)
    assert result.n_parameters == 6
    assert result.degrees_of_freedom == SCORES.size - 6


def test_shared_indicator_reproduces_the_total_of_its_scores() -> None:
    observed = _teeth()
    multiples = (5, 10, 15, 20)
    result = fe.presmooth(observed, degree=4, indicators=[0, multiples])
    assert result.terms[-1] == "x in {5, 10, 15, 20}"
    fitted = result.distribution.frequencies
    index = list(multiples)
    assert fitted[index].sum() == pytest.approx(observed.frequencies[index].sum(), abs=1e-8)
    # The single frequencies of a shared term are not reproduced.
    assert not np.allclose(fitted[index], observed.frequencies[index], atol=1e-3)
    assert fitted[0] == pytest.approx(observed.frequencies[0], abs=1e-9)


def test_indicator_terms_keep_the_moments() -> None:
    observed = _teeth()
    assert isinstance(observed, fe.ScoreDistribution)
    smoothed = fe.presmooth(observed, degree=3, indicators=[0, (5, 10, 15, 20)]).distribution
    assert isinstance(smoothed, fe.ScoreDistribution)
    assert smoothed.n == pytest.approx(observed.n, rel=1e-12)
    for power in (1, 2, 3):
        assert smoothed.probabilities @ SCORES**power == pytest.approx(
            observed.probabilities @ SCORES**power, rel=1e-10
        )


def test_indicator_terms_improve_the_fit_of_data_with_teeth() -> None:
    observed = _teeth()
    plain = fe.presmooth(observed, degree=4)
    with_terms = fe.presmooth(observed, degree=4, indicators=[0, (5, 10, 15, 20)])
    table = fe.compare_presmoothing([plain, with_terms])
    assert table["difference_df"][1] == 2
    assert table["p_value"][1] < 1e-10
    assert np.max(np.abs(plain.freeman_tukey_residuals)) > 4
    assert np.max(np.abs(with_terms.freeman_tukey_residuals)) < 4


def test_indicator_of_a_score_with_half_point_scores() -> None:
    scores = np.arange(10, 20.5, 0.5)
    counts = np.random.default_rng(5).multinomial(900, np.full(scores.size, 1 / scores.size))
    observed = fe.ScoreDistribution.from_frequencies(scores=scores, frequencies=counts)
    result = fe.presmooth(observed, degree=2, indicators=[12.5])
    assert result.terms[-1] == "x=12.5"
    assert result.distribution.frequencies[5] == pytest.approx(counts[5], abs=1e-9)


@pytest.mark.parametrize(
    ("indicators", "message"),
    [
        ([0.5], "not a possible score"),
        ([25], "not a possible score"),
        ([0, (5, 0)], "in two terms"),
        ([(5, 5)], "in two terms"),
        ([()], "must be scores"),
        (["0"], "must be scores"),
        ([float("nan")], "must be scores"),
    ],
)
def test_invalid_indicators(indicators: list[object], message: str) -> None:
    with pytest.raises(SpecificationError, match=message):
        fe.presmooth(_teeth(), degree=3, indicators=indicators)  # type: ignore[arg-type]


def test_indicator_of_scores_without_examinees_is_refused() -> None:
    counts = np.random.default_rng(1).multinomial(500, _population()).astype(float)
    counts[[19, 20]] = 0
    observed = fe.ScoreDistribution.from_frequencies(scores=SCORES, frequencies=counts)
    with pytest.raises(SpecificationError, match=r"no examinee has a score in \{20\}"):
        fe.presmooth(observed, degree=3, indicators=[20])
    with pytest.raises(SpecificationError, match="no examinee"):
        fe.presmooth(observed, degree=3, indicators=[(19, 20)])


def test_too_many_terms_and_dependent_terms_are_refused() -> None:
    scores = np.arange(0, 6)
    observed = fe.ScoreDistribution.from_frequencies(scores=scores, frequencies=[3, 8, 12, 9, 5, 2])
    with pytest.raises(SpecificationError, match="indicator terms is too much"):
        fe.presmooth(observed, degree=3, indicators=[0, 5])
    # Two sets that cover all the scores are linearly dependent with the intercept.
    with pytest.raises(SpecificationError, match="linearly dependent"):
        fe.presmooth(observed, degree=1, indicators=[(0, 1, 2), (3, 4, 5)])


def test_indicators_are_for_one_score_only() -> None:
    joint = fe.BivariateScoreDistribution.from_frequencies(
        x_scores=range(4), y_scores=range(3), frequencies=np.arange(1, 13).reshape(4, 3)
    )
    with pytest.raises(SpecificationError, match="one score"):
        fe.presmooth(joint, degree=(1, 1), indicators=[0])  # type: ignore[call-overload]


# ---- residuals and information criteria ------------------------------------------------------


def test_freeman_tukey_residuals() -> None:
    observed = _sample(800, seed=11)
    result = fe.presmooth(observed, degree=3)
    residuals = result.freeman_tukey_residuals
    n, m = observed.frequencies, result.distribution.frequencies
    np.testing.assert_allclose(residuals, np.sqrt(n) + np.sqrt(n + 1) - np.sqrt(4 * m + 1))
    assert np.sum(residuals**2) == pytest.approx(result.fit_statistics["freeman_tukey"])
    assert not residuals.flags.writeable


def test_freeman_tukey_residuals_are_roughly_standard_normal_under_the_model() -> None:
    residuals = np.concatenate(
        [
            fe.presmooth(_sample(20000, seed=seed), degree=3).freeman_tukey_residuals
            for seed in range(40)
        ]
    )
    assert abs(residuals.mean()) < 0.1
    # Three fitted moments and the total take 4 of 21 degrees of freedom: variance about 17/21.
    assert residuals.var() == pytest.approx(17 / 21, abs=0.1)


@pytest.mark.parametrize("n", [150, 4000])
def test_bic_uses_the_number_of_examinees(n: int) -> None:
    result = fe.presmooth(_sample(n, seed=2), degree=4)
    statistics = result.fit_statistics
    p = result.n_parameters
    assert statistics["bic"] == pytest.approx(-2 * result.log_likelihood + p * np.log(n))
    assert statistics["bic"] - statistics["aic"] == pytest.approx(p * (np.log(n) - 2))


@pytest.mark.parametrize("n", [150, 4000])
def test_caic_is_the_bic_plus_the_number_of_parameters(n: int) -> None:
    for degree in (1, 3, 6):
        result = fe.presmooth(_sample(n, seed=2), degree=degree)
        statistics = result.fit_statistics
        p = degree + 1  # the intercept counts
        assert result.n_parameters == p
        assert statistics["caic"] == pytest.approx(-2 * result.log_likelihood + p * (1 + np.log(n)))
        assert statistics["caic"] - statistics["bic"] == pytest.approx(p, abs=1e-9)


def test_information_criteria_in_the_form_of_liu_and_kolen() -> None:
    """G2 + penalty (Liu & Kolen, 2019, equations 2-4) differs by a constant, -2 l_sat."""
    from scipy.special import gammaln

    observed = _sample(700, seed=9)
    n = observed.frequencies
    positive = n > 0
    saturated = float(np.sum(n[positive] * np.log(n[positive])) - n.sum() - np.sum(gammaln(n + 1)))
    total = float(n.sum())
    for degree in (1, 2, 4, 7):
        statistics = fe.presmooth(observed, degree=degree).fit_statistics
        g2 = statistics["likelihood_ratio"]
        terms = degree + 1
        assert g2 + 2 * terms == pytest.approx(statistics["aic"] + 2 * saturated)
        assert g2 + np.log(total) * terms == pytest.approx(statistics["bic"] + 2 * saturated)
        assert g2 + (1 + np.log(total)) * terms == pytest.approx(statistics["caic"] + 2 * saturated)


def test_bic_does_not_depend_on_the_number_of_cells() -> None:
    """Possible scores that nobody reached add cells, not examinees."""
    counts = np.random.default_rng(8).multinomial(600, _population())
    wide_scores = np.arange(0, 31)
    wide_counts = np.concatenate([counts, np.zeros(10)])
    narrow = fe.ScoreDistribution.from_frequencies(scores=SCORES, frequencies=counts)
    wide = fe.ScoreDistribution.from_frequencies(scores=wide_scores, frequencies=wide_counts)
    for distribution in (narrow, wide):
        statistics = fe.presmooth(distribution, degree=2).fit_statistics
        assert statistics["bic"] - statistics["aic"] == pytest.approx(3 * (np.log(600) - 2))


# ---- comparison and choice ---------------------------------------------------------------------


def _models(observed: fe.ScoreDistribution, degrees: range) -> list[fe.LoglinearResult]:
    return [fe.presmooth(observed, degree=degree) for degree in degrees]


def test_comparison_table() -> None:
    observed = _sample(3000, seed=4)
    models = _models(observed, range(1, 6))
    table = fe.compare_presmoothing(models)
    assert list(table.columns) == [
        "n_parameters",
        "degrees_of_freedom",
        "likelihood_ratio",
        "pearson",
        "freeman_tukey",
        "aic",
        "bic",
        "caic",
        "difference",
        "difference_df",
        "p_value",
    ]
    assert table.index.name == "model"
    assert list(table.index) == [0, 1, 2, 3, 4]
    assert list(table["n_parameters"]) == [2, 3, 4, 5, 6]
    assert list(table["degrees_of_freedom"]) == [19, 18, 17, 16, 15]
    for row, model in enumerate(models):
        for name in ("likelihood_ratio", "pearson", "freeman_tukey", "aic", "bic", "caic"):
            assert table[name][row] == model.fit_statistics[name]
    assert np.isnan(table.loc[0, ["difference", "difference_df", "p_value"]]).all()
    ratio = table["likelihood_ratio"].to_numpy()
    np.testing.assert_allclose(table["difference"][1:], ratio[:-1] - ratio[1:])
    assert list(table["difference_df"][1:]) == [1, 1, 1, 1]
    # One degree of freedom: P(chi2_1 > d) = erfc(sqrt(d / 2)).
    from math import erfc, sqrt

    for row in range(1, 5):
        assert table["p_value"][row] == pytest.approx(
            erfc(sqrt(table["difference"][row] / 2)), rel=1e-10, abs=1e-300
        )
    # Differences of the AIC between nested models: 2 df - difference.
    np.testing.assert_allclose(np.diff(table["aic"]), 2 - table["difference"][1:])


def test_models_that_are_not_nested_have_no_test() -> None:
    observed = _teeth()
    models = [
        fe.presmooth(observed, degree=3),
        fe.presmooth(observed, degree=2, indicators=[0]),  # same size, not nested
        fe.presmooth(observed, degree=2),  # smaller
        fe.presmooth(observed, degree=2, indicators=[0, 10]),  # contains the one before
    ]
    table = fe.compare_presmoothing(models)
    assert np.isnan(table["p_value"][:3]).all()
    assert np.isnan(table["difference"][:3]).all()
    assert table["difference_df"][3] == 2
    assert 0 <= table["p_value"][3] <= 1
    with pytest.raises(SpecificationError, match="needs nested models"):
        fe.select_presmoothing(models, criterion="likelihood_ratio")
    # The information criteria do not need nested models.
    assert fe.select_presmoothing(models, criterion="aic").index in range(4)


def test_bivariate_models_are_compared_by_their_terms() -> None:
    rng = np.random.default_rng(21)
    theta = rng.normal(size=1500)
    x = rng.binomial(10, 1 / (1 + np.exp(-theta)))
    y = rng.binomial(8, 1 / (1 + np.exp(-0.8 * theta + 0.2)))
    joint = fe.BivariateScoreDistribution.from_scores(x, y, x_range=(0, 10), y_range=(0, 8))
    models = [
        fe.presmooth(joint, degree=(2, 2), cross_terms=[]),
        fe.presmooth(joint, degree=(2, 2), cross_terms=[(1, 1)]),
        fe.presmooth(joint, degree=(3, 3), cross_terms=[(1, 1)]),
        fe.presmooth(joint, degree=(3, 3), cross_terms=[(1, 2)]),  # (1, 1) is missing
    ]
    table = fe.compare_presmoothing(models)
    assert list(table["difference_df"][1:3]) == [1, 2]
    assert table["p_value"][1] < 1e-20  # the scores are correlated
    assert np.isnan(table["p_value"][3])
    assert fe.select_presmoothing(models[:3], criterion="likelihood_ratio").index >= 1


def test_information_criteria_choose_the_true_degree_in_a_large_sample() -> None:
    """Population of degree 3, N = 200000: the BIC is consistent."""
    observed = _sample(200_000, seed=7)
    models = _models(observed, range(1, 8))
    chosen = fe.select_presmoothing(models, criterion="bic")
    assert chosen.index == 2
    assert chosen.model is models[2]
    assert chosen.criterion == "bic"
    assert chosen.significance_level is None
    pd.testing.assert_frame_equal(chosen.comparison, fe.compare_presmoothing(models))
    caic = fe.select_presmoothing(models, criterion="caic")
    assert caic.index == 2
    assert caic.criterion == "caic"
    # The AIC does not choose a model below the true one.
    assert fe.select_presmoothing(models, criterion="aic").index >= 2
    stepwise = fe.select_presmoothing(models, criterion="likelihood_ratio", significance_level=1e-4)
    assert stepwise.index == 2
    assert stepwise.significance_level == 1e-4
    assert "index=2" in repr(stepwise)


def test_bic_chooses_a_smaller_model_than_the_aic_or_the_same() -> None:
    for seed in range(10):
        models = _models(_sample(400, seed=seed, degree=5), range(1, 9))
        aic = fe.select_presmoothing(models, criterion="aic").index
        bic = fe.select_presmoothing(models, criterion="bic").index
        caic = fe.select_presmoothing(models, criterion="caic").index
        assert caic <= bic <= aic


def test_likelihood_ratio_rule() -> None:
    """The last significant step; the first model when no step is significant."""
    models = _models(_sample(3000, seed=4), range(1, 7))
    p_values = fe.compare_presmoothing(models)["p_value"].to_numpy()
    for level in (0.2, 0.05, 1e-3, 1e-12):
        chosen = fe.select_presmoothing(
            models, criterion="likelihood_ratio", significance_level=level
        )
        significant = [k for k in range(1, 6) if p_values[k] < level]
        assert chosen.index == (max(significant) if significant else 0)
        # No later step is significant.
        assert not np.any(p_values[chosen.index + 1 :] < level)
    never = fe.select_presmoothing(models, criterion="likelihood_ratio", significance_level=1e-300)
    assert never.index == 0
    single = fe.select_presmoothing(models[:1], criterion="likelihood_ratio")
    assert single.index == 0


def test_ties_choose_the_first_model() -> None:
    model = fe.presmooth(_sample(500, seed=3), degree=2)
    assert fe.select_presmoothing([model, model], criterion="aic").index == 0
    assert fe.select_presmoothing([model, model], criterion="bic").index == 0


def test_invalid_models_and_options() -> None:
    first = _sample(500, seed=1)
    other = _sample(500, seed=2)
    model = fe.presmooth(first, degree=2)
    with pytest.raises(SpecificationError, match="empty"):
        fe.compare_presmoothing([])
    with pytest.raises(SpecificationError, match="not a single one"):
        fe.compare_presmoothing(model)  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="LoglinearResult objects"):
        fe.compare_presmoothing([model, first])  # type: ignore[list-item]
    with pytest.raises(SpecificationError, match="same observed distribution"):
        fe.compare_presmoothing([model, fe.presmooth(other, degree=3)])
    shifted = fe.ScoreDistribution.from_frequencies(
        scores=SCORES + 1, frequencies=first.frequencies
    )
    with pytest.raises(SpecificationError, match="same observed distribution"):
        fe.compare_presmoothing([model, fe.presmooth(shifted, degree=3)])
    with pytest.raises(SpecificationError, match="Unknown criterion"):
        fe.select_presmoothing([model], criterion="g2")  # type: ignore[arg-type]
    for level in (0, 1, -0.1, 2):
        with pytest.raises(SpecificationError, match="significance_level"):
            fe.select_presmoothing([model], criterion="likelihood_ratio", significance_level=level)


def test_a_copy_of_the_observed_distribution_counts_as_the_same() -> None:
    first = _sample(500, seed=1)
    copy = fe.ScoreDistribution.from_frequencies(scores=SCORES, frequencies=first.frequencies)
    table = fe.compare_presmoothing([fe.presmooth(first, degree=2), fe.presmooth(copy, degree=3)])
    assert table["difference_df"][1] == 1


# ---- conditional moments -------------------------------------------------------------------


def test_conditional_moments_by_hand() -> None:
    joint = fe.BivariateScoreDistribution.from_frequencies(
        x_scores=[0, 1, 2],
        y_scores=[10, 20],
        frequencies=[[1, 0], [2, 0], [1, 4]],
    )
    given_y = joint.conditional_moments(given="y")
    assert given_y.index.name == "y_score"
    assert list(given_y.index) == [10, 20]
    assert list(given_y.columns) == ["n", "mean", "variance", "skewness", "kurtosis"]
    # X given Y = 10: 0, 1, 1, 2 -> mean 1, variance 1/2, skewness 0, kurtosis (1/2) / (1/4) = 2.
    np.testing.assert_allclose(given_y.loc[10], [4, 1, 0.5, 0, 2], atol=1e-15)
    # X given Y = 20: always 2 -> variance 0, no skewness or kurtosis.
    assert list(given_y.loc[20][["n", "mean", "variance"]]) == [4, 2, 0]
    assert np.isnan(given_y.loc[20, ["skewness", "kurtosis"]]).all()
    given_x = joint.conditional_moments(given="x")
    assert given_x.index.name == "x_score"
    assert list(given_x["n"]) == [1, 2, 5]
    np.testing.assert_allclose(given_x["mean"], [10, 10, 18])
    # Y given X = 2: 10 once and 20 four times -> variance 100 * 0.2 * 0.8 = 16,
    # skewness (1 - 2p) / sqrt(p (1 - p)) with p = 0.8, kurtosis (1 - 3 p (1 - p)) / (p (1 - p)).
    np.testing.assert_allclose(
        given_x.loc[2, ["variance", "skewness", "kurtosis"]],
        [16, (1 - 1.6) / 0.4, (1 - 0.48) / 0.16],
    )


def test_conditional_moments_of_a_score_without_examinees_are_nan() -> None:
    joint = fe.BivariateScoreDistribution.from_frequencies(
        x_scores=[0, 1, 2], y_scores=[0, 1, 2], frequencies=[[1, 2, 0], [0, 0, 0], [3, 1, 0]]
    )
    given_x = joint.conditional_moments(given="x")
    assert given_x.loc[1, "n"] == 0
    assert np.isnan(given_x.loc[1, ["mean", "variance", "skewness", "kurtosis"]]).all()
    assert not np.isnan(given_x.loc[[0, 2], ["mean", "variance", "skewness", "kurtosis"]]).any(
        axis=None
    )
    given_y = joint.conditional_moments(given="y")
    assert np.isnan(given_y["mean"].to_numpy()[2])


def test_conditional_moments_of_independent_scores_are_the_marginal_moments() -> None:
    x = _sample(700, seed=31)
    weights = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
    joint = fe.BivariateScoreDistribution.from_frequencies(
        x_scores=SCORES, y_scores=range(5), frequencies=np.outer(x.frequencies, weights)
    )
    table = joint.conditional_moments(given="y")
    np.testing.assert_allclose(table["n"], 700 * weights)
    np.testing.assert_allclose(table["mean"], x.mean)
    np.testing.assert_allclose(table["variance"], x.variance())
    np.testing.assert_allclose(table["skewness"], x.skewness)
    np.testing.assert_allclose(table["kurtosis"], x.kurtosis)


def test_conditional_means_average_to_the_marginal_mean() -> None:
    rng = np.random.default_rng(13)
    joint = fe.BivariateScoreDistribution.from_frequencies(
        x_scores=range(6), y_scores=range(4), frequencies=rng.integers(1, 30, size=(6, 4))
    )
    for given, marginal in (("y", joint.x), ("x", joint.y)):
        table = joint.conditional_moments(given=given)  # type: ignore[arg-type]
        weights = table["n"].to_numpy() / joint.n
        means = table["mean"].to_numpy()
        assert float(weights @ means) == pytest.approx(marginal.mean)
        # Law of total variance.
        between = float(weights @ (means - marginal.mean) ** 2)
        within = float(weights @ table["variance"].to_numpy())
        assert between + within == pytest.approx(marginal.variance())


def test_independence_model_has_the_same_conditional_moments_for_every_score() -> None:
    """A model without cross terms fits a product distribution."""
    rng = np.random.default_rng(17)
    joint = fe.BivariateScoreDistribution.from_frequencies(
        x_scores=range(8), y_scores=range(6), frequencies=rng.integers(1, 40, size=(8, 6))
    )
    fitted = fe.presmooth(joint, degree=(3, 2), cross_terms=[]).distribution
    assert isinstance(fitted, fe.BivariateScoreDistribution)
    table = fitted.conditional_moments(given="x")
    for name in ("mean", "variance", "skewness", "kurtosis"):
        np.testing.assert_allclose(table[name], table[name].iloc[0], rtol=1e-9)
    assert table["mean"].iloc[0] == pytest.approx(joint.y.mean)


def test_conditional_moments_given_is_checked() -> None:
    joint = fe.BivariateScoreDistribution.from_frequencies(
        x_scores=[0, 1], y_scores=[0, 1], frequencies=[[1, 2], [3, 4]]
    )
    with pytest.raises(SpecificationError, match="given"):
        joint.conditional_moments(given="a")  # type: ignore[arg-type]
