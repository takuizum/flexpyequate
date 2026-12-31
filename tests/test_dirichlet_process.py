"""Theory tests of equating with independent Dirichlet processes (DESIGN.md §7, case T11)."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import beta

import flexpyequate as fe
from flexpyequate import (
    DirichletProcessEquatingResult,
    NormalBase,
    ScoreDistribution,
    UniformMixtureBase,
    dirichlet_process_equate,
)
from flexpyequate.dirichlet_process import _posterior, _probability_not_below, _x_points
from flexpyequate.errors import SpecificationError


def _sample(seed: int, n: int, n_items: int, a: float, b: float) -> ScoreDistribution:
    rng = np.random.default_rng(seed)
    scores = rng.binomial(n_items, rng.beta(a, b, n))
    counts = np.bincount(scores, minlength=n_items + 1) + 1.0  # every score observed
    return ScoreDistribution.from_frequencies(scores=range(n_items + 1), frequencies=counts)


X = _sample(1, 300, 10, 4.0, 3.0)
Y = _sample(2, 250, 10, 5.0, 3.0)


def _not_below(a_x: float, b_x: float, a_y: float, b_y: float) -> float:
    first, second = np.array([a_x]), np.array([b_x])
    return float(
        _probability_not_below(
            first, second, _x_points(first, second), np.array([a_y]), np.array([b_y])
        )[0]
    )


# --- the integral over u -------------------------------------------------------------------


@pytest.mark.parametrize(
    "parameters",
    [
        (50.0, 60.0, 55.0, 50.0),
        (5000.0, 3000.0, 5010.0, 2990.0),
        (2.0, 2000.0, 3.0, 1500.0),
        (40.0, 60.0, 4000.0, 6100.0),
        (4000.0, 6100.0, 40.0, 60.0),
        (800.0, 5.0, 3.0, 3.0),
        (1.5, 2.5, 2.0, 1.2),
    ],
)
def test_probability_equals_the_integral(parameters: tuple[float, float, float, float]) -> None:
    a_x, b_x, a_y, b_y = parameters
    ends = [beta.ppf(p, a, b) for a, b in ((a_x, b_x), (a_y, b_y)) for p in (1e-15, 1 - 1e-15)]
    inner = [beta.ppf(p, a, b) for a, b in ((a_x, b_x), (a_y, b_y)) for p in (0.001, 0.5, 0.999)]
    reference = quad(
        lambda u: beta.sf(u, a_y, b_y) * beta.pdf(u, a_x, b_x),
        min(ends),
        max(ends),
        points=sorted(set(inner)),
        limit=500,
        epsabs=1e-13,
        epsrel=1e-13,
    )[0]
    assert _not_below(a_x, b_x, a_y, b_y) == pytest.approx(reference, abs=1e-7)


def test_probability_of_two_equal_distributions_is_one_half() -> None:
    pairs = (
        (0.5, 0.5),
        (3.0, 7.0),
        (1e5, 2e5),
        (0.1, 4.0),
        (1e-4, 500.0),
        (1e-8, 5.0),
        (900.0, 1e-6),
    )
    for a, b in pairs:
        assert _not_below(a, b, a, b) == pytest.approx(0.5, abs=1e-7)


def test_probability_for_two_distributions_concentrated_at_an_end() -> None:
    # B = U^(1/a) to first order in a: P(B_Y >= B_X) = a_y / (a_x + a_y); the mirror at 1.
    assert _not_below(1e-6, 300.0, 3e-6, 200.0) == pytest.approx(0.75, abs=1e-4)
    assert _not_below(300.0, 1e-6, 200.0, 3e-6) == pytest.approx(0.25, abs=1e-4)
    assert _not_below(1e-6, 300.0, 200.0, 3e-6) == pytest.approx(1.0, abs=1e-9)
    assert _not_below(300.0, 1e-6, 3e-6, 200.0) == pytest.approx(0.0, abs=1e-9)


def test_probabilities_of_the_two_orders_sum_to_one() -> None:
    for parameters in ((3.0, 4.0, 30.0, 50.0), (200.0, 100.0, 2.0, 1.5), (0.3, 5.0, 0.2, 7.0)):
        a_x, b_x, a_y, b_y = parameters
        total = _not_below(a_x, b_x, a_y, b_y) + _not_below(a_y, b_y, a_x, b_x)
        assert total == pytest.approx(1.0, abs=2e-7)


def test_probability_against_simulation() -> None:
    rng = np.random.default_rng(5)
    for parameters in ((0.3, 5.0, 0.2, 7.0), (0.01, 0.5, 20.0, 30.0), (12.0, 9.0, 11.0, 9.5)):
        a_x, b_x, a_y, b_y = parameters
        share = np.mean(rng.beta(a_y, b_y, 400_000) >= rng.beta(a_x, b_x, 400_000))
        assert _not_below(a_x, b_x, a_y, b_y) == pytest.approx(share, abs=4e-3)


def test_degenerate_parameters_of_form_y() -> None:
    assert _not_below(3.0, 4.0, 0.0, 5.0) == 0.0
    assert _not_below(3.0, 4.0, 5.0, 0.0) == 1.0


# --- the posterior of the distribution functions -------------------------------------------


def test_posterior_parameters_have_the_posterior_mean() -> None:
    base = NormalBase(mean=5.0, sd=2.0)
    posterior = _posterior(X, 7.0, base)
    values = np.array([-1.0, 0.0, 3.0, 3.5, 10.0, 12.0])
    a, b = posterior.parameters(values)
    empirical = np.array([np.sum(X.probabilities[X.scores <= value]) for value in values])
    np.testing.assert_allclose(a + b, 7.0 + X.n)
    np.testing.assert_allclose(
        a / (a + b), (7.0 * base.cdf(values) + X.n * empirical) / (7.0 + X.n)
    )


def test_uniform_mixture_distribution_function() -> None:
    base = UniformMixtureBase(scores=[0, 2, 4], probabilities=[0.2, 0.5, 0.3])
    np.testing.assert_allclose(
        base.cdf([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.5, 5.0, 9.0]),
        [0.0, 0.0, 0.1, 0.2, 0.45, 0.7, 0.925, 1.0, 1.0],
    )
    from_sample = UniformMixtureBase.from_distribution(X)
    np.testing.assert_allclose(from_sample.cdf(X.scores + 0.5), np.cumsum(X.probabilities))
    np.testing.assert_allclose(from_sample.cdf(X.scores), X.percentile_rank(X.scores) / 100)


def test_normal_base_from_a_distribution() -> None:
    base = NormalBase.from_distribution(X, ddof=1)
    assert base.mean == pytest.approx(X.mean)
    assert base.sd == pytest.approx(X.sd(ddof=1))
    assert float(base.cdf(X.mean)) == pytest.approx(0.5)


# --- the posterior of the equating function --------------------------------------------------


def _fit(**changes: Any) -> DirichletProcessEquatingResult:
    arguments: dict[str, Any] = {
        "precision_x": 4.0,
        "precision_y": 6.0,
        "base_x": NormalBase(mean=5.0, sd=2.5),
        "base_y": NormalBase(mean=6.0, sd=2.0),
    }
    arguments.update(changes)
    return dirichlet_process_equate(X, Y, **arguments)


def test_posterior_cdf_against_simulation_of_the_posterior() -> None:
    # F_Y on a fine partition is Dirichlet; e_Y(x) is the first cell end with F_Y >= F_X(x).
    result = _fit()
    rng = np.random.default_rng(11)
    grid = np.linspace(-6.0, 18.0, 481)
    posterior_y = _posterior(Y, result.precision_y, result.base_y)
    a_y, _ = posterior_y.parameters(grid)
    total = result.precision_y + Y.n
    cells = np.diff(np.concatenate([[0.0], a_y, [total]]))
    draws = rng.gamma(np.maximum(cells, 1e-300), size=(40_000, cells.size))
    sums = draws.sum(axis=1, keepdims=True)
    f_y = np.cumsum(draws, axis=1)[:, :-1] / sums
    above_y = np.cumsum(draws[:, ::-1], axis=1)[:, ::-1][:, 1:] / sums  # 1 - F_Y, without rounding
    for score in (0.0, 4.0, 7.0, 10.0):
        a_x, b_x = _posterior(X, result.precision_x, result.base_x).parameters(np.array([score]))
        first, second = rng.gamma(a_x[0], size=(40_000, 1)), rng.gamma(b_x[0], size=(40_000, 1))
        if a_x[0] < b_x[0]:
            simulated = np.mean(f_y >= first / (first + second), axis=0)
        else:
            simulated = np.mean(above_y <= second / (first + second), axis=0)
        np.testing.assert_allclose(result.posterior_cdf(score, grid), simulated, atol=0.012)


def test_jump_at_an_observed_score_is_the_point_mass_of_the_article() -> None:
    # I_u(a, b + 1) - I_u(a + 1, b) = beta(u; a + 1, b + 1) / (a + b + 1), distinct scores.
    scores = np.array([1.0, 2.0, 4.0, 7.0, 8.0])
    sample = ScoreDistribution.from_frequencies(
        scores=range(11), frequencies=np.isin(np.arange(11), scores)
    )
    base = NormalBase(mean=5.0, sd=3.0)
    for precision in (3.0, 1e-9):
        posterior = _posterior(sample, precision, base)
        masses = []
        for u in (0.2, 0.55, 0.9):
            total = 0.0
            for rank, score in enumerate(scores, start=1):
                a_after, b_after = posterior.parameters(np.array([score]))
                a_before, b_before = posterior.parameters(np.array([score - 1e-9]))
                jump = beta.cdf(u, a_before[0], b_before[0]) - beta.cdf(u, a_after[0], b_after[0])
                prior = float(base.cdf(score))
                mass = beta.pdf(
                    u, precision * prior + rank, precision * (1 - prior) + scores.size - rank + 1
                ) / (scores.size + precision)
                assert jump == pytest.approx(mass, abs=1e-6)
                total += mass
            masses.append(total)
        if precision < 1e-6:
            np.testing.assert_allclose(masses, 1.0, atol=1e-6)  # Bayesian bootstrap
        else:
            assert max(masses) < 0.99  # the rest is the continuous part


def test_posterior_mean_is_the_integral_of_the_survival_function() -> None:
    result = _fit()
    grid = np.linspace(-10.0, 22.0, 64_001)
    for row in (0, 5, 10):
        survival = 1.0 - result.posterior_cdf(float(X.scores[row]), grid)
        mean = grid[0] + np.sum((survival[1:] + survival[:-1]) / 2 * np.diff(grid))
        assert result.table["equated"][row] == pytest.approx(mean, abs=2e-3)


def test_quantiles_invert_the_posterior_cdf() -> None:
    result = _fit(credible_level=0.9)
    for row in (1, 6, 9):
        score = float(X.scores[row])
        for column, level in (("lower", 0.05), ("median", 0.5), ("upper", 0.95)):
            value = result.table[column][row]
            assert float(result.posterior_cdf(score, value)) >= level - 1e-7
            assert float(result.posterior_cdf(score, value - 1e-6)) < level + 1e-7
    table = result.table
    assert np.all(table["lower"] <= table["median"]) and np.all(table["median"] <= table["upper"])
    assert np.all(np.diff(table["median"]) >= 0) and np.all(np.diff(table["equated"]) > 0)
    wider = _fit(credible_level=0.99).table
    assert np.all(wider["lower"] <= table["lower"]) and np.all(wider["upper"] >= table["upper"])
    np.testing.assert_allclose(wider["equated"], table["equated"], atol=1e-6)


def test_a_shift_of_form_y_shifts_the_result() -> None:
    shifted = ScoreDistribution.from_frequencies(scores=Y.scores + 3.0, frequencies=Y.frequencies)
    first = _fit().table
    second = dirichlet_process_equate(
        X,
        shifted,
        precision_x=4.0,
        precision_y=6.0,
        base_x=NormalBase(mean=5.0, sd=2.5),
        base_y=NormalBase(mean=9.0, sd=2.0),
    ).table
    for column in ("equated", "median", "lower", "upper"):
        np.testing.assert_allclose(second[column], first[column] + 3.0, atol=1e-6)


# --- Theorem 1: the limits ------------------------------------------------------------------


@pytest.mark.parametrize("method", ["linear", "mean", "equipercentile"])
def test_large_precisions_give_the_classical_methods(method: str) -> None:
    classical = fe.equate(X, Y, method=cast(Any, method)).table["equated"].to_numpy()
    base_x: NormalBase | UniformMixtureBase
    base_y: NormalBase | UniformMixtureBase
    if method == "linear":
        base_x, base_y = NormalBase.from_distribution(X), NormalBase.from_distribution(Y)
    elif method == "mean":
        base_x, base_y = NormalBase(mean=X.mean, sd=2.0), NormalBase(mean=Y.mean, sd=2.0)
    else:
        base_x = UniformMixtureBase.from_distribution(X)
        base_y = UniformMixtureBase.from_distribution(Y)
    errors = []
    for precision in (1e5, 1e6):
        table = dirichlet_process_equate(
            X, Y, precision_x=precision, precision_y=precision, base_x=base_x, base_y=base_y
        ).table
        errors.append(float(np.max(np.abs(table["equated"] - classical))))
        assert np.max(np.abs(table["median"] - classical)) < 300 / precision * 20
        assert np.max(table["upper"] - table["lower"]) < 150 / np.sqrt(precision)
    assert errors[1] < 2e-3
    assert errors[0] / errors[1] == pytest.approx(10.0, rel=0.25)  # O(n / m)


def test_small_precisions_give_the_bayesian_bootstrap() -> None:
    # The posterior is on the observed scores of Y; F is Dirichlet with the counts.
    result = _fit(precision_x=1e-8, precision_y=1e-8)
    # At the highest score F_X is a point mass near 1 whose position depends on the tails of the
    # base distributions, however small the precisions: that row is left out.
    table = result.table.iloc[:-1]
    assert np.all(np.isin(table[["median", "lower", "upper"]].to_numpy(), Y.scores))
    rng = np.random.default_rng(3)
    f_x = np.cumsum(rng.dirichlet(X.frequencies, 60_000), axis=1)
    f_y = np.cumsum(rng.dirichlet(Y.frequencies, 60_000), axis=1)
    f_y[:, -1] = 1.0
    for row in (0, 3, 6, 9):
        equated = Y.scores[np.argmax(f_y >= f_x[:, [row]] - 1e-15, axis=1)]
        assert table["equated"][row] == pytest.approx(equated.mean(), abs=0.02)
        assert table["median"][row] == np.quantile(equated, 0.5, method="inverted_cdf")


def _fit_pair(x: Any, y: Any, **changes: Any) -> DirichletProcessEquatingResult:
    arguments: dict[str, Any] = {
        "precision_x": 2.0,
        "precision_y": 2.0,
        "base_x": NormalBase(5.0, 2.0),
        "base_y": NormalBase(5.0, 2.0),
    }
    arguments.update(changes)
    return dirichlet_process_equate(x, y, **arguments)


# --- errors ---------------------------------------------------------------------------------


def test_arguments_are_checked() -> None:
    with pytest.raises(SpecificationError, match="ScoreDistribution"):
        _fit_pair(X, "y")
    for precision in (0.0, -1.0, float("inf"), float("nan"), "3", True):
        with pytest.raises(SpecificationError, match="precision_x"):
            _fit(precision_x=precision)
    with pytest.raises(SpecificationError, match="base_y"):
        _fit(base_y="normal")
    for level in (0.0, 1.0, 1.5, "0.9"):
        with pytest.raises(SpecificationError, match="credible_level"):
            _fit(credible_level=level)
    with pytest.raises(TypeError):
        dirichlet_process_equate(X, Y)  # type: ignore[call-arg]


def test_base_distributions_are_checked() -> None:
    for arguments in ((float("nan"), 1.0), (0.0, 0.0), (0.0, -1.0), ("0", 1.0)):
        with pytest.raises(SpecificationError):
            NormalBase(*cast(Any, arguments))
    for scores, probabilities in (
        ([0, 1, 3], [0.2, 0.3, 0.5]),
        ([0, 1, 2], [0.2, 0.3, 0.6]),
        ([0, 1, 2], [0.5, -0.1, 0.6]),
        ([0, 1], [1.0]),
        ([2, 1, 0], [0.2, 0.3, 0.5]),
    ):
        with pytest.raises(SpecificationError):
            UniformMixtureBase(scores=scores, probabilities=probabilities)
    with pytest.raises(SpecificationError):
        NormalBase.from_distribution(cast(Any, "x"))


def test_a_degenerate_distribution_function_of_form_x_is_refused() -> None:
    sample = ScoreDistribution.from_frequencies(scores=range(6), frequencies=[0, 0, 3, 4, 5, 0])
    base = UniformMixtureBase(scores=range(6), probabilities=[0, 0, 0.3, 0.3, 0.4, 0])
    with pytest.raises(SpecificationError, match="not defined"):
        dirichlet_process_equate(
            sample, Y, precision_x=2.0, precision_y=2.0, base_x=base, base_y=NormalBase(5.0, 2.0)
        )
    result = _fit()
    assert "NormalBase" in repr(result)
    with pytest.raises(SpecificationError, match="finite"):
        result.posterior_cdf(float("nan"), [1.0])


# --- shape of the result ---------------------------------------------------------------------


def test_result_has_the_members_of_the_other_results() -> None:
    result = _fit()
    table = result.table
    assert list(table.columns) == ["score", "equated", "median", "lower", "upper"]
    np.testing.assert_array_equal(result.scores, X.scores)
    for name in ("equated", "median", "lower", "upper"):
        values = getattr(result, name)
        np.testing.assert_array_equal(values, table[name])
        assert not values.flags.writeable
    table.loc[0, "equated"] = -99.0  # the table is a copy
    assert result.equated[0] != -99.0


def test_transform_at_the_possible_scores_is_the_equated_score() -> None:
    result = _fit()
    rows = [0, 4, 10]
    np.testing.assert_allclose(result.transform(X.scores[rows]), result.equated[rows], atol=1e-12)
    assert result.transform(3.0).shape == ()
    assert result.transform([[3.0, 4.0]]).shape == (1, 2)


def test_transform_between_scores_is_the_posterior_mean() -> None:
    # At any real score the posterior of F_X is a beta distribution, and the function is the
    # integral of the survival function of the equated score.
    result = _fit()
    grid = np.linspace(-10.0, 22.0, 64_001)
    for score in (2.5, 6.25, 11.0, -1.0):
        survival = 1.0 - result.posterior_cdf(score, grid)
        mean = grid[0] + np.sum((survival[1:] + survival[:-1]) / 2 * np.diff(grid))
        assert float(result.transform(score)) == pytest.approx(mean, abs=2e-3)
    values = result.transform(np.linspace(-2.0, 12.0, 29))
    assert np.all(np.diff(values) >= -1e-9)


def test_transform_jumps_at_an_observed_score_with_a_small_precision() -> None:
    # Between two scores only the base distribution moves: with a small precision the function
    # is nearly flat there, and the jump is at the score.
    result = dirichlet_process_equate(
        X,
        Y,
        precision_x=1e-3,
        precision_y=1e-3,
        base_x=NormalBase(4.0, 3.0),
        base_y=NormalBase(5.0, 3.0),
    )
    inside = result.transform([4.01, 4.99])
    across = result.transform([4.99, 5.0])
    assert abs(inside[1] - inside[0]) < 1e-3
    assert across[1] - across[0] > 0.1


def test_transform_is_refused_where_the_function_is_not_defined() -> None:
    base = UniformMixtureBase.from_distribution(X)
    result = dirichlet_process_equate(
        X, Y, precision_x=2.0, precision_y=2.0, base_x=base, base_y=NormalBase(5.0, 3.0)
    )
    with pytest.raises(SpecificationError, match="not defined"):
        result.transform([float(X.scores[0]) - 1.0])
    with pytest.raises(SpecificationError, match="finite"):
        result.transform([float("inf")])
