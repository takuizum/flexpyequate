"""E10 without an R reference: analytic SEED, population invariance, averages and chains.

Theoretical values (DESIGN.md §7, cases T6-T8): exact identities, closed forms, an independent
delta method with numerical derivatives over all cell probabilities, and simulation.
"""

from __future__ import annotations

import itertools
import warnings
from typing import Any

import numpy as np
import pytest

from flexpyequate import (
    BivariateScoreDistribution,
    Bootstrap,
    CircleArc,
    CompositeEquatingResult,
    LevineObserved,
    LevineTrue,
    PopulationInvariance,
    ScoreDistribution,
    average_equatings,
    compose_equatings,
    equate,
    kernel_equate,
    population_invariance,
    presmooth,
    standard_error_of_difference,
)
from flexpyequate.errors import SparseDataWarning, SpecificationError

RNG = np.random.default_rng(20261230)


def _joint(n: int, shift: float, n_x: int = 21, n_v: int = 9) -> BivariateScoreDistribution:
    ability = RNG.normal(shift, 1.0, n)
    first = np.clip(np.round(10 + 3.2 * (0.8 * ability + 0.6 * RNG.normal(size=n))), 0, n_x - 1)
    second = np.clip(np.round(4 + 1.6 * (0.8 * ability + 0.6 * RNG.normal(size=n))), 0, n_v - 1)
    return BivariateScoreDistribution.from_scores(
        first, second, x_scores=np.arange(n_x), y_scores=np.arange(n_v)
    )


XA = _joint(900, 0.0)
YA = _joint(1100, 0.25)
SG = _joint(800, 0.1, n_v=21)
X, Y = XA.x, YA.x

EG_MOMENT = ["identity", "mean", "linear", "circle_arc", CircleArc(arc="symmetric")]
SG_MOMENT = ["identity", "mean", "linear", "circle_arc"]
NEAT_MOMENT = [
    "tucker",
    LevineObserved(anchor="external"),
    LevineTrue(anchor="external"),
    "chained_linear",
    "nominal_weights",
    CircleArc(midpoint="tucker"),
    CircleArc(midpoint="chained_linear"),
]
DESIGNS: dict[str, tuple[tuple[Any, ...], list[Any]]] = {
    "equivalent_groups": ((X, Y), EG_MOMENT),
    "single_group": ((SG,), SG_MOMENT),
    "nonequivalent_groups": ((XA, YA), NEAT_MOMENT),
}
PAIRS = [
    (design, first, second)
    for design, (_, methods) in DESIGNS.items()
    for first, second in itertools.combinations(methods, 2)
]


def _name(method: Any) -> str:
    return method if isinstance(method, str) else repr(method)


def _resample(distribution: Any, probabilities: np.ndarray) -> Any:
    """Return the distribution with other cell probabilities and the same sample size."""
    frequencies = probabilities.reshape(distribution.frequencies.shape) * distribution.n
    if isinstance(distribution, BivariateScoreDistribution):
        return BivariateScoreDistribution.from_frequencies(
            x_scores=distribution.x_scores,
            y_scores=distribution.y_scores,
            frequencies=frequencies,
        )
    return ScoreDistribution.from_frequencies(scores=distribution.scores, frequencies=frequencies)


def _numerical_seed(data: tuple[Any, ...], first: Any, second: Any, **options: Any) -> np.ndarray:
    """Delta method on the cells: numerical derivatives of e1 - e2, multinomial covariance."""

    def difference(samples: tuple[Any, ...]) -> np.ndarray:
        one = equate(*samples, method=first, **options)
        two = equate(*samples, method=second, **options)
        return np.asarray(one.equated - two.equated)

    variance = np.zeros(difference(data).size)
    step = 1e-6
    for position, sample in enumerate(data):
        cells = np.ravel(sample.frequencies) / sample.n
        jacobian = np.zeros((variance.size, cells.size))
        for index in range(cells.size):
            if cells[index] == 0:
                # A cell that was not observed has no sampling variation in the delta method.
                continue
            shifted = []
            for sign in (1.0, -1.0):
                moved = cells.copy()
                moved[index] += sign * step
                samples = list(data)
                samples[position] = _resample(sample, moved)
                shifted.append(difference(tuple(samples)))
            jacobian[:, index] = (shifted[0] - shifted[1]) / (2 * step)
        covariance = (np.diag(cells) - np.outer(cells, cells)) / sample.n
        variance += np.einsum("ik,kl,il->i", jacobian, covariance, jacobian)
    return np.asarray(np.sqrt(variance))


# ----------------------------------------------------------------- T6: analytic SEED
@pytest.mark.parametrize(("design", "first", "second"), PAIRS, ids=lambda value: _name(value)[:40])
def test_analytic_seed_equals_the_delta_method_on_the_cells(
    design: str, first: Any, second: Any
) -> None:
    data = DESIGNS[design][0]
    table = standard_error_of_difference(*data, methods=(first, second))
    reference = _numerical_seed(data, first, second)
    np.testing.assert_allclose(table["seed"], reference, rtol=2e-5, atol=1e-8)
    one = equate(*data, method=first)
    two = equate(*data, method=second)
    np.testing.assert_allclose(table["difference"], one.equated - two.equated, rtol=0, atol=1e-13)
    np.testing.assert_array_equal(table["score"], one.scores)


@pytest.mark.parametrize("design", sorted(DESIGNS))
@pytest.mark.parametrize("kind", ["analytic", "analytic_normal"])
@pytest.mark.parametrize("ddof", [0, 1])
def test_seed_of_a_method_with_itself_and_with_the_identity(
    design: str, kind: Any, ddof: int
) -> None:
    data, methods = DESIGNS[design]
    for method in methods:
        if (
            isinstance(method, CircleArc)
            and method.midpoint is None
            and design != ("equivalent_groups")
        ):
            continue
        same = standard_error_of_difference(
            *data, methods=(method, method), standard_error=kind, ddof=ddof
        )
        np.testing.assert_allclose(same["seed"], 0.0, atol=1e-12)
        np.testing.assert_allclose(same["difference"], 0.0, atol=1e-12)
        if design == "nonequivalent_groups":
            # The identity is not an anchor-test method; the circle arc stands in for it below.
            continue
        against_identity = standard_error_of_difference(
            *data, methods=(method, "identity"), standard_error=kind, ddof=ddof
        )
        see = equate(*data, method=method, standard_error=kind, ddof=ddof).see
        assert see is not None
        np.testing.assert_allclose(against_identity["seed"], see, rtol=1e-12, atol=1e-13)


def test_seed_is_symmetric_and_obeys_the_triangle_inequality() -> None:
    one = standard_error_of_difference(XA, YA, methods=("tucker", "chained_linear"))
    other = standard_error_of_difference(XA, YA, methods=("chained_linear", "tucker"))
    np.testing.assert_allclose(one["seed"], other["seed"], rtol=1e-13)
    np.testing.assert_allclose(one["difference"], -other["difference"], rtol=0, atol=1e-13)
    third = LevineObserved(anchor="external")
    first_leg = standard_error_of_difference(XA, YA, methods=("tucker", third))["seed"]
    second_leg = standard_error_of_difference(XA, YA, methods=(third, "chained_linear"))["seed"]
    assert np.all(one["seed"] <= first_leg + second_leg + 1e-12)


def test_seed_of_linear_against_mean_equating_closed_form() -> None:
    r"""Linear minus mean equating is :math:`(b - 1)(x - \mu_X)` with :math:`b = \sigma_Y/\sigma_X`.

    Delta method by hand, for two independent samples (population moments, ``ddof=0``):
    :math:`\operatorname{Var} = (x - \mu_X)^2 \operatorname{Var}(\hat b) + (b - 1)^2
    \sigma_X^2/N_X - 2 (x - \mu_X)(b - 1) \operatorname{Cov}(\hat b, \hat\mu_X)` with
    :math:`\operatorname{Var}(\hat b) = \frac{b^2}{4}\bigl[\frac{\mu_4(X) - \sigma_X^4}{N_X
    \sigma_X^4} + \frac{\mu_4(Y) - \sigma_Y^4}{N_Y \sigma_Y^4}\bigr]` and
    :math:`\operatorname{Cov}(\hat b, \hat\mu_X) = -\frac{b\,\mu_3(X)}{2 \sigma_X^2 N_X}`.
    """

    def central(distribution: ScoreDistribution, order: int) -> float:
        deviation = distribution.scores - distribution.mean
        return float(distribution.probabilities @ deviation**order)

    var_x, var_y = central(X, 2), central(Y, 2)
    slope = np.sqrt(var_y / var_x)
    var_slope = (
        slope**2
        / 4
        * (
            (central(X, 4) - var_x**2) / (X.n * var_x**2)
            + (central(Y, 4) - var_y**2) / (Y.n * var_y**2)
        )
    )
    cov_slope_mean = -slope * central(X, 3) / (2 * var_x * X.n)
    deviation = X.scores - X.mean
    variance = (
        deviation**2 * var_slope
        + (slope - 1) ** 2 * var_x / X.n
        - 2 * deviation * (slope - 1) * cov_slope_mean
    )
    table = standard_error_of_difference(X, Y, methods=("linear", "mean"))
    np.testing.assert_allclose(table["seed"], np.sqrt(variance), rtol=1e-12)


def test_moment_and_cell_versions_agree_and_equipercentile_variance_closed_form() -> None:
    """Equipercentile against the identity: the variance written out in DESIGN.md §4.12."""
    table = standard_error_of_difference(X, Y, methods=("equipercentile", "identity"))
    rank = X.percentile_rank(X.scores) / 100
    below_x = np.concatenate(([0.0], X.cumulative[:-1]))
    cumulative_y = np.concatenate(([0.0], Y.cumulative))
    index = np.searchsorted(Y.cumulative, rank, side="right")
    inside = (rank > 0) & (index < Y.scores.size)
    index = np.minimum(index, Y.scores.size - 1)
    below_y = cumulative_y[index]
    step = Y.probabilities[index]
    with np.errstate(divide="ignore", invalid="ignore"):
        variance = (
            (below_x + X.probabilities / 4 - rank**2) / X.n
            + (below_y - rank**2 + (rank - below_y) ** 2 / step) / Y.n
        ) / step**2
    expected = np.where(inside, np.sqrt(np.maximum(variance, 0.0)), 0.0)
    np.testing.assert_allclose(table["seed"], expected, rtol=1e-10, atol=1e-12)
    # Lord's (1982) formula has p(1 - p) in the term of form X, which is larger.
    lord = equate(X, Y, method="equipercentile", standard_error="analytic").see
    assert lord is not None
    assert np.all(table["seed"].to_numpy() <= lord + 1e-12)
    assert np.any(table["seed"].to_numpy() < lord - 1e-4)
    # The numerical delta method on the cells gives the same (away from kinks of the function).
    reference = _numerical_seed((X, Y), "equipercentile", "identity")
    keep = inside & (X.probabilities > 0.01)
    np.testing.assert_allclose(table["seed"][keep], reference[keep], rtol=1e-4)


@pytest.mark.parametrize("other", ["mean", "linear", "circle_arc"])
def test_seed_of_equipercentile_against_a_moment_method(other: Any) -> None:
    table = standard_error_of_difference(X, Y, methods=("equipercentile", other), ddof=1)
    reference = _numerical_seed((X, Y), "equipercentile", other, ddof=1)
    keep = (X.percentile_rank(X.scores) > 3) & (X.percentile_rank(X.scores) < 97)
    # ddof=1: the numerical derivative holds N fixed, as the chain rule of the library does.
    np.testing.assert_allclose(table["seed"][keep], reference[keep], rtol=2e-4)


def test_analytic_seed_agrees_with_simulation() -> None:
    """Standard deviation of the difference over samples from known populations."""
    rng = np.random.default_rng(7)
    # Populations in which no equipercentile equivalent lies close to a boundary between two
    # scores of form Y, where the function has a kink and the delta method is poor.
    p_x = np.array([0.05, 0.10, 0.20, 0.30, 0.20, 0.10, 0.05])
    p_y = np.array([0.04, 0.08, 0.18, 0.28, 0.24, 0.12, 0.06])
    scores = np.arange(7.0)
    n_x, n_y, n_samples = 2000, 2000, 4000

    def form(counts: np.ndarray) -> ScoreDistribution:
        return ScoreDistribution.from_frequencies(scores=scores, frequencies=counts)

    population = (form(p_x * n_x), form(p_y * n_y))
    pairs: list[Any] = [
        ("linear", "mean"),
        ("linear", "equipercentile"),
        ("circle_arc", "equipercentile"),
    ]
    differences = np.empty((len(pairs), n_samples, scores.size))
    for sample in range(n_samples):
        data = (
            form(rng.multinomial(n_x, p_x).astype(float)),
            form(rng.multinomial(n_y, p_y).astype(float)),
        )
        equated = {
            method: equate(*data, method=method).equated
            for method in ("linear", "mean", "equipercentile", "circle_arc")
        }
        for position, (first, second) in enumerate(pairs):
            differences[position, sample] = equated[first] - equated[second]
    for position, pair in enumerate(pairs):
        table = standard_error_of_difference(*population, methods=pair)
        simulated = differences[position].std(axis=0, ddof=1)
        # Relative Monte Carlo error of a standard deviation: about 1 / sqrt(2 * 4000) = 1.1 %.
        # Near the mean the first-order term of linear minus mean equating vanishes, and the
        # simulated value is the second-order remainder: absolute tolerance 1e-3.
        np.testing.assert_allclose(table["seed"], simulated, rtol=0.06, atol=1e-3)


@pytest.mark.parametrize(
    ("design", "first", "second"),
    [
        ("equivalent_groups", "linear", "mean"),
        ("equivalent_groups", "linear", "equipercentile"),
        ("single_group", "linear", "mean"),
        ("nonequivalent_groups", "tucker", "chained_linear"),
    ],
)
def test_bootstrap_seed_agrees_with_the_analytic_one(design: str, first: Any, second: Any) -> None:
    data = DESIGNS[design][0]
    analytic = standard_error_of_difference(*data, methods=(first, second))
    bootstrap = standard_error_of_difference(
        *data, methods=(first, second), standard_error=Bootstrap(rng=11, n_replications=3000)
    )
    form_x = data[0] if isinstance(data[0], ScoreDistribution) else data[0].x
    rank = form_x.percentile_rank(form_x.scores)
    keep = (rank > 5) & (rank < 95)
    # Equipercentile equating has kinks, where the delta method is less accurate; near the mean
    # the first-order SEED of two linear functions vanishes (absolute tolerance).
    rtol = 0.2 if "equipercentile" in (first, second) else 0.12
    np.testing.assert_allclose(
        bootstrap["seed"][keep], analytic["seed"][keep], rtol=rtol, atol=5e-3
    )
    np.testing.assert_allclose(bootstrap["difference"], analytic["difference"], atol=1e-13)


def test_bootstrap_seed_is_reproducible_and_uses_the_same_samples() -> None:
    settings: dict[str, Any] = {"methods": ("linear", "equipercentile")}
    one = standard_error_of_difference(
        X, Y, standard_error=Bootstrap(rng=5, n_replications=200), **settings
    )
    two = standard_error_of_difference(
        X, Y, standard_error=Bootstrap(rng=5, n_replications=200), **settings
    )
    np.testing.assert_array_equal(one["seed"], two["seed"])
    # The samples are those of equate() with the same seed: a method against the identity
    # gives the bootstrap standard error of equating.
    against_identity = standard_error_of_difference(
        X,
        Y,
        methods=("equipercentile", "identity"),
        standard_error=Bootstrap(rng=5, n_replications=200),
    )
    see = equate(
        X, Y, method="equipercentile", standard_error=Bootstrap(rng=5, n_replications=200)
    ).see
    assert see is not None
    np.testing.assert_allclose(against_identity["seed"], see, rtol=1e-12)
    same = standard_error_of_difference(
        XA,
        YA,
        methods=("frequency_estimation", "frequency_estimation"),
        standard_error=Bootstrap(rng=5, n_replications=50),
    )
    np.testing.assert_array_equal(same["seed"], 0.0)


def test_seed_with_a_common_synthetic_weight() -> None:
    table = standard_error_of_difference(
        XA, YA, methods=("tucker", "nominal_weights"), synthetic_weight=1.0
    )
    reference = _numerical_seed((XA, YA), "tucker", "nominal_weights", synthetic_weight=1.0)
    np.testing.assert_allclose(table["seed"], reference, rtol=2e-5, atol=1e-8)


def test_seed_refusals() -> None:
    with pytest.raises(SpecificationError, match="pair"):
        standard_error_of_difference(X, Y, methods=("linear",))  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="pair"):
        standard_error_of_difference(X, Y, methods="linear")  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="Bootstrap"):
        standard_error_of_difference(XA, YA, methods=("tucker", "frequency_estimation"))
    with pytest.raises(SpecificationError, match="Bootstrap"):
        standard_error_of_difference(XA, YA, methods=("tucker", "braun_holland"))
    with pytest.raises(SpecificationError, match="Bootstrap"):
        standard_error_of_difference(SG, methods=("linear", "equipercentile"))
    with pytest.raises(SpecificationError, match="Bootstrap"):
        standard_error_of_difference(
            X, Y, methods=("linear", "equipercentile"), standard_error="analytic_normal"
        )
    with pytest.raises(SpecificationError, match="Unknown standard_error"):
        standard_error_of_difference(
            X,
            Y,
            methods=("linear", "mean"),
            standard_error="bootstrap",  # type: ignore[arg-type]
        )
    with pytest.raises(SpecificationError):
        standard_error_of_difference(X, Y, methods=("linear", "tucker"))
    with pytest.raises(SpecificationError, match="design"):
        standard_error_of_difference(X, Y, methods=("linear", "mean"), design="single_group")


# ----------------------------------------------------------------- bootstrap bias and RMSE
def test_bootstrap_bias_and_rmse_identities() -> None:
    criterion = equate(X, Y, method="equipercentile").equated
    replications = 300
    result = equate(
        X,
        Y,
        method="linear",
        standard_error=Bootstrap(rng=3, n_replications=replications, criterion=criterion),
    )
    assert result.bootstrap_mean is not None and result.see is not None
    assert result.bootstrap_bias is not None and result.bootstrap_rmse is not None
    np.testing.assert_allclose(result.bootstrap_bias, result.bootstrap_mean - criterion, atol=1e-13)
    np.testing.assert_allclose(
        result.bootstrap_rmse**2,
        result.bootstrap_bias**2 + (replications - 1) / replications * result.see**2,
        rtol=1e-11,
    )
    # Without a criterion: the function estimated from the whole sample.
    default = equate(X, Y, method="linear", standard_error=Bootstrap(rng=3, n_replications=300))
    assert default.bootstrap_bias is not None and default.bootstrap_mean is not None
    np.testing.assert_allclose(
        default.bootstrap_bias, default.bootstrap_mean - default.equated, atol=1e-13
    )
    np.testing.assert_array_equal(default.see, result.see)
    assert not result.bootstrap_bias.flags.writeable
    analytic = equate(X, Y, method="linear", standard_error="analytic")
    assert analytic.bootstrap_bias is None and analytic.bootstrap_rmse is None


def test_bootstrap_criterion_refusals() -> None:
    with pytest.raises(SpecificationError, match="criterion"):
        Bootstrap(rng=1, criterion=[1.0, np.nan])
    with pytest.raises(SpecificationError, match="criterion"):
        Bootstrap(rng=1, criterion="abc")
    with pytest.raises(SpecificationError, match="criterion"):
        Bootstrap(rng=1, criterion=[[1.0, 2.0]])
    with pytest.raises(SpecificationError, match="possible scores"):
        equate(X, Y, method="linear", standard_error=Bootstrap(rng=1, criterion=[1.0, 2.0]))
    assert Bootstrap(rng=1, criterion=np.array([1, 2])).criterion == (1.0, 2.0)


# ----------------------------------------------------------------- T7: population invariance
def _normal_form(mean: float, sd: float, n: float) -> ScoreDistribution:
    scores = np.arange(41.0)
    density = np.exp(-0.5 * ((scores - mean) / sd) ** 2)
    return ScoreDistribution.from_frequencies(
        scores=scores, frequencies=n * density / density.sum()
    )


def _mix(parts: list[ScoreDistribution]) -> ScoreDistribution:
    return ScoreDistribution.from_frequencies(
        scores=parts[0].scores, frequencies=np.sum([part.frequencies for part in parts], axis=0)
    )


def _parallel_linear(
    total: Any, x_parts: list[ScoreDistribution], y_parts: list[ScoreDistribution]
) -> list[Any]:
    """Subgroup functions with the slope of the whole population: mean equating, rescaled."""
    slope = total.slope
    groups = []
    for x_part, y_part in zip(x_parts, y_parts, strict=True):
        intercept = y_part.mean - slope * x_part.mean
        # A linear function with a given slope and intercept: the weighted average of the
        # subgroup's mean equating (slope 1) is not it, so the equated scores are replaced.
        base = equate(x_part, y_part, method="mean")
        groups.append(_Replaced(base, intercept + slope * base.scores))
    return groups


class _Replaced:
    """An equating result with other equated scores (same scores and distributions)."""

    def __new__(cls, result: Any, equated: np.ndarray) -> Any:
        from dataclasses import replace

        return replace(result, equated=equated, slope=None, intercept=None)


@pytest.mark.parametrize("n_groups", [2, 3])
def test_invariance_parallel_linear_closed_form(n_groups: int) -> None:
    """Dorans & Holland (2000), theorem 2: RMSD(x) is constant and equals REMSD."""
    means_x, means_y = [17.0, 22.0, 25.0][:n_groups], [16.0, 23.5, 24.0][:n_groups]
    sizes = [1200.0, 800.0, 500.0][:n_groups]
    x_parts = [_normal_form(mean, 5.0, n) for mean, n in zip(means_x, sizes, strict=True)]
    y_parts = [_normal_form(mean, 5.5, n) for mean, n in zip(means_y, sizes, strict=True)]
    x_total, y_total = _mix(x_parts), _mix(y_parts)
    total = equate(x_total, y_total, method="linear")
    result = population_invariance(total, _parallel_linear(total, x_parts, y_parts))
    weights = np.array(sizes) / sum(sizes)
    standardized = np.array(
        [
            (y_part.mean - y_total.mean) / y_total.sd()
            - (x_part.mean - x_total.mean) / x_total.sd()
            for x_part, y_part in zip(x_parts, y_parts, strict=True)
        ]
    )
    expected = float(np.sqrt(weights @ standardized**2))
    np.testing.assert_allclose(result.rmsd, expected, rtol=1e-12)
    assert result.remsd == pytest.approx(expected, rel=1e-12)
    np.testing.assert_allclose(result.weights, weights, rtol=1e-14)
    if n_groups == 2:
        two = np.sqrt(weights[0] * weights[1]) * abs(
            (y_parts[0].mean - y_parts[1].mean) / y_total.sd()
            - (x_parts[0].mean - x_parts[1].mean) / x_total.sd()
        )
        assert result.remsd == pytest.approx(two, rel=1e-12)


def test_invariance_by_hand_and_zero() -> None:
    x_1, y_1 = _normal_form(18, 5, 600), _normal_form(19, 5, 600)
    x_2, y_2 = _normal_form(23, 6, 400), _normal_form(22, 5, 400)
    total = equate(_mix([x_1, x_2]), _mix([y_1, y_2]), method="equipercentile")
    groups = [
        equate(x_1, y_1, method="equipercentile"),
        equate(x_2, y_2, method="equipercentile"),
    ]
    result = population_invariance(total, groups, weights=[0.3, 0.7])
    assert isinstance(result, PopulationInvariance)
    mean_square = (
        0.3 * (groups[0].equated - total.equated) ** 2
        + 0.7 * (groups[1].equated - total.equated) ** 2
    )
    np.testing.assert_allclose(result.rmsd, np.sqrt(mean_square) / total.y.sd(), rtol=1e-13)
    assert result.remsd == pytest.approx(
        np.sqrt(total.x.probabilities @ mean_square) / total.y.sd(), rel=1e-13
    )
    np.testing.assert_allclose(result.differences[1], groups[1].equated - total.equated)
    assert list(result.table.columns) == ["score", "rmsd"]
    assert "remsd" in repr(result)
    sample = population_invariance(total, groups, weights=[0.3, 0.7], ddof=1)
    assert sample.remsd == pytest.approx(
        result.remsd * total.y.sd() / total.y.sd(ddof=1), rel=1e-13
    )
    same = population_invariance(total, [total, total])
    np.testing.assert_array_equal(same.rmsd, 0.0)
    assert same.remsd == 0.0
    np.testing.assert_allclose(same.weights, [0.5, 0.5])


def test_invariance_with_kernel_equating_and_refusals() -> None:
    x_1, y_1 = _normal_form(18, 5, 600), _normal_form(19, 5, 600)
    x_2, y_2 = _normal_form(23, 6, 400), _normal_form(22, 5, 400)
    x_total, y_total = _mix([x_1, x_2]), _mix([y_1, y_2])
    total = kernel_equate(presmooth(x_total, degree=4), presmooth(y_total, degree=4))
    groups = [
        kernel_equate(presmooth(x_1, degree=3), presmooth(y_1, degree=3)),
        kernel_equate(presmooth(x_2, degree=3), presmooth(y_2, degree=3)),
    ]
    result = population_invariance(total, groups)
    assert result.remsd > 0
    np.testing.assert_allclose(result.weights, [0.6, 0.4])
    linear = equate(x_total, y_total, method="linear")
    with pytest.raises(SpecificationError, match="at least one"):
        population_invariance(linear, [])
    with pytest.raises(SpecificationError, match="sequence"):
        population_invariance(linear, linear)  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="sum to 1"):
        population_invariance(linear, [linear, linear], weights=[0.5, 0.6])
    with pytest.raises(SpecificationError, match="non-negative"):
        population_invariance(linear, [linear, linear], weights=[1.5, -0.5])
    with pytest.raises(SpecificationError, match="one value per subgroup"):
        population_invariance(linear, [linear, linear], weights=[1.0])
    with pytest.raises(SpecificationError, match="ddof"):
        population_invariance(linear, [linear], ddof=2)
    with pytest.raises(SpecificationError, match="same possible scores"):
        population_invariance(linear, [equate(X, Y, method="linear")])
    with pytest.raises(SpecificationError, match="design"):
        population_invariance(equate(XA, YA, method="tucker"), [equate(XA, YA, method="tucker")])
    with pytest.raises(SpecificationError, match="result of equate"):
        population_invariance(linear, [average_equatings([linear])])  # type: ignore[list-item]


# ----------------------------------------------------------------- T8: averages and chains
def test_average_of_linear_functions_and_identity_weight() -> None:
    linear = equate(X, Y, method="linear")
    mean = equate(X, Y, method="mean")
    identity = equate(X, Y, method="identity")
    average = average_equatings([linear, mean, identity], weights=[0.5, 0.3, 0.2])
    assert isinstance(average, CompositeEquatingResult)
    assert average.kind == "average"
    assert average.slope is not None and average.intercept is not None
    assert linear.slope is not None and linear.intercept is not None
    assert mean.intercept is not None
    assert average.slope == pytest.approx(0.5 * linear.slope + 0.3 + 0.2, rel=1e-14)
    assert average.intercept == pytest.approx(
        0.5 * linear.intercept + 0.3 * mean.intercept, rel=1e-13
    )
    np.testing.assert_allclose(
        average.equated, average.intercept + average.slope * X.scores, rtol=0, atol=1e-12
    )
    points = np.array([-1.0, 2.5, 7.25, 30.0])
    np.testing.assert_allclose(
        average.transform(points), average.intercept + average.slope * points, atol=1e-12
    )
    # The synthetic function of E8 is the average with the identity.
    for method in ("linear", "equipercentile", "circle_arc"):
        result = equate(X, Y, method=method)
        synthetic = equate(X, Y, method=method, identity_weight=0.3)
        averaged = average_equatings([identity, result], weights=[0.3, 0.7])
        np.testing.assert_allclose(averaged.equated, synthetic.equated, rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            averaged.transform(points), synthetic.transform(points), rtol=0, atol=1e-12
        )
    equal = average_equatings([linear, mean])
    assert equal.weights == (0.5, 0.5)
    np.testing.assert_allclose(equal.equated, (linear.equated + mean.equated) / 2, atol=1e-13)
    mixed = average_equatings([linear, equate(X, Y, method="equipercentile")])
    assert mixed.slope is None and mixed.intercept is None
    assert list(mixed.table.columns) == ["score", "equated"]
    assert not mixed.equated.flags.writeable
    assert "average" in repr(mixed)


def test_chain_of_linear_functions_identity_and_nesting() -> None:
    form_z = _normal_form(15, 4, 900)
    wide_x, wide_y = _normal_form(20, 6, 1000), _normal_form(22, 5, 1000)
    first = equate(wide_x, wide_y, method="linear")
    second = equate(wide_y, form_z, method="linear")
    chain = compose_equatings([first, second])
    assert chain.kind == "chain" and chain.weights is None
    assert first.slope is not None and first.intercept is not None
    assert second.slope is not None and second.intercept is not None
    assert chain.slope == pytest.approx(second.slope * first.slope, rel=1e-14)
    assert chain.intercept == pytest.approx(
        second.intercept + second.slope * first.intercept, rel=1e-13
    )
    np.testing.assert_allclose(chain.equated, second.transform(first.equated), atol=1e-13)
    points = np.array([0.5, 11.3, 39.0])
    np.testing.assert_allclose(
        chain.transform(points), second.transform(first.transform(points)), atol=1e-13
    )
    # A chain with the identity changes nothing; a chain there and back by linear equating is
    # the identity (linear equating is symmetric).
    equipercentile = equate(wide_x, wide_y, method="equipercentile")
    with_identity = compose_equatings([equipercentile, equate(wide_y, wide_y, method="identity")])
    np.testing.assert_array_equal(with_identity.equated, equipercentile.equated)
    assert with_identity.slope is None
    back = compose_equatings([first, equate(wide_y, wide_x, method="linear")])
    np.testing.assert_allclose(back.equated, wide_x.scores, atol=1e-10)
    # Composites nest: a chain of a chain, an average of chains.
    third = equate(form_z, wide_x, method="mean")
    nested = compose_equatings([chain, third])
    flat = compose_equatings([first, second, third])
    np.testing.assert_allclose(nested.equated, flat.equated, atol=1e-12)
    np.testing.assert_array_equal(nested.target_scores, wide_x.scores)
    averaged = average_equatings([chain, compose_equatings([equipercentile, second])])
    np.testing.assert_allclose(
        averaged.transform(points),
        (chain.transform(points) + second.transform(equipercentile.transform(points))) / 2,
        atol=1e-12,
    )
    kernel = kernel_equate(presmooth(wide_x, degree=3), presmooth(wide_y, degree=3))
    with_kernel = compose_equatings([kernel, second])
    np.testing.assert_allclose(with_kernel.equated, second.transform(kernel.equated), atol=1e-12)


def test_composite_refusals() -> None:
    linear = equate(X, Y, method="linear")
    other = equate(_normal_form(20, 6, 100), _normal_form(22, 5, 100), method="linear")
    with pytest.raises(SpecificationError, match="at least 2"):
        compose_equatings([linear])
    with pytest.raises(SpecificationError, match="at least 1"):
        average_equatings([])
    with pytest.raises(SpecificationError, match="sequence"):
        average_equatings(linear)  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="must hold results"):
        average_equatings([linear, "linear"])  # type: ignore[list-item]
    with pytest.raises(SpecificationError, match="same possible scores of form X"):
        average_equatings([linear, other])
    with pytest.raises(SpecificationError, match="sum to 1"):
        average_equatings([linear, linear], weights=[1, 1])
    with pytest.raises(SpecificationError, match="non-negative"):
        average_equatings([linear, linear], weights=[2, -1])
    with pytest.raises(SpecificationError, match="one value per function"):
        average_equatings([linear, linear], weights=[1.0])
    with pytest.raises(SpecificationError, match="other possible scores"):
        compose_equatings([linear, other])
    shorter = equate(X, _normal_form(20, 6, 100), method="linear")
    with pytest.raises(SpecificationError, match="same possible scores of form Y"):
        average_equatings([linear, shorter])


def test_sparse_bootstrap_warning_reaches_the_caller() -> None:
    tiny_x = ScoreDistribution.from_frequencies(scores=range(4), frequencies=[1, 0, 0, 1])
    tiny_y = ScoreDistribution.from_frequencies(scores=range(4), frequencies=[1, 1, 0, 1])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        standard_error_of_difference(
            tiny_x,
            tiny_y,
            methods=("linear", "mean"),
            standard_error=Bootstrap(rng=1, n_replications=60),
        )
    assert any(issubclass(item.category, SparseDataWarning) for item in caught)
    assert all("test_evaluation" in str(item.filename) for item in caught)


def test_composite_transform_outside_the_score_range_follows_the_components() -> None:
    """Issue #7: an average or a chain treats scores outside the range as its components do."""
    x = ScoreDistribution.from_frequencies(scores=range(5), frequencies=[4, 6, 6, 3, 1])
    y = ScoreDistribution.from_frequencies(scores=range(5), frequencies=[2, 4, 6, 4, 4])
    linear = equate(x, y, method="linear")
    equipercentile = equate(x, y, method="equipercentile")
    outside = np.array([-3.0, 9.0])
    back = equate(y, x, method="linear")
    assert linear.slope is not None and linear.intercept is not None
    assert back.slope is not None and back.intercept is not None
    average = average_equatings([linear, equipercentile], weights=[0.25, 0.75])
    expected = 0.25 * (linear.intercept + linear.slope * outside) + 0.75 * np.array([-0.5, 4.5])
    np.testing.assert_allclose(average.transform(outside), expected, rtol=1e-14)
    chain = compose_equatings([equipercentile, back])
    np.testing.assert_allclose(
        chain.transform(outside), back.intercept + back.slope * np.array([-0.5, 4.5]), rtol=1e-14
    )
