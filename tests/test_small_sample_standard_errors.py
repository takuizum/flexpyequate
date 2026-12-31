"""Analytic standard errors of the small-sample methods.

R has no reference for these (``equate`` returns no standard error for the nominal weights
method, circle-arc equating or composites), so they are validated against theory: closed forms,
an independent delta method with numerical derivatives over all cell probabilities, limits, and
simulation from known populations (DESIGN §7, cases T1-T3).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from flexpyequate import (
    BivariateScoreDistribution,
    Bootstrap,
    CircleArc,
    CircleArcDetails,
    ScoreDistribution,
    equate,
)
from flexpyequate._small_sample import ArcForm, circle_arc
from flexpyequate.distributions import FloatArray
from flexpyequate.errors import SparseDataWarning, SpecificationError

from ._reference import equate_flat, with_method_object

ARCS: tuple[ArcForm, ...] = ("simplified", "symmetric")
N_X, N_Y, N_SINGLE, N_1, N_2 = 300.0, 250.0, 200.0, 120.0, 150.0


# ----------------------------------------------------------------- populations
def _joint(n_rows: int, n_columns: int, correlation: float, seed: int) -> FloatArray:
    """Joint probabilities of two positively related scores, every cell positive."""
    rng = np.random.default_rng(seed)
    rows = np.arange(n_rows)[:, None] / (n_rows - 1) - 0.55
    columns = np.arange(n_columns)[None, :] / (n_columns - 1) - 0.5
    density = np.exp(-(rows**2 + columns**2 - 2 * correlation * rows * columns) / 0.08)
    density = density * rng.uniform(0.5, 1.5, size=density.shape)
    return np.asarray(density / density.sum(), dtype=np.float64)


def _margins() -> tuple[FloatArray, FloatArray]:
    rng = np.random.default_rng(7)
    return rng.dirichlet(np.full(21, 3.0)), rng.dirichlet(np.full(26, 3.0))


def _form(probabilities: FloatArray, n: float) -> ScoreDistribution:
    return ScoreDistribution.from_frequencies(
        scores=np.arange(probabilities.size, dtype=float), frequencies=probabilities * n
    )


def _table(probabilities: FloatArray, n: float) -> BivariateScoreDistribution:
    return BivariateScoreDistribution.from_frequencies(
        x_scores=np.arange(probabilities.shape[0], dtype=float),
        y_scores=np.arange(probabilities.shape[1], dtype=float),
        frequencies=probabilities * n,
    )


def _anchor_tables() -> tuple[FloatArray, FloatArray]:
    first = _joint(21, 9, 0.8, 1)
    second = _joint(26, 9, 0.75, 2) * np.linspace(0.6, 1.4, 9)[None, :]
    return first, np.asarray(second / second.sum(), dtype=np.float64)


def _multinomial_delta_se(
    tables: list[FloatArray], sizes: list[float], equated: Callable[[list[FloatArray]], FloatArray]
) -> FloatArray:
    """Delta method written out: numerical derivatives with respect to every cell probability.

    For each independent sample with cell probabilities ``p`` and size ``n``,
    ``Var = [sum p g^2 - (sum p g)^2] / n`` with ``g`` the derivative of the equated score.
    """
    base = equated(tables)
    variance = np.zeros_like(base)
    for index, (table, n) in enumerate(zip(tables, sizes, strict=True)):
        cells = table.ravel()
        jacobian = np.zeros((base.size, cells.size))
        for cell in range(cells.size):
            step = min(1e-6, cells[cell] / 2)
            up = [item.copy() for item in tables]
            down = [item.copy() for item in tables]
            up[index].ravel()[cell] += step
            down[index].ravel()[cell] -= step
            jacobian[:, cell] = (equated(up) - equated(down)) / (2 * step)
        mean = jacobian @ cells
        variance += ((jacobian**2) @ cells - mean**2) / n
    return np.asarray(np.sqrt(variance), dtype=np.float64)


def _see(*inputs: Any, **options: Any) -> FloatArray:
    options.setdefault("standard_error", "analytic")
    result = equate_flat(*inputs, **with_method_object(options))
    assert result.see is not None
    return np.asarray(result.see)


# ----------------------------------------------------------------- derivative of the arc
@pytest.mark.parametrize("form", ARCS)
@pytest.mark.parametrize("middle", [(12.3, 14.9), (12.3, 13.2), (20.0, 26.0), (4.0, 3.5)])
def test_midpoint_gradient_matches_finite_differences(
    form: ArcForm, middle: tuple[float, float]
) -> None:
    low, high = (0.0, 0.0), (30.0, 35.0)
    values = np.array([-2.0, 0.0, 1.0, 5.0, 12.3, 20.0, 29.0, 30.0, 33.0])
    gradient = circle_arc(low, middle, high, form).midpoint_gradient(values)
    step = 1e-6
    for column, (dx, dy) in enumerate([(step, 0.0), (0.0, step)]):
        up = circle_arc(low, (middle[0] + dx, middle[1] + dy), high, form)(values)
        down = circle_arc(low, (middle[0] - dx, middle[1] - dy), high, form)(values)
        np.testing.assert_allclose(gradient[:, column], (up - down) / (2 * step), atol=1e-6)
    # The end points are fixed, and outside them the function is the line.
    assert not gradient[[0, 1, 7, 8]].any()


@given(
    fraction=st.floats(min_value=0.15, max_value=0.85),
    offset=st.floats(min_value=-3.0, max_value=3.0).filter(lambda value: abs(value) > 1e-2),
    y_high=st.floats(min_value=10.0, max_value=60.0),
    form=st.sampled_from(ARCS),
)
@settings(max_examples=200, deadline=None)
def test_midpoint_gradient_at_the_middle_point(
    fraction: float, offset: float, y_high: float, form: ArcForm
) -> None:
    """The arc passes through the middle point: de/dy_M = 1 and de/dx_M = -e'(x_M) there."""
    low, high = (0.0, 0.0), (40.0, y_high)
    middle = (40.0 * fraction, y_high * fraction + offset)
    function = circle_arc(low, middle, high, form)
    at_middle = function.midpoint_gradient(np.array([middle[0]]))[0]
    step = 1e-5
    derivative = (
        function(np.array([middle[0] + step]))[0] - function(np.array([middle[0] - step]))[0]
    ) / (2 * step)
    assert at_middle[1] == pytest.approx(1.0, abs=1e-9)
    assert at_middle[0] == pytest.approx(-derivative, abs=1e-5)


@pytest.mark.parametrize("form", ARCS)
def test_midpoint_gradient_is_continuous_at_the_line(form: ArcForm) -> None:
    """On the line the gradient is the limit (x_H - x)(x - x_L) / [(x_H - x_M)(x_M - x_L)]."""
    low, high = (0.0, 2.0), (30.0, 38.0)
    values = np.linspace(0.0, 30.0, 13)
    on_line = circle_arc(low, (12.0, 16.4), high, form)
    assert on_line.center is None
    limit = on_line.midpoint_gradient(values)
    weight = (30.0 - values) * values / (18.0 * 12.0)
    np.testing.assert_allclose(limit[:, 1], weight, atol=1e-14)
    np.testing.assert_allclose(limit[:, 0], -1.2 * weight, atol=1e-14)
    near = circle_arc(low, (12.0, 16.4 + 1e-4), high, form).midpoint_gradient(values)
    np.testing.assert_allclose(near, limit, atol=1e-4)


# ----------------------------------------------------------------- closed forms
@pytest.mark.parametrize("weight", [0.5, 1.0, 0.2])
@pytest.mark.parametrize("ddof", [0, 1])
def test_nominal_weights_standard_error_is_the_variance_of_a_sum_of_means(
    weight: float, ddof: int
) -> None:
    r"""e(x) = x - [mean_1(X) - c mean_1(V)] + [mean_2(Y) - c mean_2(V)], c = w_2 g_1 + w_1 g_2.

    The function is linear in the four sample means, so its variance is exact:
    sum over the two samples of [var(T) - 2 c cov(T, V) + c^2 var(V)] / N.
    """
    first, second = _anchor_tables()
    items = (20.0, 25.0, 8.0)
    constant = (1 - weight) * items[0] / items[2] + weight * items[1] / items[2]

    def variance_of_mean(table: FloatArray, n: float) -> float:
        total = np.arange(table.shape[0])[:, None] - constant * np.arange(table.shape[1])[None, :]
        mean = float((table * total).sum())
        return float((table * (total - mean) ** 2).sum()) * n / (n - ddof) / n

    expected = np.sqrt(variance_of_mean(first, N_1) + variance_of_mean(second, N_2))
    for standard_error in ("analytic", "analytic_normal"):
        see = _see(
            _table(first, N_1),
            _table(second, N_2),
            method="nominal_weights",
            synthetic_weight=weight,
            n_items=items,
            ddof=ddof,
            standard_error=standard_error,
        )
        np.testing.assert_allclose(see, expected, rtol=1e-12)


@pytest.mark.parametrize("form", ARCS)
def test_circle_arc_equivalent_groups_closed_form(form: ArcForm) -> None:
    """SE^2 = (de/dx_M)^2 var(X)/N_X + (de/dy_M)^2 var(Y)/N_Y, zero at the fixed end points."""
    p_x, p_y = _margins()
    x, y = _form(p_x, N_X), _form(p_y, N_Y)
    result = equate(x, y, method=CircleArc(arc=form), ddof=0, standard_error="analytic")
    assert result.see is not None and isinstance(result.details, CircleArcDetails)
    gradient = circle_arc(
        (0.0, 0.0), result.details.midpoint, (20.0, 25.0), form
    ).midpoint_gradient(np.arange(21.0))
    expected = np.sqrt(
        gradient[:, 0] ** 2 * x.variance(ddof=0) / N_X
        + gradient[:, 1] ** 2 * y.variance(ddof=0) / N_Y
    )
    np.testing.assert_allclose(result.see, expected, rtol=1e-12, atol=1e-15)
    assert result.see[0] == 0.0 and result.see[-1] == 0.0
    assert np.all(result.see[1:-1] > 0)
    normal = _see(x, y, method="circle_arc", arc=form, ddof=0, standard_error="analytic_normal")
    np.testing.assert_array_equal(normal, result.see)


def test_single_group_dependence_reduces_the_circle_arc_standard_error() -> None:
    joint = _joint(16, 16, 0.7, 3)
    together = _see(_table(joint, N_SINGLE), method="circle_arc", ddof=0)
    apart = _see(
        _form(joint.sum(axis=1), N_SINGLE),
        _form(joint.sum(axis=0), N_SINGLE),
        method="circle_arc",
        ddof=0,
    )
    assert np.all(together[1:-1] < apart[1:-1])


@pytest.mark.parametrize("factor", [4.0, 25.0])
def test_standard_error_shrinks_with_the_square_root_of_the_sample_size(factor: float) -> None:
    first, second = _anchor_tables()
    options: dict[str, Any] = {"method": "circle_arc", "midpoint": "tucker", "ddof": 0}
    options["synthetic_weight"] = 0.5
    small = _see(_table(first, N_1), _table(second, N_2), **options)
    large = _see(_table(first, factor * N_1), _table(second, factor * N_2), **options)
    np.testing.assert_allclose(large, small / np.sqrt(factor), rtol=1e-10, atol=1e-15)


# ----------------------------------------------------------------- independent delta method
@pytest.mark.parametrize("form", ARCS)
@pytest.mark.parametrize("identity_weight", [None, 0.3])
def test_equivalent_groups_matches_the_delta_method_on_the_cells(
    form: ArcForm, identity_weight: float | None
) -> None:
    p_x, p_y = _margins()
    options: dict[str, Any] = {"method": "circle_arc", "arc": form, "ddof": 0}
    options["identity_weight"] = identity_weight
    options = with_method_object(options)

    def equated(tables: list[FloatArray]) -> FloatArray:
        return np.asarray(
            equate_flat(_form(tables[0], N_X), _form(tables[1], N_Y), **options).equated
        )

    expected = _multinomial_delta_se([p_x, p_y], [N_X, N_Y], equated)
    see = _see(_form(p_x, N_X), _form(p_y, N_Y), **options)
    np.testing.assert_allclose(see, expected, atol=1e-6)


@pytest.mark.parametrize("form", ARCS)
def test_single_group_matches_the_delta_method_on_the_cells(form: ArcForm) -> None:
    joint = _joint(16, 19, 0.7, 3)
    options: dict[str, Any] = {"method": "circle_arc", "arc": form, "ddof": 0}
    options = with_method_object(options)

    def equated(tables: list[FloatArray]) -> FloatArray:
        return np.asarray(equate_flat(_table(tables[0], N_SINGLE), **options).equated)

    expected = _multinomial_delta_se([joint], [N_SINGLE], equated)
    np.testing.assert_allclose(_see(_table(joint, N_SINGLE), **options), expected, atol=1e-6)


ANCHOR_CASES: list[dict[str, Any]] = [
    {"method": "nominal_weights", "n_items": (20, 25, 8), "synthetic_weight": 0.5},
    {"method": "nominal_weights", "n_items": (20, 25, 8), "synthetic_weight": 1.0},
    {"method": "circle_arc", "midpoint": "nominal_weights", "synthetic_weight": 0.2},
    {"method": "circle_arc", "midpoint": "tucker", "synthetic_weight": 0.5},
    {"method": "circle_arc", "midpoint": "tucker", "synthetic_weight": 1.0, "arc": "symmetric"},
    {"method": "circle_arc", "midpoint": "levine_observed", "anchor": "external"},
    {"method": "circle_arc", "midpoint": "levine_observed", "anchor": "internal"},
    {
        "method": "circle_arc",
        "midpoint": "levine_observed",
        "anchor": "external",
        "arc": "symmetric",
    },
    {"method": "circle_arc", "midpoint": "braun_holland", "synthetic_weight": 0.5},
    {
        "method": "circle_arc",
        "midpoint": "braun_holland",
        "synthetic_weight": 0.2,
        "arc": "symmetric",
    },
    {"method": "circle_arc", "midpoint": "chained_mean"},
    {"method": "circle_arc", "midpoint": "chained_mean", "arc": "symmetric"},
    {"method": "circle_arc", "midpoint": "chained_linear"},
    {"method": "circle_arc", "midpoint": "chained_linear", "arc": "symmetric"},
    {"method": "circle_arc", "midpoint": "tucker", "synthetic_weight": 0.5, "identity_weight": 0.4},
]


@pytest.mark.parametrize(
    "options", ANCHOR_CASES, ids=lambda case: "-".join(map(str, case.values()))
)
def test_anchor_test_matches_the_delta_method_on_the_cells(options: dict[str, Any]) -> None:
    first, second = _anchor_tables()
    options = {"synthetic_weight": 0.5, "ddof": 0, **options}
    if str(options.get("midpoint", "")).startswith("chained"):
        del options["synthetic_weight"]
    options = with_method_object(options)

    def equated(tables: list[FloatArray]) -> FloatArray:
        return np.asarray(
            equate_flat(_table(tables[0], N_1), _table(tables[1], N_2), **options).equated
        )

    expected = _multinomial_delta_se([first, second], [N_1, N_2], equated)
    see = _see(_table(first, N_1), _table(second, N_2), **options)
    np.testing.assert_allclose(see, expected, atol=1e-6)


# ----------------------------------------------------------------- identity weight
@pytest.mark.parametrize(
    ("design", "options"),
    [
        ("equivalent_groups", {"method": "mean"}),
        ("equivalent_groups", {"method": "linear"}),
        ("equivalent_groups", {"method": "linear", "standard_error": "analytic_normal"}),
        ("equivalent_groups", {"method": "equipercentile"}),
        ("equivalent_groups", {"method": "circle_arc"}),
        ("single_group", {"method": "linear"}),
        ("anchor", {"method": "tucker"}),
        ("anchor", {"method": "levine_true", "anchor": "external"}),
        ("anchor", {"method": "chained_linear"}),
        ("anchor", {"method": "braun_holland"}),
        ("anchor", {"method": "nominal_weights"}),
        ("anchor", {"method": "circle_arc", "midpoint": "chained_linear"}),
    ],
)
@pytest.mark.parametrize("weight", [0.0, 0.25, 0.9, 1.0])
def test_identity_weight_scales_the_analytic_standard_error(
    design: str, options: dict[str, Any], weight: float
) -> None:
    """The identity is not estimated: SE[(1 - w) e(x) + w x] = (1 - w) SE[e(x)]."""
    if design == "equivalent_groups":
        p_x, p_y = _margins()
        inputs: tuple[Any, ...] = (_form(p_x, N_X), _form(p_y, N_Y))
    elif design == "single_group":
        inputs = (_table(_joint(16, 19, 0.7, 3), N_SINGLE),)
    else:
        first, second = _anchor_tables()
        inputs = (_table(first, N_1), _table(second, N_2))
    plain = _see(*inputs, **options)
    averaged = _see(*inputs, identity_weight=weight, **options)
    np.testing.assert_allclose(averaged, (1 - weight) * plain, rtol=1e-13, atol=0)


# ----------------------------------------------------------------- simulation
def test_nominal_weights_standard_error_matches_simulation() -> None:
    """Samples drawn from known populations: the standard deviation of the equated score."""
    first, second = _anchor_tables()
    n_1, n_2, n_samples = 60, 80, 4000
    options = with_method_object({"method": "nominal_weights", "n_items": (20, 25, 8)})
    options["synthetic_weight"] = 0.5
    expected = _see(_table(first, n_1), _table(second, n_2), ddof=0, **options)
    rng = np.random.default_rng(11)
    intercepts = np.empty(n_samples)
    for sample in range(n_samples):
        x = _table(rng.multinomial(n_1, first.ravel()).reshape(first.shape).astype(float), 1.0)
        y = _table(rng.multinomial(n_2, second.ravel()).reshape(second.shape).astype(float), 1.0)
        intercept = equate_flat(x, y, **options).intercept
        assert intercept is not None
        intercepts[sample] = intercept
    # The variance formula is exact here; the tolerance is five Monte Carlo standard errors.
    assert float(np.std(intercepts, ddof=1)) == pytest.approx(
        float(expected[0]), rel=5 / np.sqrt(2 * n_samples)
    )


@pytest.mark.parametrize("form", ARCS)
def test_circle_arc_standard_error_matches_simulation(form: ArcForm) -> None:
    p_x, p_y = _margins()
    n_x, n_y, n_samples = 150, 120, 3000
    scores_x, scores_y = np.arange(21.0), np.arange(26.0)
    expected = _see(_form(p_x, n_x), _form(p_y, n_y), method="circle_arc", arc=form, ddof=0)
    rng = np.random.default_rng(12)
    equated = np.empty((n_samples, 21))
    for sample in range(n_samples):
        x = ScoreDistribution.from_frequencies(
            scores=scores_x, frequencies=rng.multinomial(n_x, p_x)
        )
        y = ScoreDistribution.from_frequencies(
            scores=scores_y, frequencies=rng.multinomial(n_y, p_y)
        )
        equated[sample] = equate(x, y, method=CircleArc(arc=form)).equated
    simulated = equated.std(axis=0, ddof=1)
    # Five Monte Carlo standard errors plus the O(1/N) error of the delta method.
    np.testing.assert_allclose(
        simulated, expected, rtol=5 / np.sqrt(2 * n_samples) + 0.03, atol=1e-9
    )


@pytest.mark.parametrize(
    "options",
    [
        {"method": "nominal_weights"},
        {"method": "circle_arc", "midpoint": "tucker"},
        {"method": "circle_arc", "midpoint": "levine_observed", "anchor": "external"},
        {"method": "circle_arc", "midpoint": "braun_holland", "arc": "symmetric"},
        {"method": "circle_arc", "midpoint": "chained_linear"},
        {"method": "tucker", "identity_weight": 0.5},
    ],
    ids=lambda case: "-".join(map(str, case.values())),
)
def test_bootstrap_agrees_with_the_analytic_standard_error(options: dict[str, Any]) -> None:
    first, second = _anchor_tables()
    rng = np.random.default_rng(13)
    x = _table(rng.multinomial(600, first.ravel()).reshape(first.shape).astype(float), 1.0)
    y = _table(rng.multinomial(700, second.ravel()).reshape(second.shape).astype(float), 1.0)
    n_replications = 1500
    analytic = _see(x, y, **options)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SparseDataWarning)
        bootstrap = _see(
            x, y, standard_error=Bootstrap(rng=99, n_replications=n_replications), **options
        )
    np.testing.assert_allclose(
        bootstrap, analytic, rtol=5 / np.sqrt(2 * n_replications) + 0.03, atol=1e-9
    )


# ----------------------------------------------------------------- what is not available
def test_unavailable_analytic_standard_errors() -> None:
    first, second = _anchor_tables()
    x, y = _table(first, N_1), _table(second, N_2)
    with pytest.raises(SpecificationError, match="moments"):
        equate(x, y, method=CircleArc(midpoint="braun_holland"), standard_error="analytic_normal")
    with pytest.raises(SpecificationError, match="bootstrap"):
        equate(
            x,
            y,
            method="frequency_estimation",
            identity_weight=0.5,
            standard_error="analytic",
        )
    # An anchor score seen in one population only: post-stratification has no derivative.
    lopsided = second.copy()
    lopsided[:, 0] = 0.0
    with (
        pytest.warns(SparseDataWarning),
        pytest.raises(SpecificationError, match="one population only"),
    ):
        equate(
            x,
            _table(lopsided / lopsided.sum(), N_2),
            method=CircleArc(midpoint="braun_holland"),
            standard_error="analytic",
        )
    p_x, p_y = _margins()
    zero = equate(
        _form(p_x, N_X),
        _form(p_y, N_Y),
        method="identity",
        identity_weight=0.5,
        standard_error="analytic",
    )
    assert zero.see is not None and not zero.see.any()
