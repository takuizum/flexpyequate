"""Unit tests for the small-sample methods: nominal weights, circle-arc, synthetic function."""

from __future__ import annotations

import dataclasses
import warnings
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
    NominalWeights,
    NominalWeightsDetails,
    ScoreDistribution,
    equate,
)
from flexpyequate._small_sample import circle_arc
from flexpyequate.equating import EquatingMethod, EquatingResult
from flexpyequate.errors import SparseDataWarning, SpecificationError
from flexpyequate.methods import MidpointMethod

from ._reference import detail, equate_flat

MIDPOINTS: tuple[MidpointMethod, ...] = (
    "nominal_weights",
    "tucker",
    "levine_observed",
    "braun_holland",
    "chained_mean",
    "chained_linear",
)


def _forms() -> tuple[ScoreDistribution, ScoreDistribution]:
    x = ScoreDistribution.from_frequencies(
        scores=range(11), frequencies=[1, 2, 4, 7, 9, 8, 6, 4, 2, 1, 1]
    )
    y = ScoreDistribution.from_frequencies(
        scores=range(11), frequencies=[0, 1, 2, 4, 6, 9, 9, 7, 4, 2, 1]
    )
    return x, y


def _population(seed: int, n: int, n_items: int, shift: float) -> BivariateScoreDistribution:
    """Total score with an internal anchor of 10 items."""
    rng = np.random.default_rng(seed)
    probability = 1 / (1 + np.exp(-rng.normal(shift, 1.0, size=n)))
    anchor = rng.binomial(10, probability)
    total = anchor + rng.binomial(n_items - 10, probability)
    return BivariateScoreDistribution.from_scores(
        total, anchor, x_range=(0, n_items), y_range=(0, 10)
    )


def _arc(result: EquatingResult) -> CircleArcDetails:
    assert isinstance(result.details, CircleArcDetails)
    return result.details


def _n_items(details: object) -> tuple[float, float, float]:
    assert isinstance(details, NominalWeightsDetails)
    return details.n_items_x, details.n_items_y, details.n_items_anchor


def _populations() -> tuple[BivariateScoreDistribution, BivariateScoreDistribution]:
    return _population(1, 300, 30, 0.2), _population(2, 400, 30, -0.1)


# ----------------------------------------------------------------- circle arc: geometry
coordinate = st.floats(min_value=-50, max_value=50, allow_nan=False, allow_infinity=False)


@st.composite
def three_points(draw: st.DrawFn) -> tuple[tuple[float, float], ...]:
    x_low = draw(coordinate)
    width = draw(st.floats(min_value=2, max_value=60))
    fraction = draw(st.floats(min_value=0.1, max_value=0.9))
    y_low = draw(coordinate)
    y_high = draw(coordinate)
    x_mid = x_low + fraction * width
    on_line = y_low + (y_high - y_low) * fraction
    offset = draw(st.floats(min_value=-20, max_value=20).filter(lambda value: abs(value) > 1e-3))
    return (x_low, y_low), (x_mid, on_line + offset), (x_low + width, y_high)


@given(points=three_points())
@settings(max_examples=200, deadline=None)
def test_simplified_arc_passes_through_the_three_points(
    points: tuple[tuple[float, float], ...],
) -> None:
    low, middle, high = points
    half = (high[0] - low[0]) / 2
    offset = middle[1] - (low[1] + (high[1] - low[1]) * (middle[0] - low[0]) / (2 * half))
    inside = (middle[0] - low[0] - half) ** 2 + offset**2 <= half**2
    try:
        arc = circle_arc(low, middle, high, "simplified")
    except SpecificationError:
        # Outside the circle on the chord: the half-circle misses the end points.
        assert not inside or np.isclose((middle[0] - low[0] - half) ** 2 + offset**2, half**2)
        return
    xs = np.array([low[0], middle[0], high[0]])
    np.testing.assert_allclose(arc(xs), [low[1], middle[1], high[1]], rtol=0, atol=1e-9)
    # Plain form of the formula: line + y_c + sign * sqrt(r^2 - (x - x_c)^2).
    assert arc.center is not None and arc.radius is not None
    grid = np.linspace(low[0], high[0], 41)
    plain = (
        arc.line(grid)
        + arc.center[1]
        + arc.sign * np.sqrt(np.maximum(arc.radius**2 - (grid - arc.center[0]) ** 2, 0.0))
    )
    np.testing.assert_allclose(arc(grid), plain, rtol=0, atol=1e-7 * max(1.0, arc.radius))
    # The arc stays on the middle point's side of the line, and is the line outside the points.
    assert np.all(arc.sign * (arc(grid) - arc.line(grid)) >= -1e-9)
    outside = np.array([low[0] - 3.0, high[0] + 2.5])
    np.testing.assert_allclose(arc(outside), arc.line(outside), rtol=0, atol=1e-12)


@given(points=three_points())
@settings(max_examples=200, deadline=None)
def test_symmetric_arc_lies_on_the_circle_through_the_three_points(
    points: tuple[tuple[float, float], ...],
) -> None:
    low, middle, high = points
    try:
        arc = circle_arc(low, middle, high, "symmetric")
    except SpecificationError:
        return  # the arc is not a function of x for these points
    assert arc.center is not None and arc.radius is not None
    for point in points:
        distance = np.hypot(point[0] - arc.center[0], point[1] - arc.center[1])
        assert distance == pytest.approx(arc.radius, rel=1e-8)
    xs = np.array([low[0], middle[0], high[0]])
    tolerance = 1e-7 * max(1.0, arc.radius)
    np.testing.assert_allclose(arc(xs), [low[1], middle[1], high[1]], rtol=0, atol=tolerance)
    grid = np.linspace(low[0], high[0], 41)
    on_circle = np.hypot(grid - arc.center[0], arc(grid) - arc.center[1])
    np.testing.assert_allclose(on_circle, arc.radius, rtol=1e-8)


@pytest.mark.parametrize("form", ["simplified", "symmetric"])
def test_middle_point_on_the_line_gives_the_line(form: Any) -> None:
    arc = circle_arc((0.0, 1.0), (4.0, 9.0), (10.0, 21.0), form)
    assert arc.center is None and arc.radius is None
    grid = np.linspace(-2, 12, 15)
    np.testing.assert_allclose(arc(grid), 1.0 + 2.0 * grid, rtol=0, atol=1e-12)


def test_simplified_arc_is_accurate_for_a_tiny_offset() -> None:
    # Close to the line the circle is huge (r about h^2 / (2 offset)); the arc is then the
    # parabola offset * (x_H - x)(x - x_L) / ((x_H - x_M)(x_M - x_L)) to first order.
    offset = 1e-7
    arc = circle_arc((0.0, 0.0), (10.0, 10.0 + offset), (40.0, 40.0), "simplified")
    grid = np.linspace(0, 40, 81)
    parabola = offset * (40 - grid) * grid / (30 * 10)
    np.testing.assert_allclose(arc(grid) - grid, parabola, rtol=1e-6, atol=1e-20)


def test_symmetric_arc_that_is_not_a_function_is_rejected() -> None:
    # The circle through (0, 0), (2, 9), (10, 10) has its center at y = 3.2, above the low
    # point: the upper half-circle does not pass through (0, 0). The same for the simplified
    # form, whose circle through (0, 0), (2, 7), (10, 0) has its center above the chord.
    for form in ("symmetric", "simplified"):
        with pytest.raises(SpecificationError, match="not a function"):
            circle_arc((0.0, 0.0), (2.0, 9.0), (10.0, 10.0), form)
    # Within the circle on the chord both exist; (5, 9.9) is inside for the simplified form
    # only, because the symmetric condition depends on the slope of the line.
    arc = circle_arc((0.0, 0.0), (5.0, 9.9), (10.0, 10.0), "simplified")
    np.testing.assert_allclose(arc(np.array([0.0, 5.0, 10.0])), [0.0, 9.9, 10.0], atol=1e-12)
    with pytest.raises(SpecificationError, match="not a function"):
        circle_arc((0.0, 0.0), (5.0, 9.9), (10.0, 10.0), "symmetric")
    # A semicircle (middle point on the circle whose diameter is the chord) is the limit.
    semicircle = circle_arc((0.0, 0.0), (5.0, 5.0), (10.0, 0.0), "simplified")
    np.testing.assert_allclose(
        semicircle(np.array([0.0, 2.0, 5.0, 10.0])), [0.0, 4.0, 5.0, 0.0], atol=1e-12
    )


def test_middle_point_must_lie_between_the_end_points() -> None:
    with pytest.raises(SpecificationError, match="between the end points"):
        circle_arc((5.0, 5.0), (4.0, 6.0), (10.0, 10.0), "simplified")


# ----------------------------------------------------------------- circle arc: equate()
@pytest.mark.parametrize("arc", ["simplified", "symmetric"])
def test_circle_arc_equivalent_groups(arc: Any) -> None:
    x, y = _forms()
    result = equate(x, y, method=CircleArc(arc=arc))
    details = _arc(result)
    assert result.method == "circle_arc" and details.arc == arc
    assert result.method_options == CircleArc(arc=arc)
    assert result.slope is None and result.intercept is None
    assert details.low_point == (0.0, 0.0) and details.high_point == (10.0, 10.0)
    assert details.midpoint == pytest.approx((x.mean, y.mean))
    assert result.equated[0] == pytest.approx(0.0, abs=1e-12)
    assert result.equated[-1] == pytest.approx(10.0, abs=1e-12)
    assert result.transform(x.mean) == pytest.approx(y.mean, abs=1e-12)
    np.testing.assert_allclose(result.transform(result.scores), result.equated, atol=1e-12)
    assert np.all(np.diff(result.equated) > 0)
    assert details.center is not None and details.radius is not None
    assert details.midpoint_method is None and details.midpoint_details is None
    assert not result.equated.flags.writeable


def test_circle_arc_single_group_uses_the_margins() -> None:
    rng = np.random.default_rng(3)
    theta = rng.normal(size=200)
    joint = BivariateScoreDistribution.from_scores(
        rng.binomial(12, 1 / (1 + np.exp(-theta))),
        rng.binomial(12, 1 / (1 + np.exp(-theta - 0.4))),
        x_range=(0, 12),
        y_range=(0, 12),
    )
    single = equate(joint, method="circle_arc")
    separate = equate(joint.x, joint.y, method="circle_arc")
    assert single.design == "single_group"
    np.testing.assert_array_equal(single.equated, separate.equated)


def test_circle_arc_custom_end_points() -> None:
    x, y = _forms()
    method = CircleArc(low_point=(2, 2.5), high_point=(9, 9.5))
    result = equate(x, y, method=method)
    assert _arc(result).low_point == (2.0, 2.5) and _arc(result).high_point == (9.0, 9.5)
    assert result.transform(2.0) == pytest.approx(2.5, abs=1e-12)
    assert result.transform(9.0) == pytest.approx(9.5, abs=1e-12)
    # Below the low point: the line from the lowest possible scores (0, 0) to (2, 2.5).
    # Above the high point: the line from (9, 9.5) to the highest possible scores (10, 10).
    np.testing.assert_allclose(result.equated[[0, 1, 10]], [0.0, 1.25, 10.0], atol=1e-12)
    np.testing.assert_allclose(
        result.transform([0.0, 1.0, 9.5, 10.0]), [0.0, 1.25, 9.75, 10.0], atol=1e-12
    )
    # The same lines continue beyond the score scale.
    np.testing.assert_allclose(result.transform([-1.0, 11.0]), [-1.25, 10.5], atol=1e-12)
    # The end points are fixed, so nothing outside them has sampling error.
    see = equate(x, y, method=method, standard_error="analytic").see
    assert see is not None
    assert not see[[0, 1, 2, 9, 10]].any() and np.all(see[3:9] > 0)


def test_circle_arc_outside_the_end_points_follows_the_line_when_the_scale_ends_lie_on_it() -> None:
    """The rule of Livingston & Kim (2009) and the line through the end points then coincide."""
    x, y = _forms()
    result = equate(x, y, method=CircleArc(low_point=(2, 2), high_point=(8, 8)))
    np.testing.assert_allclose(
        result.transform([-1.0, 0.0, 1.0, 9.0, 10.0, 12.0]),
        [-1.0, 0.0, 1.0, 9.0, 10.0, 12.0],
        atol=1e-12,
    )
    # An end point outside the score scale: there is nothing to join it to, the line continues.
    wide = equate(x, y, method=CircleArc(low_point=(-2, -1), high_point=(12, 13)))
    np.testing.assert_allclose(wide.transform([-4.0, 14.0]), [-3.0, 15.0], atol=1e-12)


def test_livingston_kim_2009_numerical_example() -> None:
    """Livingston & Kim (2009, pp. 334-336): end points (5, 5) and (20, 20), middle point (12, 14).

    The transformed points are (5, 0), (12, 2) and (20, 0); the circle through them has center
    (12.5, -13) and radius sqrt(225.25).
    """
    arc = circle_arc((5.0, 5.0), (12.0, 14.0), (20.0, 20.0), "simplified")
    assert arc.center == pytest.approx((12.5, -13.0), abs=1e-12)
    assert arc.radius == pytest.approx(np.sqrt(225.25), abs=1e-12)
    np.testing.assert_allclose(
        arc(np.array([5.0, 12.0, 20.0])) - arc.line(np.array([5.0, 12.0, 20.0])),
        [0.0, 2.0, 0.0],
        atol=1e-12,
    )
    # A score in between, by the formula of the article: x + (-13 + sqrt(225.25 - (x - 12.5)^2)).
    assert arc(np.array([8.0]))[0] == pytest.approx(
        8.0 - 13.0 + np.sqrt(225.25 - 4.5**2), abs=1e-12
    )


def test_circle_arc_argument_errors() -> None:
    x, y = _forms()
    xa, ya = _populations()
    with pytest.raises(SpecificationError, match="between the end points"):
        equate(x, y, method=CircleArc(low_point=(7, 7)))
    # The default high point is the top of the scale, known only with the data.
    with pytest.raises(SpecificationError, match="below high_point"):
        equate(x, y, method=CircleArc(low_point=(10, 10)))
    with pytest.raises(SpecificationError, match="needs midpoint"):
        equate(xa, ya, method="circle_arc")
    with pytest.raises(SpecificationError, match="needs midpoint"):
        equate(xa, ya, method=CircleArc(arc="symmetric"))
    with pytest.raises(SpecificationError, match="midpoint='levine_observed' needs"):
        equate(xa, ya, method=CircleArc(midpoint="levine_observed"))
    with pytest.raises(SpecificationError, match="synthetic_weight"):
        equate(xa, ya, method=CircleArc(midpoint="tucker"), synthetic_weight=1.5)
    # Without an anchor test the middle point is the pair of means: a midpoint is refused.
    with pytest.raises(SpecificationError, match="midpoint applies to"):
        equate(x, y, method=CircleArc(midpoint="tucker"))
    with pytest.raises(SpecificationError, match="Unknown method"):
        equate(x, y, method=("circle_arc",))  # type: ignore[arg-type]


# ----------------------------------------------------------------- method objects
def test_circle_arc_object_checks_its_options() -> None:
    with pytest.raises(SpecificationError, match="Unknown arc"):
        CircleArc(arc="round")  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="Unknown midpoint"):
        CircleArc(midpoint="levine_true")  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="Unknown midpoint"):
        CircleArc(midpoint=3)  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="low_point must be a pair"):
        CircleArc(low_point=3)  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="high_point must be a pair"):
        CircleArc(high_point=(1, 2, 3))  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="must be finite"):
        CircleArc(high_point=(10, float("nan")))
    with pytest.raises(SpecificationError, match="below high_point"):
        CircleArc(low_point=(8, 8), high_point=(8, 9))
    with pytest.raises(TypeError):
        CircleArc("symmetric")  # type: ignore[call-arg]
    # End points are stored as pairs of floats, whatever sequence was given.
    assert CircleArc(low_point=[2, 3]).low_point == (2.0, 3.0)  # type: ignore[arg-type]
    assert CircleArc() == CircleArc(arc="simplified", midpoint=None)


def test_nominal_weights_object_checks_its_options() -> None:
    for partial in (
        {"n_items_x": 30},
        {"n_items_x": 30, "n_items_y": 30},
        {"n_items_anchor": 10},
        {"n_items_y": 30, "n_items_anchor": 10},
    ):
        with pytest.raises(SpecificationError, match="all three numbers of items"):
            NominalWeights(**partial)
    for bad in (0, -1, float("inf"), float("nan"), True):
        with pytest.raises(SpecificationError, match="positive and finite"):
            NominalWeights(n_items_x=30, n_items_y=30, n_items_anchor=bad)
    with pytest.raises(SpecificationError, match="must be a number"):
        NominalWeights(n_items_x="abc", n_items_y=30, n_items_anchor=10)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        NominalWeights(30, 30, 10)  # type: ignore[call-arg]
    given = NominalWeights(n_items_x=30, n_items_y=28, n_items_anchor=10)
    assert (given.n_items_x, given.n_items_y, given.n_items_anchor) == (30.0, 28.0, 10.0)
    assert not hasattr(given, "n_items")


def test_method_objects_are_frozen_and_hashable() -> None:
    arc = CircleArc(arc="symmetric", low_point=(5, 5))
    nominal = NominalWeights(n_items_x=30, n_items_y=30, n_items_anchor=10)
    with pytest.raises(dataclasses.FrozenInstanceError):
        arc.arc = "simplified"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        nominal.n_items_x = 20  # type: ignore[misc]
    assert len({arc, CircleArc(arc="symmetric", low_point=(5.0, 5.0)), nominal}) == 2
    assert dataclasses.replace(arc, arc="simplified") == CircleArc(low_point=(5, 5))


def test_method_strings_are_short_for_the_default_objects() -> None:
    x, y = _forms()
    xa, ya = _populations()
    by_name = equate(x, y, method="circle_arc")
    by_object = equate(x, y, method=CircleArc())
    np.testing.assert_array_equal(by_name.equated, by_object.equated)
    assert by_name.method == by_object.method == "circle_arc"
    assert by_name.method_options == by_object.method_options == CircleArc()
    assert by_name.details == by_object.details

    by_name = equate(xa, ya, method="nominal_weights")
    by_object = equate(xa, ya, method=NominalWeights())
    np.testing.assert_array_equal(by_name.equated, by_object.equated)
    assert by_name.method == by_object.method == "nominal_weights"
    assert by_name.method_options == by_object.method_options == NominalWeights()
    assert by_name.details == by_object.details
    assert _n_items(by_name.details) == (30.0, 30.0, 10.0)

    # As the middle point of a circle arc, too.
    by_name = equate(xa, ya, method=CircleArc(midpoint="nominal_weights"))
    by_object = equate(xa, ya, method=CircleArc(midpoint=NominalWeights()))
    np.testing.assert_array_equal(by_name.equated, by_object.equated)
    assert _arc(by_name) == _arc(by_object)
    assert _arc(by_name).midpoint_method == "nominal_weights"
    assert _n_items(_arc(by_name).midpoint_details) == (30.0, 30.0, 10.0)


def test_method_options_keep_what_was_passed_and_details_what_was_used() -> None:
    x, y = _forms()
    xa, ya = _populations()
    method = CircleArc(arc="symmetric", low_point=(1, 1))
    result = equate(x, y, method=method)
    assert result.method_options is method and method.high_point is None
    assert _arc(result).high_point == (10.0, 10.0)
    items = NominalWeights(n_items_x=30, n_items_y=30, n_items_anchor=15)
    nested = equate(xa, ya, method=CircleArc(midpoint=items))
    assert nested.method_options == CircleArc(midpoint=items)
    assert _n_items(_arc(nested).midpoint_details) == (30.0, 30.0, 15.0)
    assert detail(nested, "gamma") == pytest.approx((2.0, 2.0))
    plain = equate(xa, ya, method=CircleArc(midpoint="nominal_weights"))
    assert _arc(nested).midpoint != _arc(plain).midpoint


@pytest.mark.parametrize("midpoint", MIDPOINTS)
def test_circle_arc_midpoint_is_the_equated_mean(midpoint: MidpointMethod) -> None:
    xa, ya = _populations()
    anchor: Any = "internal" if midpoint == "levine_observed" else None
    result = equate_flat(xa, ya, method=CircleArc(midpoint=midpoint), anchor=anchor)
    details = _arc(result)
    assert details.midpoint_method == midpoint
    if midpoint in ("chained_mean", "chained_linear"):
        assert details.midpoint[0] == pytest.approx(xa.x.mean)
        assert detail(result, "synthetic_weight") is None
        if midpoint == "chained_linear":
            chained = equate(xa, ya, method="chained_linear")
            assert details.midpoint[1] == pytest.approx(float(chained.transform(xa.x.mean)))
        else:
            expected = ya.x.mean + xa.y.mean - ya.y.mean
            assert details.midpoint[1] == pytest.approx(expected)
    else:
        linear = equate_flat(xa, ya, method=midpoint, anchor=anchor)
        assert detail(linear, "synthetic_moments") is not None
        means = detail(linear, "synthetic_moments")["mean"].to_numpy()
        assert details.midpoint == pytest.approx(tuple(means))
        assert detail(result, "synthetic_weight") == pytest.approx(xa.n / (xa.n + ya.n))
    assert isinstance(details.midpoint_details, NominalWeightsDetails) == (
        midpoint == "nominal_weights"
    )
    assert (details.midpoint_details is None) == (midpoint in ("chained_mean", "chained_linear"))
    assert (detail(result, "gamma") is not None) == (
        midpoint in ("nominal_weights", "tucker", "levine_observed")
    )
    np.testing.assert_array_equal(result.x.frequencies, xa.x.frequencies)
    np.testing.assert_array_equal(result.y.frequencies, ya.x.frequencies)


def test_circle_arc_ignores_ddof() -> None:
    xa, ya = _populations()
    for midpoint in ("tucker", "chained_linear"):
        first = equate(xa, ya, method=CircleArc(midpoint=midpoint), ddof=0)
        second = equate(xa, ya, method=CircleArc(midpoint=midpoint), ddof=1)
        np.testing.assert_allclose(first.equated, second.equated, rtol=0, atol=1e-12)


# ----------------------------------------------------------------- nominal weights
def test_nominal_weights_formula() -> None:
    xa, ya = _populations()
    weight = 0.3
    result = equate(xa, ya, method="nominal_weights", synthetic_weight=weight)
    gap = xa.y.mean - ya.y.mean
    mean_x = xa.x.mean - (1 - weight) * 3.0 * gap
    mean_y = ya.x.mean + weight * 3.0 * gap
    assert detail(result, "gamma") == pytest.approx((3.0, 3.0))
    assert _n_items(result.details) == (30.0, 30.0, 10.0)
    assert result.slope == 1.0
    assert result.intercept == pytest.approx(mean_y - mean_x)
    assert detail(result, "synthetic_moments") is not None
    np.testing.assert_allclose(detail(result, "synthetic_moments")["mean"], [mean_x, mean_y])
    assert bool(detail(result, "synthetic_moments")["sd"].isna().all())
    np.testing.assert_allclose(
        result.transform([0.5, 7.25]), np.array([0.5, 7.25]) + mean_y - mean_x
    )


def test_nominal_weights_is_tucker_mean_equating_with_another_gamma() -> None:
    # The weight cancels in the intercept when gamma_1 = gamma_2:
    # mu_2(Y) - mu_1(X) + gamma [mu_1(V) - mu_2(V)].
    xa, ya = _populations()
    intercepts = [
        equate(xa, ya, method="nominal_weights", synthetic_weight=weight).intercept
        for weight in (0.0, 0.4, 1.0)
    ]
    assert intercepts[0] == pytest.approx(intercepts[1]) == pytest.approx(intercepts[2])
    expected = ya.x.mean - xa.x.mean + 3.0 * (xa.y.mean - ya.y.mean)
    assert intercepts[0] == pytest.approx(expected)


def test_nominal_weights_number_of_items() -> None:
    xa, ya = _populations()
    default = equate(xa, ya, method="nominal_weights")
    explicit = equate(xa, ya, method=NominalWeights(n_items_x=30, n_items_y=30, n_items_anchor=10))
    np.testing.assert_array_equal(default.equated, explicit.equated)
    other = equate(xa, ya, method=NominalWeights(n_items_x=30, n_items_y=30, n_items_anchor=15))
    assert detail(other, "gamma") == pytest.approx((2.0, 2.0))
    # Half-point scores: 60 score steps for 30 items.
    half_x = BivariateScoreDistribution.from_frequencies(
        x_scores=xa.x_scores / 2, y_scores=xa.y_scores, frequencies=xa.frequencies
    )
    half_y = BivariateScoreDistribution.from_frequencies(
        x_scores=ya.x_scores / 2, y_scores=ya.y_scores, frequencies=ya.frequencies
    )
    half = equate(half_x, half_y, method="nominal_weights")
    assert _n_items(half.details) == (30.0, 30.0, 10.0)


def test_nominal_weights_needs_an_anchor_test() -> None:
    x, y = _forms()
    with pytest.raises(SpecificationError, match="needs two BivariateScoreDistribution"):
        equate(x, y, method="nominal_weights")


def test_nominal_weights_without_score_variance() -> None:
    # No variance is estimated, so a constant score is not an obstacle.
    constant = BivariateScoreDistribution.from_frequencies(
        x_scores=range(4),
        y_scores=range(3),
        frequencies=[[0, 0, 0], [2, 3, 1], [0, 0, 0], [0, 0, 0]],
    )
    other = BivariateScoreDistribution.from_frequencies(
        x_scores=range(4),
        y_scores=range(3),
        frequencies=[[1, 0, 0], [1, 2, 0], [0, 2, 1], [0, 0, 2]],
    )
    result = equate(constant, other, method="nominal_weights")
    assert np.all(np.isfinite(result.equated))
    with pytest.raises(SpecificationError, match="positive variance"):
        equate(constant, other, method="tucker")


# ----------------------------------------------------------------- synthetic function
ALL_EG: tuple[EquatingMethod, ...] = ("identity", "mean", "linear", "equipercentile", "circle_arc")


@pytest.mark.parametrize("method", ALL_EG)
def test_identity_weight_averages_with_the_identity(method: EquatingMethod) -> None:
    x, y = _forms()
    base = equate(x, y, method=method)
    assert base.identity_weight is None
    for weight in (0.0, 0.3, 1.0):
        result = equate(x, y, method=method, identity_weight=weight)
        assert result.identity_weight == weight
        expected = (1 - weight) * base.equated + weight * base.scores
        np.testing.assert_allclose(result.equated, expected, rtol=0, atol=1e-12)
        values = np.array([-1.0, 0.4, 3.7, 9.9, 11.0])
        np.testing.assert_allclose(
            result.transform(values),
            (1 - weight) * base.transform(values) + weight * values,
            rtol=0,
            atol=1e-12,
        )
        if base.slope is not None and base.intercept is not None:
            assert result.slope == pytest.approx((1 - weight) * base.slope + weight)
            assert result.intercept == pytest.approx((1 - weight) * base.intercept)
        else:
            assert result.slope is None and result.intercept is None


@pytest.mark.parametrize(
    "method", ["tucker", "chained_equipercentile", "frequency_estimation", "nominal_weights"]
)
def test_identity_weight_with_an_anchor_test(method: EquatingMethod) -> None:
    xa, ya = _populations()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SparseDataWarning)
        base = equate(xa, ya, method=method)
        result = equate(xa, ya, method=method, identity_weight=0.6)
    np.testing.assert_allclose(
        result.equated, 0.4 * base.equated + 0.6 * base.scores, rtol=0, atol=1e-12
    )
    values = np.array([2.5, 17.0, 29.5])
    np.testing.assert_allclose(
        result.transform(values), 0.4 * base.transform(values) + 0.6 * values, rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("weight", [-0.1, 1.1, float("nan"), "0.5", True])
def test_identity_weight_must_lie_in_the_unit_interval(weight: Any) -> None:
    x, y = _forms()
    with pytest.raises(SpecificationError, match="identity_weight"):
        equate(x, y, method="linear", identity_weight=weight)


# ----------------------------------------------------------------- standard errors
@pytest.mark.parametrize("method", ["linear", "equipercentile", "circle_arc"])
def test_bootstrap_standard_error_scales_with_the_identity_weight(method: EquatingMethod) -> None:
    x, y = _forms()
    options: dict[str, Any] = {"standard_error": "bootstrap", "n_replications": 60, "rng": 11}
    base = equate_flat(x, y, method=method, **options)
    half = equate_flat(x, y, method=method, identity_weight=0.25, **options)
    assert base.see is not None and half.see is not None
    np.testing.assert_allclose(half.see, 0.75 * base.see, rtol=1e-10, atol=1e-12)
    assert half.bootstrap_mean is not None and base.bootstrap_mean is not None
    np.testing.assert_allclose(
        half.bootstrap_mean, 0.75 * base.bootstrap_mean + 0.25 * base.scores, atol=1e-12
    )


def test_bootstrap_reproduces_the_documented_resampling_for_a_circle_arc() -> None:
    x, y = _forms()
    result = equate(
        x,
        y,
        method=CircleArc(low_point=(1, 1)),
        standard_error=Bootstrap(rng=5, n_replications=40),
    )
    generator = np.random.default_rng(5)
    equated = []
    for _ in range(40):
        x_counts = generator.multinomial(round(x.n), x.probabilities)
        y_counts = generator.multinomial(round(y.n), y.probabilities)
        sample = equate(
            ScoreDistribution.from_frequencies(scores=x.scores, frequencies=x_counts),
            ScoreDistribution.from_frequencies(scores=y.scores, frequencies=y_counts),
            method=CircleArc(low_point=(1, 1)),
        )
        equated.append(sample.equated)
    assert result.see is not None and result.n_replications == 40
    np.testing.assert_allclose(result.see, np.std(equated, axis=0, ddof=1), atol=1e-12)
    # The arc is pinned at its end points.
    assert result.see[1] == pytest.approx(0.0, abs=1e-12)
    assert result.see[-1] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("midpoint", MIDPOINTS)
def test_bootstrap_with_an_anchor_test(midpoint: MidpointMethod) -> None:
    xa, ya = _populations()
    anchor: Any = "internal" if midpoint == "levine_observed" else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SparseDataWarning)
        result = equate_flat(
            xa,
            ya,
            method=CircleArc(midpoint=midpoint),
            anchor=anchor,
            standard_error=Bootstrap(rng=7, n_replications=30),
        )
    assert result.see is not None and np.all(np.isfinite(result.see))
    assert result.see[len(result.see) // 2] > 0
    assert "see" in result.table.columns


def test_other_methods_have_no_method_options_or_details() -> None:
    x, y = _forms()
    result = equate(x, y, method="linear")
    assert result.method_options is None and result.details is None
    assert result.identity_weight is None
    # The options of a method cannot be passed to another one.
    with pytest.raises(TypeError):
        equate(x, y, method="linear", arc="symmetric")  # type: ignore[call-arg]
