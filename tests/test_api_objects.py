"""Method and standard-error objects of E1-E7, ``design``, and the deprecated forms (DESIGN §5.1).

The deprecated arguments and result fields must give exactly what the new form gives, and warn.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest

import flexpyequate as fe
from flexpyequate import (
    BivariateScoreDistribution,
    Bootstrap,
    CircleArc,
    LevineObserved,
    LevineTrue,
    ScoreDistribution,
    equate,
    kernel_equate,
)
from flexpyequate.errors import SpecificationError


def _joint(seed: int, n: int, shift: float) -> BivariateScoreDistribution:
    rng = np.random.default_rng(seed)
    theta = rng.normal(shift, 1.0, n)
    anchor = rng.binomial(8, 1 / (1 + np.exp(-theta)))
    rest = rng.binomial(16, 1 / (1 + np.exp(-theta + 0.2)))
    return BivariateScoreDistribution.from_scores(
        rest + anchor, anchor, x_range=(0, 24), y_range=(0, 8)
    )


def _anchor_groups() -> tuple[BivariateScoreDistribution, BivariateScoreDistribution]:
    return _joint(1, 400, 0.1), _joint(2, 450, -0.1)


def _forms() -> tuple[ScoreDistribution, ScoreDistribution]:
    xa, ya = _anchor_groups()
    return xa.x, ya.x


def _same(first: fe.EquatingResult, second: fe.EquatingResult) -> None:
    np.testing.assert_array_equal(first.equated, second.equated)
    assert (first.slope, first.intercept) == (second.slope, second.intercept)
    assert first.method == second.method and first.method_options == second.method_options
    assert first.details == second.details
    if first.see is None:
        assert second.see is None
    else:
        np.testing.assert_array_equal(first.see, second.see)


# ------------------------------------------------------------------------ the new objects
def test_levine_objects_check_the_anchor() -> None:
    classes: tuple[Any, ...] = (LevineObserved, LevineTrue)
    for cls in classes:
        assert cls(anchor="internal").anchor == "internal"
        with pytest.raises(SpecificationError, match="needs anchor"):
            cls(anchor="both")
        with pytest.raises(SpecificationError, match="needs anchor"):
            cls(anchor=None)
        with pytest.raises(TypeError):
            cls()
        with pytest.raises(TypeError):
            cls("internal")
        with pytest.raises(dataclasses.FrozenInstanceError):
            cls(anchor="internal").anchor = "external"
    assert LevineObserved(anchor="internal") != classes[1](anchor="internal")
    assert len({LevineObserved(anchor="internal"), LevineObserved(anchor="internal")}) == 1


def test_bootstrap_object_checks_its_options() -> None:
    assert Bootstrap(rng=3).n_replications == 1000
    generator = np.random.default_rng(3)
    assert Bootstrap(rng=generator).rng is generator
    with pytest.raises(TypeError):
        Bootstrap(3)  # type: ignore[call-arg]
    with pytest.raises(SpecificationError, match="n_replications"):
        Bootstrap(rng=3, n_replications=1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        Bootstrap(rng=3).n_replications = 10  # type: ignore[misc]


def test_levine_strings_have_no_short_form() -> None:
    xa, ya = _anchor_groups()
    for method in ("levine_observed", "levine_true"):
        with pytest.raises(SpecificationError, match="needs anchor"):
            equate(xa, ya, method=method)
    with pytest.raises(SpecificationError, match="needs anchor"):
        equate(xa, ya, method=CircleArc(midpoint="levine_observed"))


@pytest.mark.parametrize(
    ("method", "name", "details", "fields"),
    [
        ("tucker", "tucker", fe.TuckerDetails, ("synthetic_weight", "gamma", "synthetic_moments")),
        (
            LevineObserved(anchor="internal"),
            "levine_observed",
            fe.LevineObservedDetails,
            ("anchor", "synthetic_weight", "gamma", "synthetic_moments"),
        ),
        (LevineTrue(anchor="external"), "levine_true", fe.LevineTrueDetails, ("anchor", "gamma")),
        (
            "braun_holland",
            "braun_holland",
            fe.BraunHollandDetails,
            ("synthetic_weight", "synthetic_moments"),
        ),
        (
            "frequency_estimation",
            "frequency_estimation",
            fe.FrequencyEstimationDetails,
            ("synthetic_weight", "synthetic_moments"),
        ),
        (
            "chained_equipercentile",
            "chained_equipercentile",
            fe.ChainedEquipercentileDetails,
            ("anchor_distributions",),
        ),
        (
            "nominal_weights",
            "nominal_weights",
            fe.NominalWeightsDetails,
            (
                "n_items_x",
                "n_items_y",
                "n_items_anchor",
                "synthetic_weight",
                "gamma",
                "synthetic_moments",
            ),
        ),
    ],
)
def test_details_hold_the_fields_of_the_method(
    method: Any, name: str, details: type, fields: tuple[str, ...]
) -> None:
    xa, ya = _anchor_groups()
    result = equate(xa, ya, method=method)
    assert result.method == name
    assert result.details is not None and type(result.details) is details
    assert tuple(field.name for field in dataclasses.fields(result.details)) == fields
    assert all(getattr(result.details, field) is not None for field in fields)
    if isinstance(method, str) and name != "nominal_weights":
        assert result.method_options is None
    elif not isinstance(method, str):
        assert result.method_options == method
        assert isinstance(result.details, (fe.LevineObservedDetails, fe.LevineTrueDetails))
        assert result.details.anchor == method.anchor


def test_methods_that_resolve_nothing_have_no_details() -> None:
    xa, ya = _anchor_groups()
    assert equate(xa, ya, method="chained_linear").details is None
    for method in ("identity", "mean", "linear", "equipercentile"):
        assert equate(xa.x, ya.x, method=method).details is None
        assert equate(xa, method=method).details is None


def test_circle_arc_takes_a_levine_middle_point() -> None:
    xa, ya = _anchor_groups()
    result = equate(xa, ya, method=CircleArc(midpoint=LevineObserved(anchor="external")))
    assert isinstance(result.details, fe.CircleArcDetails)
    middle = result.details.midpoint_details
    assert isinstance(middle, fe.LevineObservedDetails)
    assert middle.anchor == "external" and middle.synthetic_moments is None
    assert result.details.midpoint_method == "levine_observed"
    linear = equate(xa, ya, method=LevineObserved(anchor="external"))
    assert isinstance(linear.details, fe.LevineObservedDetails)
    assert linear.details.synthetic_moments is not None
    means = tuple(linear.details.synthetic_moments["mean"])
    assert result.details.midpoint == pytest.approx(means)
    assert middle.gamma == linear.details.gamma


# --------------------------------------------------------------------------------- design
def test_design_states_and_checks_what_the_inputs_determine() -> None:
    xa, ya = _anchor_groups()
    x, y = _forms()
    cases: list[tuple[tuple[Any, ...], str, str]] = [
        ((x, y), "equivalent_groups", "linear"),
        ((xa,), "single_group", "linear"),
        ((xa, ya), "nonequivalent_groups", "tucker"),
    ]
    for data, design, method in cases:
        given = equate(*data, method=method, design=design)  # type: ignore[arg-type]
        inferred = equate(*data, method=method)  # type: ignore[arg-type]
        assert given.design == inferred.design == design
        _same(given, inferred)
        for other in ("equivalent_groups", "single_group", "nonequivalent_groups"):
            if other != design:
                with pytest.raises(SpecificationError, match="does not agree with the inputs"):
                    equate(*data, method=method, design=other)  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="Unknown design"):
        equate(x, y, design="chained")  # type: ignore[arg-type]


# ------------------------------------------------------------------- the deprecated forms
@pytest.mark.parametrize("anchor", ["internal", "external"])
def test_deprecated_anchor_argument(anchor: Any) -> None:
    xa, ya = _anchor_groups()
    pairs: list[tuple[Any, Any]] = [
        ("levine_observed", LevineObserved(anchor=anchor)),
        ("levine_true", LevineTrue(anchor=anchor)),
        (
            CircleArc(midpoint="levine_observed"),
            CircleArc(midpoint=LevineObserved(anchor=anchor)),
        ),
    ]
    for old, new in pairs:
        with pytest.warns(DeprecationWarning, match="argument anchor of equate"):
            deprecated = equate(xa, ya, method=old, anchor=anchor, standard_error="analytic")
        current = equate(xa, ya, method=new, standard_error="analytic")
        np.testing.assert_array_equal(deprecated.equated, current.equated)
        assert deprecated.see is not None and current.see is not None
        np.testing.assert_array_equal(deprecated.see, current.see)
        assert deprecated.details == current.details
        if isinstance(old, str):
            # The result reports the object that replaces the deprecated form.
            assert deprecated.method_options == new
    # Methods that have no use for the anchor took it silently in 0.1; they still do, and warn.
    with pytest.warns(DeprecationWarning, match="argument anchor of equate"):
        _same(equate(xa, ya, method="tucker", anchor=anchor), equate(xa, ya, method="tucker"))


def test_deprecated_bootstrap_arguments() -> None:
    xa, ya = _anchor_groups()
    x, y = _forms()
    current = equate(x, y, method="linear", standard_error=Bootstrap(rng=5, n_replications=40))
    with pytest.warns(DeprecationWarning, match="standard_error=Bootstrap"):
        deprecated = equate(
            x, y, method="linear", standard_error="bootstrap", n_replications=40, rng=5
        )
    _same(deprecated, current)
    assert deprecated.standard_error_method == current.standard_error_method == "bootstrap"
    assert deprecated.n_replications == current.n_replications == 40
    assert deprecated.bootstrap_mean is not None and current.bootstrap_mean is not None
    np.testing.assert_array_equal(deprecated.bootstrap_mean, current.bootstrap_mean)
    # The default number of replications is the same in both forms.
    with pytest.warns(DeprecationWarning, match="standard_error=Bootstrap"):
        deprecated = equate(xa, ya, method="tucker", standard_error="bootstrap", rng=5)
    _same(deprecated, equate(xa, ya, method="tucker", standard_error=Bootstrap(rng=5)))
    assert deprecated.n_replications == 1000
    # Without rng the string cannot work: it warns, then the missing generator is an error.
    with (
        pytest.warns(DeprecationWarning, match="standard_error=Bootstrap"),
        pytest.raises(SpecificationError, match="rng"),
    ):
        equate(x, y, standard_error="bootstrap")
    # rng and n_replications were ignored without the bootstrap; they still are, and warn.
    with pytest.warns(DeprecationWarning, match="standard_error=Bootstrap"):
        _same(equate(x, y, rng=1), equate(x, y))


def test_old_and_new_form_together_are_an_error() -> None:
    xa, ya = _anchor_groups()
    x, y = _forms()
    for method in (
        LevineObserved(anchor="internal"),
        LevineTrue(anchor="internal"),
        CircleArc(midpoint=LevineObserved(anchor="internal")),
    ):
        with pytest.raises(SpecificationError, match="anchor was given both"):
            equate(xa, ya, method=method, anchor="internal")
    for old in ({"rng": 1}, {"n_replications": 50}, {"rng": 1, "n_replications": 50}):
        with pytest.raises(SpecificationError, match="was given both"):
            equate(x, y, standard_error=Bootstrap(rng=1), **old)  # type: ignore[arg-type]


def test_deprecated_result_fields() -> None:
    xa, ya = _anchor_groups()
    tucker = equate(xa, ya, method="tucker")
    assert isinstance(tucker.details, fe.TuckerDetails)
    with pytest.warns(DeprecationWarning, match=r"use result\.details\.gamma"):
        assert tucker.gamma == tucker.details.gamma
    with pytest.warns(DeprecationWarning, match="EquatingResult.synthetic_weight"):
        assert tucker.synthetic_weight == tucker.details.synthetic_weight
    with pytest.warns(DeprecationWarning, match="EquatingResult.synthetic_moments"):
        assert tucker.synthetic_moments is tucker.details.synthetic_moments
    # A field the method does not have was None in 0.1 and still is.
    with pytest.warns(DeprecationWarning, match="EquatingResult.anchor "):
        assert tucker.anchor is None
    with pytest.warns(DeprecationWarning, match="EquatingResult.anchor_distributions"):
        assert tucker.anchor_distributions is None
    levine = equate(xa, ya, method=LevineTrue(anchor="external"))
    with pytest.warns(DeprecationWarning, match="EquatingResult.anchor "):
        assert levine.anchor == "external"
    with pytest.warns(DeprecationWarning, match="EquatingResult.synthetic_weight"):
        assert levine.synthetic_weight is None
    chained = equate(xa, ya, method="chained_equipercentile")
    assert isinstance(chained.details, fe.ChainedEquipercentileDetails)
    with pytest.warns(DeprecationWarning, match="EquatingResult.anchor_distributions"):
        assert chained.anchor_distributions is chained.details.anchor_distributions
    linear = equate(xa.x, ya.x, method="linear")
    with pytest.warns(DeprecationWarning, match="EquatingResult.gamma"):
        assert linear.gamma is None
    arc = equate(xa, ya, method=CircleArc(midpoint="tucker"))
    with pytest.warns(DeprecationWarning, match=r"use result\.details\.midpoint_details\.gamma"):
        assert arc.gamma == tucker.details.gamma


def test_deprecated_seed_method() -> None:
    x, y = _forms()
    smooth_x, smooth_y = fe.presmooth(x, degree=3), fe.presmooth(y, degree=3)
    kernel = kernel_equate(smooth_x, smooth_y)
    linear = kernel_equate(smooth_x, smooth_y, linear=True)
    current = kernel.standard_error_of_difference(linear)
    with pytest.warns(DeprecationWarning, match="standard_error_of_difference"):
        deprecated = kernel.seed(linear)
    assert list(current.columns) == ["score", "difference", "seed"]
    np.testing.assert_array_equal(deprecated.to_numpy(), current.to_numpy())


def test_name_of_the_standard_error_method_is_a_field_and_the_old_name_is_deprecated() -> None:
    x, y = _forms()
    methods: tuple[tuple[Any, str], ...] = (
        ("analytic", "analytic"),
        ("analytic_normal", "analytic_normal"),
        (Bootstrap(rng=3, n_replications=20), "bootstrap"),
    )
    for standard_error, name in methods:
        result = equate(x, y, method="linear", standard_error=standard_error)
        assert result.standard_error_method == name
        with pytest.warns(DeprecationWarning, match="standard_error_method"):
            assert result.standard_error == name
    plain = equate(x, y, method="linear")
    assert plain.standard_error_method is None and plain.see is None
    with pytest.warns(DeprecationWarning, match="0.3.0"):
        assert plain.standard_error is None
    # The old name is no longer a field: it cannot be set when a result is copied.
    with pytest.raises(TypeError):
        dataclasses.replace(plain, standard_error="analytic")  # type: ignore[call-arg]
