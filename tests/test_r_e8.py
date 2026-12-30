"""E8 against R: small-sample methods (DESIGN.md §7, cases Q13-Q16).

Reference values (``validation/r/equate_e8_reference.R``):

- ``equate``: R ``equate`` (nominal weights, circle-arc, ``composite`` with the identity,
  ``bootstrap``).
- ``independent``: the formulas of DESIGN.md §4.10 written out in R with population moments.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest

from flexpyequate import (
    BivariateScoreDistribution,
    Bootstrap,
    CircleArc,
    CircleArcDetails,
    EquatingResult,
    NominalWeights,
    NominalWeightsDetails,
    ScoreDistribution,
    equate,
)
from flexpyequate.errors import SparseDataWarning

from ._reference import detail, equate_flat, load_reference, with_method_object

REFERENCE = load_reference("e8_small_sample")
EG = {case["name"]: case for case in REFERENCE["eg_cases"]}
SG = {case["name"]: case for case in REFERENCE["sg_cases"]}
NEAT = {case["name"]: case for case in REFERENCE["neat_cases"]}
SOURCES = ("equate", "independent")

COEFFICIENT_TOL = 1e-10
EQUATED_TOL = 1e-9
CIRCLE_RTOL = 1e-9
EQUIPERCENTILE_TOL = 1e-6  # equate rounds percentile ranks to 10 decimals
N_REPLICATIONS = 2000
BOOTSTRAP_RTOL = 0.12
BOOTSTRAP_MEAN_RTOL = 0.06


def _forms(case: dict[str, Any]) -> tuple[ScoreDistribution, ScoreDistribution]:
    return (
        ScoreDistribution.from_frequencies(
            scores=case["x_scores"], frequencies=case["x_frequencies"]
        ),
        ScoreDistribution.from_frequencies(
            scores=case["y_scores"], frequencies=case["y_frequencies"]
        ),
    )


def _joints(case: dict[str, Any]) -> tuple[BivariateScoreDistribution, BivariateScoreDistribution]:
    return (
        BivariateScoreDistribution.from_frequencies(
            x_scores=case["x_scores"],
            y_scores=case["anchor_scores"],
            frequencies=case["x_joint_frequencies"],
        ),
        BivariateScoreDistribution.from_frequencies(
            x_scores=case["y_scores"],
            y_scores=case["anchor_scores"],
            frequencies=case["y_joint_frequencies"],
        ),
    )


def _n_items(details: NominalWeightsDetails) -> tuple[float, float, float]:
    return details.n_items_x, details.n_items_y, details.n_items_anchor


def _check_arc(
    result: EquatingResult, reference: dict[str, Any], keep: np.ndarray | slice = slice(None)
) -> None:
    details = result.details
    assert isinstance(details, CircleArcDetails)
    assert details.midpoint == pytest.approx(reference["midpoint"], abs=COEFFICIENT_TOL)
    np.testing.assert_allclose(
        result.equated[keep], np.asarray(reference["equated"])[keep], rtol=0, atol=EQUATED_TOL
    )
    assert details.center is not None
    radius = reference["radius"]
    assert details.radius == pytest.approx(radius, rel=CIRCLE_RTOL)
    np.testing.assert_allclose(
        details.center, reference["center"], rtol=0, atol=CIRCLE_RTOL * radius
    )


def _interior(distribution: ScoreDistribution) -> np.ndarray:
    """Scores whose percentile rank is strictly between 0 and 1 (DESIGN.md §7)."""
    rank = distribution.percentile_rank(distribution.scores) / 100
    return np.asarray((rank > 1e-9) & (rank < 1 - 1e-9))


# ----------------------------------------------------------------- Q13: nominal weights
WEIGHTED = [(name, index) for name in sorted(NEAT) for index in range(len(NEAT[name]["weights"]))]
WEIGHTED_IDS = [f"{name}-w{NEAT[name]['weights'][index]['weight']:.3f}" for name, index in WEIGHTED]


@pytest.mark.parametrize(("name", "index"), WEIGHTED, ids=WEIGHTED_IDS)
@pytest.mark.parametrize("source", SOURCES)
def test_nominal_weights(name: str, index: int, source: str) -> None:
    case = NEAT[name]
    entry = case["weights"][index]
    reference = entry["nominal_weights"][source]
    xa, ya = _joints(case)
    result = equate(xa, ya, method="nominal_weights", synthetic_weight=entry["weight"])
    assert result.slope == 1.0
    assert result.intercept == pytest.approx(reference["intercept"], abs=COEFFICIENT_TOL)
    assert detail(result, "gamma") == pytest.approx(reference["gamma"], abs=COEFFICIENT_TOL)
    assert isinstance(result.details, NominalWeightsDetails)
    assert _n_items(result.details) == tuple(map(float, case["n_items"]))
    assert detail(result, "synthetic_moments") is not None
    np.testing.assert_allclose(
        detail(result, "synthetic_moments")["mean"],
        reference["synthetic_mean"],
        rtol=0,
        atol=COEFFICIENT_TOL,
    )
    np.testing.assert_allclose(result.equated, reference["equated"], rtol=0, atol=COEFFICIENT_TOL)
    explicit = equate(
        xa,
        ya,
        method=NominalWeights(
            n_items_x=case["n_items"][0],
            n_items_y=case["n_items"][1],
            n_items_anchor=case["n_items"][2],
        ),
        synthetic_weight=entry["weight"],
    )
    np.testing.assert_array_equal(explicit.equated, result.equated)


def test_nominal_weights_default_weight_is_proportional_to_sample_size() -> None:
    case = NEAT["kb_neat"]
    xa, ya = _joints(case)
    result = equate(xa, ya, method="nominal_weights")
    assert detail(result, "synthetic_weight") == pytest.approx(
        case["weights"][0]["weight"], abs=1e-15
    )
    np.testing.assert_allclose(
        result.equated,
        case["weights"][0]["nominal_weights"]["equate"]["equated"],
        rtol=0,
        atol=COEFFICIENT_TOL,
    )


# ----------------------------------------------------------------- Q14: circle-arc
EG_ARCS = [(name, index) for name in sorted(EG) for index in range(len(EG[name]["circle_arc"]))]
EG_ARC_IDS = [
    f"{name}-{EG[name]['circle_arc'][index]['points']}-{EG[name]['circle_arc'][index]['arc']}"
    for name, index in EG_ARCS
]


@pytest.mark.parametrize(("name", "index"), EG_ARCS, ids=EG_ARC_IDS)
@pytest.mark.parametrize("source", SOURCES)
def test_circle_arc_equivalent_groups(name: str, index: int, source: str) -> None:
    case = EG[name]
    entry = case["circle_arc"][index]
    x, y = _forms(case)
    options: dict[str, Any] = {}
    if entry["points"] != "score_range":
        options = {
            "low_point": tuple(entry["low_point"]),
            "high_point": tuple(entry["high_point"]),
        }
    result = equate_flat(x, y, method=CircleArc(arc=entry["arc"], **options))
    assert isinstance(result.details, CircleArcDetails)
    assert result.details.low_point == tuple(entry["low_point"])
    assert result.details.high_point == tuple(entry["high_point"])
    # Outside the end points equate continues the line through them; flexpyequate and the
    # independent implementation join each end point to the end of the score scale
    # (Livingston & Kim, 2009; DESIGN.md §7, known differences).
    scores = np.asarray(case["x_scores"], dtype=float)
    keep: np.ndarray | slice = slice(None)
    if source == "equate":
        keep = (scores >= entry["low_point"][0]) & (scores <= entry["high_point"][0])
    _check_arc(result, entry[source], keep)
    np.testing.assert_allclose(
        result.transform(scores)[keep],
        np.asarray(entry[source]["equated"])[keep],
        rtol=0,
        atol=EQUATED_TOL,
    )


@pytest.mark.parametrize("arc", ["simplified", "symmetric"])
@pytest.mark.parametrize("source", SOURCES)
def test_circle_arc_single_group(arc: str, source: str) -> None:
    case = SG["single_group"]
    joint = BivariateScoreDistribution.from_frequencies(
        x_scores=case["x_scores"], y_scores=case["y_scores"], frequencies=case["joint_frequencies"]
    )
    entry = next(item for item in case["circle_arc"] if item["arc"] == arc)
    result = equate(joint, method=CircleArc(arc=arc))  # type: ignore[arg-type]
    assert result.design == "single_group"
    _check_arc(result, entry[source])


NEAT_ARCS = [
    (name, index, position)
    for name, index in WEIGHTED
    for position in range(len(NEAT[name]["weights"][index]["circle_arc"]))
]


def _neat_arc_id(item: tuple[str, int, int]) -> str:
    name, index, position = item
    entry = NEAT[name]["weights"][index]
    arc = entry["circle_arc"][position]
    return f"{name}-w{entry['weight']:.3f}-{arc['midpoint_method']}-{arc['arc']}"


@pytest.mark.parametrize(
    ("name", "index", "position"), NEAT_ARCS, ids=[_neat_arc_id(item) for item in NEAT_ARCS]
)
@pytest.mark.parametrize("source", SOURCES)
def test_circle_arc_synthetic_midpoints(name: str, index: int, position: int, source: str) -> None:
    case = NEAT[name]
    entry = case["weights"][index]
    arc = entry["circle_arc"][position]
    method = arc["midpoint_method"]
    xa, ya = _joints(case)
    # equate mixes counts in its Braun-Holland distributions: its effective weight (DESIGN.md §7).
    weight = entry["braun_holland_weight"] if method == "braun_holland" else entry["weight"]
    result = equate_flat(
        xa,
        ya,
        method=CircleArc(arc=arc["arc"], midpoint=method),
        synthetic_weight=weight,
        anchor=case["anchor"] if method == "levine_observed" else None,
    )
    assert isinstance(result.details, CircleArcDetails)
    assert result.details.midpoint_method == method
    _check_arc(result, arc[source])


CHAINED_ARCS = [
    (name, position)
    for name in sorted(NEAT)
    for position in range(len(NEAT[name]["circle_arc_chained"]))
]


@pytest.mark.parametrize(("name", "position"), CHAINED_ARCS)
@pytest.mark.parametrize("source", SOURCES)
def test_circle_arc_chained_midpoints(name: str, position: int, source: str) -> None:
    case = NEAT[name]
    arc = case["circle_arc_chained"][position]
    xa, ya = _joints(case)
    result = equate(xa, ya, method=CircleArc(arc=arc["arc"], midpoint=arc["midpoint_method"]))
    assert detail(result, "synthetic_weight") is None
    _check_arc(result, arc[source])


# ----------------------------------------------------------------- Q15: synthetic function
def _synthetic_entries(cases: dict[str, dict[str, Any]]) -> list[tuple[str, int]]:
    return [
        (name, index)
        for name in sorted(cases)
        for index in range(len(cases[name].get("synthetic", [])))
    ]


def _synthetic_id(cases: dict[str, dict[str, Any]], item: tuple[str, int]) -> str:
    entry = cases[item[0]]["synthetic"][item[1]]
    return f"{item[0]}-{entry['method']}-w{entry['identity_weight']}"


EG_SYNTHETIC = _synthetic_entries(EG)
NEAT_SYNTHETIC = _synthetic_entries(NEAT)


def _check_synthetic(
    entry: dict[str, Any], distributions: tuple[Any, Any], options: dict[str, Any]
) -> None:
    method = entry["method"]
    weight = entry["identity_weight"]
    x_margin = distributions[0] if isinstance(distributions[0], ScoreDistribution) else None
    for source in SOURCES:
        if source not in entry:
            continue
        # equate's variances divide by N - 1, the independent implementation by N.
        ddof = 1 if source == "equate" else 0
        result = equate_flat(
            *distributions, method=method, ddof=ddof, identity_weight=weight, **options
        )
        assert result.identity_weight == weight
        if method.endswith("equipercentile"):
            margin = x_margin if x_margin is not None else distributions[0].x
            keep = _interior(margin)
            np.testing.assert_allclose(
                result.equated[keep],
                np.asarray(entry[source])[keep],
                rtol=0,
                atol=EQUIPERCENTILE_TOL,
            )
        else:
            np.testing.assert_allclose(result.equated, entry[source], rtol=0, atol=EQUATED_TOL)


@pytest.mark.parametrize(
    ("name", "index"), EG_SYNTHETIC, ids=[_synthetic_id(EG, item) for item in EG_SYNTHETIC]
)
def test_synthetic_function_equivalent_groups(name: str, index: int) -> None:
    case = EG[name]
    _check_synthetic(case["synthetic"][index], _forms(case), {})


@pytest.mark.parametrize(
    ("name", "index"), NEAT_SYNTHETIC, ids=[_synthetic_id(NEAT, item) for item in NEAT_SYNTHETIC]
)
def test_synthetic_function_anchor_test(name: str, index: int) -> None:
    case = NEAT[name]
    _check_synthetic(case["synthetic"][index], _joints(case), {})


# ----------------------------------------------------------------- Q16: bootstrap
@pytest.mark.parametrize("entry", REFERENCE["bootstraps"], ids=lambda entry: str(entry["name"]))
def test_bootstrap_against_equate(entry: dict[str, Any]) -> None:
    """Statistical agreement of two bootstrap estimates (ours and equate::bootstrap)."""
    data = entry["data"]
    distributions: tuple[Any, Any] = _joints(NEAT[data]) if data in NEAT else _forms(EG[data])
    options = with_method_object(
        {key: entry[key] for key in ("method", "arc", "midpoint") if key in entry}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SparseDataWarning)
        result = equate_flat(
            *distributions,
            standard_error=Bootstrap(rng=20261230, n_replications=N_REPLICATIONS),
            **options,
        )
    assert result.see is not None
    reference = entry["equate"]
    assert reference["reps"] == N_REPLICATIONS
    theirs = np.asarray(reference["se"])
    # The arc is pinned at the end points: both standard errors are zero there.
    keep = theirs > 1e-8
    assert np.all(np.asarray(result.see)[~keep] < 1e-8)
    ratio = np.asarray(result.see)[keep] / theirs[keep]
    assert np.max(np.abs(ratio - 1)) < BOOTSTRAP_RTOL
    assert abs(float(np.mean(ratio)) - 1) < BOOTSTRAP_MEAN_RTOL
