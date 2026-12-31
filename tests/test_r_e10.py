"""E10 against R: bootstrap bias and RMSE, bootstrap SEED, averages, chains, invariance.

Reference values (``validation/r/equate_e10_reference.R``):

- R ``equate``: ``bootstrap(crit = , eqs = TRUE)``, ``bootstrap(args = list(...))`` with two
  methods on the same bootstrap samples, ``composite()``, ``equate(scores, y = equating)``.
- Population invariance: the formulas of Dorans & Holland (2000) written out in R on the
  equatings of ``equate``.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest

from flexpyequate import (
    BivariateScoreDistribution,
    Bootstrap,
    ScoreDistribution,
    average_equatings,
    compose_equatings,
    equate,
    population_invariance,
    standard_error_of_difference,
)
from flexpyequate.equating import _bootstrap_summary
from flexpyequate.errors import SparseDataWarning

from ._reference import load_reference

REFERENCE = load_reference("e10_evaluation")
DATA = REFERENCE["data"]
N_REPLICATIONS = 2000
BOOTSTRAP_RTOL = 0.12
BOOTSTRAP_MEAN_RTOL = 0.06


def _form(frequencies: list[float]) -> ScoreDistribution:
    return ScoreDistribution.from_frequencies(
        scores=range(len(frequencies)), frequencies=frequencies
    )


def _data(name: str) -> tuple[Any, Any]:
    """Return the two samples of a data set: ``act`` (equivalent groups) or ``kb`` (anchor)."""
    if name == "act":
        return _form(DATA["act"]["x"]), _form(DATA["act"]["y"])
    joints = []
    for key in ("x", "y"):
        frequencies = np.asarray(DATA["kb"][key], dtype=np.float64)
        joints.append(
            BivariateScoreDistribution.from_frequencies(
                x_scores=range(frequencies.shape[0]),
                y_scores=range(frequencies.shape[1]),
                frequencies=frequencies,
            )
        )
    return joints[0], joints[1]


def _form_x(name: str) -> ScoreDistribution:
    x = _data(name)[0]
    return x if isinstance(x, ScoreDistribution) else x.x


def _central(distribution: ScoreDistribution) -> np.ndarray:
    """Scores away from the ends, where the two packages define the equated score alike."""
    rank = distribution.percentile_rank(distribution.scores) / 100
    return np.asarray((rank > 0.02) & (rank < 0.98))


def _inside(distribution: ScoreDistribution, values: Any) -> np.ndarray:
    """Scores whose percentile rank lies strictly between 0 and 1 (known difference, E1)."""
    rank = distribution.percentile_rank(np.asarray(values, dtype=np.float64)) / 100
    return np.asarray((rank > 0) & (rank < 1))


# ----------------------------------------------------------------- Q21: bias and RMSE
def test_bootstrap_summary_of_equates_replications() -> None:
    """Mean, standard error, bias and RMSE computed from R's own bootstrap replications."""
    case = next(case for case in REFERENCE["bias_cases"] if "replications" in case)
    replications = np.asarray(case["replications"], dtype=np.float64)
    assert replications.shape[0] == case["reps"]
    see, mean, bias, rmse = _bootstrap_summary(replications, np.asarray(case["criterion"]))
    np.testing.assert_allclose(mean, case["mean"], rtol=0, atol=1e-11)
    np.testing.assert_allclose(see, case["se"], rtol=0, atol=1e-11)
    np.testing.assert_allclose(bias, case["bias"], rtol=0, atol=1e-11)
    np.testing.assert_allclose(rmse, case["rmse"], rtol=0, atol=1e-11)


@pytest.mark.parametrize(
    "case",
    [case for case in REFERENCE["bias_cases"] if "replications" not in case],
    ids=lambda case: str(case["name"]),
)
def test_bootstrap_bias_and_rmse_against_equate(case: dict[str, Any]) -> None:
    """Statistical agreement of two bootstrap estimates of bias and RMSE."""
    x, y = _data("act")
    result = equate(
        x,
        y,
        method=case["method"],
        ddof=1,
        standard_error=Bootstrap(
            rng=20261230, n_replications=N_REPLICATIONS, criterion=case["criterion"]
        ),
    )
    assert case["reps"] == N_REPLICATIONS
    assert result.see is not None
    assert result.bootstrap_bias is not None
    assert result.bootstrap_rmse is not None
    keep = _central(x)
    theirs_se = np.asarray(case["se"])[keep]
    # The bias is a mean over the replications: its Monte Carlo error is se / sqrt(B) in each
    # of the two estimates.
    tolerance = 5 * np.sqrt(2 / N_REPLICATIONS) * theirs_se + 1e-3
    difference = np.asarray(result.bootstrap_bias)[keep] - np.asarray(case["bias"])[keep]
    assert np.all(np.abs(difference) < tolerance)
    ratio = np.asarray(result.bootstrap_rmse)[keep] / np.asarray(case["rmse"])[keep]
    assert np.max(np.abs(ratio - 1)) < BOOTSTRAP_RTOL
    assert abs(float(np.mean(ratio)) - 1) < BOOTSTRAP_MEAN_RTOL


# ----------------------------------------------------------------- Q22: bootstrap SEED
@pytest.mark.parametrize("case", REFERENCE["seed_cases"], ids=lambda case: str(case["name"]))
def test_bootstrap_seed_against_equate(case: dict[str, Any]) -> None:
    """SD of the differences of two methods on the same bootstrap samples, ours and R's."""
    x, y = _data(case["data"])
    options: dict[str, Any] = {}
    if case["first"] == "frequency_estimation":
        # equate mixes counts: its effective weight of population 1 (DESIGN.md §7).
        weight = x.n / (x.n + y.n)
        options["synthetic_weight"] = weight * x.n / (weight * x.n + (1 - weight) * y.n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SparseDataWarning)
        table = standard_error_of_difference(
            x,
            y,
            methods=(case["first"], case["second"]),
            ddof=1,
            standard_error=Bootstrap(rng=20261230, n_replications=N_REPLICATIONS),
            **options,
        )
    assert case["reps"] == N_REPLICATIONS
    linear = case["first"] == "tucker"
    keep = np.ones(table.shape[0], dtype=bool) if linear else _central(_form_x(case["data"]))
    ratio = table["seed"].to_numpy()[keep] / np.asarray(case["seed"])[keep]
    assert np.max(np.abs(ratio - 1)) < BOOTSTRAP_RTOL
    assert abs(float(np.mean(ratio)) - 1) < BOOTSTRAP_MEAN_RTOL


# ----------------------------------------------------------------- Q23: weighted averages
@pytest.mark.parametrize("case", REFERENCE["average_cases"], ids=lambda case: str(case["name"]))
def test_average_against_composite(case: dict[str, Any]) -> None:
    x, y = _data(case["data"])
    components = [equate(x, y, method=method, ddof=1) for method in case["methods"]]
    average = average_equatings(components, weights=case["weights"])
    form_x = _form_x(case["data"])
    inside = _inside(form_x, average.scores)
    np.testing.assert_allclose(
        average.equated[inside], np.asarray(case["equated"])[inside], rtol=0, atol=5e-7
    )
    between = np.asarray(case["between"])
    inside = _inside(form_x, between)
    np.testing.assert_allclose(
        average.transform(between)[inside],
        np.asarray(case["between_equated"])[inside],
        rtol=0,
        atol=5e-7,
    )
    assert average.weights == tuple(case["weights"])


# ----------------------------------------------------------------- Q24: chains
@pytest.mark.parametrize("case", REFERENCE["chain_cases"], ids=lambda case: str(case["name"]))
def test_chain_against_equate(case: dict[str, Any]) -> None:
    forms = {name: _form(frequencies) for name, frequencies in DATA["chain"].items()}
    names = case["forms"]
    links = [
        equate(forms[first], forms[second], method=method, ddof=1)
        for first, second, method in zip(names[:-1], names[1:], case["methods"], strict=True)
    ]
    chain = compose_equatings(links)
    np.testing.assert_allclose(chain.equated, case["equated"], rtol=0, atol=5e-7)
    np.testing.assert_array_equal(chain.scores, forms[names[0]].scores)
    np.testing.assert_array_equal(chain.target_scores, forms[names[-1]].scores)


# ----------------------------------------------------------------- Q25: population invariance
@pytest.mark.parametrize("case", REFERENCE["invariance_cases"], ids=lambda case: str(case["name"]))
def test_population_invariance_against_formulas_in_r(case: dict[str, Any]) -> None:
    groups = DATA["invariance"][case["data"]]
    x_total = _form(np.sum([group["x"] for group in groups], axis=0).tolist())
    y_total = _form(np.sum([group["y"] for group in groups], axis=0).tolist())
    total = equate(x_total, y_total, method=case["method"], ddof=1)
    subgroups = [
        equate(_form(group["x"]), _form(group["y"]), method=case["method"], ddof=1)
        for group in groups
    ]
    for key, weights in (("default", None), ("given", case["given_weights"])):
        result = population_invariance(total, subgroups, weights=weights)
        reference = case[key]
        np.testing.assert_allclose(result.rmsd, reference["rmsd"], rtol=0, atol=5e-8)
        assert result.remsd == pytest.approx(reference["remsd"], abs=5e-9)
        assert result.sd_y == pytest.approx(reference["sd_y"], abs=1e-12)
    default = population_invariance(total, subgroups)
    np.testing.assert_allclose(default.weights, case["default_weights"], rtol=0, atol=1e-14)
