"""Kernel equating with covariates and log-linear models with additional terms (E11).

Theoretical values (DESIGN.md §7, case T9): identities with post-stratification, special
cases by hand, a population in which the true equating function is known, and a delta method
with numerical derivatives.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import binom

from flexpyequate import (
    BivariateScoreDistribution,
    ScoreDistribution,
    kernel_equate,
    presmooth,
)
from flexpyequate.errors import SpecificationError

RNG = np.random.default_rng(20261231)
N_CELLS = 6


def _sample(n: int, shift: float, n_items: int) -> BivariateScoreDistribution:
    ability = RNG.normal(shift, 1.0, n)
    cell = np.clip(np.round(2.5 + 1.2 * ability + RNG.normal(0, 0.9, n)), 0, N_CELLS - 1)
    score = RNG.binomial(n_items, 1 / (1 + np.exp(-ability)))
    return BivariateScoreDistribution.from_scores(
        score, cell, x_scores=np.arange(n_items + 1), y_scores=np.arange(N_CELLS)
    )


P = _sample(2500, 0.0, 16)
Q = _sample(2200, 0.3, 18)


def _table(frequencies: np.ndarray) -> BivariateScoreDistribution:
    return BivariateScoreDistribution.from_frequencies(
        x_scores=np.arange(frequencies.shape[0]),
        y_scores=np.arange(frequencies.shape[1]),
        frequencies=frequencies,
    )


def _factor_terms(n_scores: int, n_cells: int = N_CELLS) -> dict[str, np.ndarray]:
    """Indicators of the combinations 1.. and their products with the score."""
    score = np.linspace(-1.0, 1.0, n_scores)
    terms: dict[str, np.ndarray] = {}
    for cell in range(1, n_cells):
        indicator = (np.arange(n_cells) == cell).astype(float)
        terms[f"cell={cell}"] = np.ones((n_scores, 1)) * indicator
        terms[f"score:cell={cell}"] = score[:, None] * indicator
    return terms


# ----------------------------------------------------------------- the design
@pytest.mark.parametrize("weight", [None, 0.0, 0.3, 1.0])
@pytest.mark.parametrize("presmoothed", [False, True])
def test_same_numbers_as_post_stratification(weight: float | None, presmoothed: bool) -> None:
    if presmoothed:
        x: object = presmooth(P, degree=(4, 3))
        y: object = presmooth(Q, degree=(4, 3))
    else:
        x, y = P, Q
    covariates = kernel_equate(x, y, design="covariates", synthetic_weight=weight)  # type: ignore[arg-type]
    anchor = kernel_equate(x, y, design="post_stratification", synthetic_weight=weight)  # type: ignore[arg-type]
    assert covariates.design == "covariates"
    np.testing.assert_array_equal(covariates.equated, anchor.equated)
    np.testing.assert_array_equal(covariates.see, anchor.see)
    assert covariates.synthetic_weight == anchor.synthetic_weight
    assert covariates.bandwidth_x == anchor.bandwidth_x
    if weight is None:
        assert covariates.synthetic_weight == pytest.approx(P.n / (P.n + Q.n))
    assert "covariates" in repr(covariates)


@pytest.mark.parametrize("weight", [0.0, 0.4, 1.0])
def test_by_hand(weight: float) -> None:
    """Wiberg & Bränberg (2015), eqs. 2-5, written out."""
    p, q = P.probabilities, Q.probabilities
    t_p, t_q = p.sum(axis=0), q.sum(axis=0)
    r_p, s_q = p.sum(axis=1), q.sum(axis=1)
    r_q = (p / t_p) @ t_q
    s_p = (q / t_q) @ t_p
    result = kernel_equate(P, Q, design="covariates", synthetic_weight=weight)
    np.testing.assert_allclose(
        result.x.probabilities, weight * r_p + (1 - weight) * r_q, rtol=1e-13
    )
    np.testing.assert_allclose(
        result.y.probabilities, weight * s_p + (1 - weight) * s_q, rtol=1e-13
    )
    assert result.x.n == pytest.approx(P.n + Q.n)


def test_covariates_independent_of_the_scores() -> None:
    """Then the covariates carry no information: the margins, for every weight."""
    r = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
    s = np.array([0.05, 0.15, 0.3, 0.3, 0.2])
    t_p = np.array([0.5, 0.3, 0.2])
    t_q = np.array([0.2, 0.3, 0.5])
    x = _table(1000 * np.outer(r, t_p))
    y = _table(1200 * np.outer(s, t_q))
    equivalent_groups = kernel_equate(
        ScoreDistribution.from_frequencies(scores=range(5), frequencies=1000 * r),
        ScoreDistribution.from_frequencies(scores=range(5), frequencies=1200 * s),
        bandwidth_x=0.6,
        bandwidth_y=0.6,
    )
    for weight in (0.0, 0.25, 1.0):
        result = kernel_equate(
            x, y, design="covariates", synthetic_weight=weight, bandwidth_x=0.6, bandwidth_y=0.6
        )
        np.testing.assert_allclose(result.x.probabilities, r, rtol=1e-13)
        np.testing.assert_allclose(result.y.probabilities, s, rtol=1e-13)
        np.testing.assert_allclose(result.equated, equivalent_groups.equated, atol=1e-11)


def test_recovers_the_identity_when_the_groups_differ_only_in_the_covariates() -> None:
    """The same test in two populations with different covariates: the true function is x.

    The score given the combination of covariates is binomial with the same probability in both
    populations (the assumption of the design holds exactly), and the tables hold the population
    probabilities. Equating as if the groups were equivalent is biased.
    """
    scores = np.arange(21)
    success = np.array([0.35, 0.45, 0.55, 0.65, 0.75])
    conditional = np.column_stack([binom.pmf(scores, 20, value) for value in success])
    t_p = np.array([0.30, 0.25, 0.20, 0.15, 0.10])
    t_q = np.array([0.10, 0.15, 0.20, 0.25, 0.30])
    x = _table(4000 * conditional * t_p)
    y = _table(4000 * conditional * t_q)
    for weight in (0.0, 0.5, 1.0):
        result = kernel_equate(
            x, y, design="covariates", synthetic_weight=weight, bandwidth_x=0.6, bandwidth_y=0.6
        )
        np.testing.assert_allclose(result.x.probabilities, result.y.probabilities, rtol=1e-12)
        np.testing.assert_allclose(result.equated, scores, atol=1e-9)
    naive = kernel_equate(x.x, y.x, bandwidth_x=0.6, bandwidth_y=0.6)
    assert np.max(np.abs(naive.equated - scores)) > 1.0


def test_the_index_of_the_combinations_is_a_label() -> None:
    order = np.array([3, 0, 5, 1, 4, 2])
    permuted = [_table(np.asarray(table.frequencies)[:, order]) for table in (P, Q)]
    plain = kernel_equate(P, Q, design="covariates", bandwidth_x=0.6, bandwidth_y=0.6)
    shuffled = kernel_equate(*permuted, design="covariates", bandwidth_x=0.6, bandwidth_y=0.6)
    np.testing.assert_allclose(shuffled.equated, plain.equated, rtol=0, atol=1e-11)
    np.testing.assert_allclose(shuffled.see, plain.see, rtol=1e-10)
    # With a model whose covariate terms are indicators, presmoothing does not use the order.
    fits = [
        presmooth(
            table,
            degree=(4, 0),
            cross_terms=(),
            additional_terms=_factor_terms(table.x_scores.size),
        )
        for table in (P, Q, *permuted)
    ]
    smooth = kernel_equate(fits[0], fits[1], design="covariates", bandwidth_x=0.6, bandwidth_y=0.6)
    smooth_shuffled = kernel_equate(
        fits[2], fits[3], design="covariates", bandwidth_x=0.6, bandwidth_y=0.6
    )
    np.testing.assert_allclose(smooth_shuffled.equated, smooth.equated, rtol=0, atol=1e-9)
    np.testing.assert_allclose(smooth_shuffled.see, smooth.see, rtol=1e-7)


def test_see_without_presmoothing_against_a_numerical_delta_method() -> None:
    options = {
        "design": "covariates",
        "synthetic_weight": 0.4,
        "bandwidth_x": 0.7,
        "bandwidth_y": 0.65,
    }
    result = kernel_equate(P, Q, **options)  # type: ignore[arg-type]
    variance = np.zeros(result.scores.size)
    step = 1e-6
    for position, sample in enumerate((P, Q)):
        cells = np.ravel(sample.probabilities)
        jacobian = np.zeros((variance.size, cells.size))
        for index in np.flatnonzero(cells > 0):
            shifted = []
            for sign in (1.0, -1.0):
                moved = cells.copy()
                moved[index] += sign * step
                # The tables are not renormalized: the covariance below has zero row sums.
                table = BivariateScoreDistribution(
                    x_scores=sample.x_scores,
                    y_scores=sample.y_scores,
                    frequencies=moved.reshape(sample.probabilities.shape) * sample.n,
                )
                data = [P, Q]
                data[position] = table
                shifted.append(kernel_equate(*data, **options).equated)  # type: ignore[arg-type]
            jacobian[:, index] = (shifted[0] - shifted[1]) / (2 * step)
        covariance = (np.diag(cells) - np.outer(cells, cells)) / sample.n
        variance += np.einsum("ik,kl,il->i", jacobian, covariance, jacobian)
    np.testing.assert_allclose(result.see, np.sqrt(variance), rtol=2e-5)


def test_other_kernels_bandwidth_rules_and_the_linear_function() -> None:
    x = presmooth(P, degree=(4, 0), cross_terms=(), additional_terms=_factor_terms(17))
    y = presmooth(Q, degree=(4, 0), cross_terms=(), additional_terms=_factor_terms(19))
    gaussian = kernel_equate(x, y, design="covariates")
    for kernel in ("logistic", "uniform"):
        other = kernel_equate(x, y, design="covariates", kernel=kernel)
        assert np.max(np.abs(other.equated - gaussian.equated)) < 0.15
        assert other.kernel == kernel
    rule = kernel_equate(x, y, design="covariates", bandwidth_method="rule_of_thumb")
    assert rule.bandwidth_x != gaussian.bandwidth_x
    linear = kernel_equate(x, y, design="covariates", linear=True)
    slope = np.diff(linear.equated)
    np.testing.assert_allclose(slope, linear.y.sd() / linear.x.sd(), rtol=1e-4)
    seed = gaussian.standard_error_of_difference(linear)
    assert np.all(seed["seed"] >= 0) and np.all(np.isfinite(seed["seed"]))
    assert gaussian.x_presmoothed and gaussian.y_presmoothed
    assert np.all(np.isfinite(gaussian.percent_relative_error))


def test_design_refusals() -> None:
    with pytest.raises(SpecificationError, match="covariates"):
        kernel_equate(P, design="covariates")
    with pytest.raises(SpecificationError, match="does not fit"):
        kernel_equate(P.x, Q.x, design="covariates")
    with pytest.raises(SpecificationError, match="coded in the same way"):
        kernel_equate(P, _table(np.asarray(Q.frequencies)[:, :5]), design="covariates")
    with pytest.raises(SpecificationError, match="synthetic_weight"):
        kernel_equate(P, Q, design="covariates", synthetic_weight=1.2)
    with pytest.raises(SpecificationError, match="anchor_bandwidths"):
        kernel_equate(P, Q, design="covariates", anchor_bandwidths=(0.5, 0.5))
    # A combination that occurs in one population only.
    missing = np.asarray(Q.frequencies).copy()
    missing[:, 2] = 0
    with pytest.raises(SpecificationError, match="combination of covariates"):
        kernel_equate(P, _table(missing), design="covariates")
    # A combination observed in neither sample is left out.
    both = [np.asarray(table.frequencies).copy() for table in (P, Q)]
    for table in both:
        table[:, 2] = 0
    dropped = kernel_equate(_table(both[0]), _table(both[1]), design="covariates")
    reduced = kernel_equate(
        _table(np.delete(both[0], 2, axis=1)),
        _table(np.delete(both[1], 2, axis=1)),
        design="covariates",
    )
    np.testing.assert_allclose(dropped.equated, reduced.equated, atol=1e-12)
    # Functions from different designs are not from the same data.
    with pytest.raises(SpecificationError, match="same data"):
        kernel_equate(P, Q, design="covariates").standard_error_of_difference(
            kernel_equate(P, Q, design="post_stratification")
        )


# ----------------------------------------------------------------- additional terms
def test_additional_terms_that_repeat_the_polynomial_reproduce_it() -> None:
    polynomial = presmooth(P, degree=(3, 2), cross_terms=[(1, 1), (2, 1)])
    x = np.asarray(P.x_scores)[:, None] * np.ones((1, N_CELLS))
    y = np.ones((P.x_scores.size, 1)) * np.asarray(P.y_scores)
    general = presmooth(
        P,
        degree=(3, 0),
        cross_terms=(),
        additional_terms={"v": y, "v^2": y**2, "x:v": x * y, "x^2:v": x**2 * y},
    )
    np.testing.assert_allclose(
        general.distribution.probabilities, polynomial.distribution.probabilities, rtol=1e-9
    )
    assert general.terms == ("x^1", "x^2", "x^3", "v", "v^2", "x:v", "x^2:v")
    assert general.n_parameters == polynomial.n_parameters
    assert general.log_likelihood == pytest.approx(polynomial.log_likelihood, rel=1e-12)
    assert general.design_matrix.shape == (P.x_scores.size * N_CELLS, 7)
    np.testing.assert_allclose(
        general.c_matrix @ general.c_matrix.T,
        polynomial.c_matrix @ polynomial.c_matrix.T,
        atol=1e-12,
    )
    # Polynomial terms and additional terms together.
    mixed = presmooth(P, degree=(3, 2), cross_terms=[(1, 1)], additional_terms={"x^2:v": x**2 * y})
    np.testing.assert_allclose(
        mixed.distribution.probabilities, polynomial.distribution.probabilities, rtol=1e-9
    )


def test_indicator_terms_preserve_the_totals_of_the_combinations() -> None:
    fit = presmooth(P, degree=(4, 0), cross_terms=(), additional_terms=_factor_terms(17))
    assert fit.converged
    observed, fitted = np.asarray(P.frequencies), np.asarray(fit.distribution.frequencies)
    # Likelihood equations: the fitted totals of every term equal the observed ones.
    np.testing.assert_allclose(fitted.sum(axis=0), observed.sum(axis=0), rtol=1e-9)
    scores = np.asarray(P.x_scores)
    np.testing.assert_allclose(scores @ fitted, scores @ observed, rtol=1e-9)
    for power in range(1, 5):
        assert scores**power @ fitted.sum(axis=1) == pytest.approx(
            scores**power @ observed.sum(axis=1), rel=1e-9
        )
    assert np.all(fitted > 0)
    assert fit.degrees_of_freedom == observed.size - 1 - 4 - 2 * (N_CELLS - 1)


def test_additional_terms_refusals() -> None:
    shape = P.frequencies.shape
    good = np.ones((shape[0], 1)) * (np.arange(N_CELLS) == 1)
    with pytest.raises(SpecificationError, match="joint distribution"):
        presmooth(P.x, degree=3, additional_terms={"a": np.ones(17)})  # type: ignore[call-overload]
    with pytest.raises(SpecificationError, match="mapping"):
        presmooth(P, degree=(3, 0), cross_terms=(), additional_terms=[good])  # type: ignore[call-overload]
    with pytest.raises(SpecificationError, match="shape"):
        presmooth(P, degree=(3, 0), cross_terms=(), additional_terms={"a": good.T})
    with pytest.raises(SpecificationError, match="finite"):
        presmooth(P, degree=(3, 0), cross_terms=(), additional_terms={"a": good * np.nan})
    with pytest.raises(SpecificationError, match="numbers"):
        presmooth(P, degree=(3, 0), cross_terms=(), additional_terms={"a": [["b"]]})
    with pytest.raises(SpecificationError, match="non-empty strings"):
        presmooth(P, degree=(3, 0), cross_terms=(), additional_terms={"": good})
    with pytest.raises(SpecificationError, match="repeats the name"):
        presmooth(P, degree=(3, 1), cross_terms=(), additional_terms={"y^1": good})
    with pytest.raises(SpecificationError, match="may be 0"):
        presmooth(P, degree=(3, 0), cross_terms=())
    with pytest.raises(SpecificationError, match="may be 0"):
        presmooth(P, degree=(0, 3), additional_terms={"a": good})
    with pytest.raises(SpecificationError, match="linearly dependent"):
        presmooth(P, degree=(3, 0), cross_terms=(), additional_terms={"a": good, "b": 2 * good})
    with pytest.raises(SpecificationError, match="linearly dependent"):
        presmooth(
            P,
            degree=(3, 0),
            cross_terms=(),
            additional_terms={
                f"cell={cell}": np.ones((shape[0], 1)) * (np.arange(N_CELLS) == cell)
                for cell in range(N_CELLS)
            },
        )
    empty = np.asarray(P.frequencies).copy()
    empty[:, 1] = 0
    with pytest.raises(SpecificationError, match="maximum-likelihood"):
        presmooth(_table(empty), degree=(3, 0), cross_terms=(), additional_terms={"a": good})
