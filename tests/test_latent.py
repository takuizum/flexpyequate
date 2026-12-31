"""Theory and synthetic-data tests of the latent equating model (DESIGN.md §7, case T12)."""

from __future__ import annotations

import warnings
from typing import Any, cast

import numpy as np
import pytest
from scipy.special import digamma, polygamma
from scipy.stats import beta as beta_distribution
from scipy.stats import gamma, invgamma, norm

from flexpyequate import (
    LatentEquatingResult,
    LatentPrior,
    ScoreDistribution,
    latent_equate,
)
from flexpyequate.errors import ConvergenceWarning, SpecificationError
from flexpyequate.latent import (
    _beta_parameters,
    _Chain,
    _effective_sample_size,
    _highest_density_interval,
    _lambda_parameters,
    _mass_parameters,
    _mean_parameters,
    _mixture_cdf,
    _mixture_quantile,
    _precision_parameters,
    _split_r_hat,
    _tau_parameters,
    _thresholds,
    _weights,
)

PRIOR = LatentPrior()


def _cdf_distance(grid: np.ndarray, unnormalised: np.ndarray, reference_cdf: np.ndarray) -> float:
    """Largest difference between a density given on a grid and a distribution function."""
    cells = (unnormalised[1:] + unnormalised[:-1]) / 2 * np.diff(grid)
    cumulative = np.concatenate([[0.0], np.cumsum(cells)]) / cells.sum()
    return float(np.max(np.abs(cumulative - reference_cdf)))


# --- the conditional distributions of the sampler -------------------------------------------

Z = np.array([-1.3, 0.4, 0.9, 2.2, 2.5])
LAM, TAU, BETA = 1.7, 3.5, 4.0


def _joint_mean_precision(mean: np.ndarray, precision: np.ndarray) -> np.ndarray:
    """Unnormalised density of (mu, s) of one component given its observations."""
    log_density = (
        norm.logpdf(mean, LAM, np.sqrt(TAU / precision))
        + gamma.logpdf(precision, PRIOR.precision_shape, scale=1 / BETA)
        + sum(norm.logpdf(z, mean, 1 / np.sqrt(precision)) for z in Z)
    )
    return np.asarray(np.exp(log_density - log_density.max()))


def test_precision_of_a_component_against_numerical_integration() -> None:
    precision = np.linspace(1e-4, 6.0, 1500)
    mean = np.linspace(-8.0, 10.0, 2401)
    joint = _joint_mean_precision(mean[None, :], precision[:, None])
    marginal = joint.sum(axis=1)
    n, z_bar = float(Z.size), float(Z.mean())
    sum_of_squares = float(np.sum((Z - z_bar) ** 2))
    arrays = (np.array([n]), np.array([z_bar]), np.array([sum_of_squares]))
    shape, rate = _precision_parameters(*arrays, LAM, TAU, BETA, PRIOR.precision_shape)
    corrected = gamma.cdf(precision, shape[0], scale=1 / rate[0])
    assert _cdf_distance(precision, marginal, corrected) < 2e-4
    # The form printed in the article is not this distribution.
    printed_shape = (n + 1) / 2 + PRIOR.precision_shape
    printed_rate = BETA + sum_of_squares / 2 + n / (n + 1) * (z_bar - LAM) ** 2 / 2
    printed = gamma.cdf(precision, printed_shape, scale=1 / printed_rate)
    assert _cdf_distance(precision, marginal, printed) > 0.05


def test_mean_of_a_component_against_numerical_normalisation() -> None:
    mean = np.linspace(-6.0, 8.0, 4001)
    n, z_bar = np.array([float(Z.size)]), np.array([float(Z.mean())])
    for precision in (0.3, 2.5):
        density = _joint_mean_precision(mean, np.array(precision))
        location, variance = _mean_parameters(n, z_bar, np.array([precision]), LAM, TAU)
        corrected = norm.cdf(mean, location[0], np.sqrt(variance[0]))
        assert _cdf_distance(mean, density, corrected) < 1e-5
        printed = norm.cdf(mean, location[0], np.sqrt(precision / (n[0] + 1 / TAU)))
        assert _cdf_distance(mean, density, printed) > 0.03


def test_an_empty_component_is_drawn_from_the_prior() -> None:
    zero = np.array([0.0])
    shape, rate = _precision_parameters(zero, zero, zero, LAM, TAU, BETA, PRIOR.precision_shape)
    assert (shape[0], rate[0]) == (PRIOR.precision_shape, BETA)
    location, variance = _mean_parameters(zero, zero, np.array([0.8]), LAM, TAU)
    assert location[0] == pytest.approx(LAM)
    assert variance[0] == pytest.approx(TAU / 0.8)


MEANS = np.array([-2.0, 0.5, 1.0, 4.0])
PRECISIONS = np.array([0.4, 1.5, 0.2, 3.0])


def test_tau_lambda_and_beta_against_numerical_normalisation() -> None:
    tau = np.linspace(0.05, 400.0, 400_000)
    density = np.exp(
        invgamma.logpdf(tau, PRIOR.tau_shape, scale=PRIOR.tau_scale)
        + sum(norm.logpdf(m, LAM, np.sqrt(tau / s)) for m, s in zip(MEANS, PRECISIONS, strict=True))
    )
    shape, scale = _tau_parameters(MEANS, PRECISIONS, LAM, PRIOR)
    assert _cdf_distance(tau, density, invgamma.cdf(tau, shape, scale=scale)) < 1e-3

    lam = np.linspace(-15.0, 15.0, 6001)
    density = np.exp(
        norm.logpdf(lam, PRIOR.lambda_mean, np.sqrt(PRIOR.lambda_variance))
        + sum(norm.logpdf(m, lam, np.sqrt(TAU / s)) for m, s in zip(MEANS, PRECISIONS, strict=True))
    )
    location, variance = _lambda_parameters(MEANS, PRECISIONS, TAU, PRIOR)
    assert _cdf_distance(lam, density, norm.cdf(lam, location, np.sqrt(variance))) < 1e-5

    beta = np.linspace(1e-3, 40.0, 40_000)
    log_density = gamma.logpdf(beta, PRIOR.beta_shape, scale=1 / PRIOR.beta_rate) + sum(
        gamma.logpdf(s, PRIOR.precision_shape, scale=1 / beta) for s in PRECISIONS
    )
    shape, rate = _beta_parameters(PRECISIONS, PRIOR)
    reference = gamma.cdf(beta, shape, scale=1 / rate)
    assert _cdf_distance(beta, np.exp(log_density - log_density.max()), reference) < 1e-5


def test_mass_and_sticks_against_numerical_normalisation() -> None:
    sticks = np.array([0.35, 0.6, 0.1, 1.0])
    mass = np.linspace(1e-4, 30.0, 60_000)
    log_density = gamma.logpdf(mass, PRIOR.mass_shape, scale=1 / PRIOR.mass_rate) + sum(
        beta_distribution.logpdf(v, 1.0, mass) for v in sticks[:-1]
    )
    density = np.exp(log_density - log_density.max())
    shape, rate = _mass_parameters(sticks, PRIOR)
    assert shape == PRIOR.mass_shape + 3
    assert _cdf_distance(mass, density, gamma.cdf(mass, shape, scale=1 / rate)) < 1e-5
    # The article prints the weights p_k in the rate.
    printed_rate = PRIOR.mass_rate - np.sum(np.log(1 - _weights(sticks)[:-1]))
    assert _cdf_distance(mass, density, gamma.cdf(mass, shape, scale=1 / printed_rate)) > 0.05

    # Stick k given the labels: Beta(1 + n_k, M + sum of the later counts).
    counts = np.array([3, 0, 5, 2])
    values = np.linspace(1e-6, 1 - 1e-6, 20_001)
    for k in range(3):
        trial = np.tile(sticks, (values.size, 1))
        trial[:, k] = values
        weights = trial * np.concatenate(
            [np.ones((values.size, 1)), np.cumprod(1 - trial[:, :-1], axis=1)], axis=1
        )
        log_density = beta_distribution.logpdf(values, 1.0, 2.5) + np.log(weights) @ counts
        density = np.exp(log_density - log_density.max())
        reference = beta_distribution.cdf(values, 1 + counts[k], 2.5 + counts[k + 1 :].sum())
        assert _cdf_distance(values, density, reference) < 1e-4


def test_weights_of_the_sticks() -> None:
    weights = _weights(np.array([0.5, 0.5, 0.2, 1.0]))
    np.testing.assert_allclose(weights, [0.5, 0.25, 0.05, 0.2])
    assert _mass_parameters(np.array([1.0, 0.3, 1.0]), PRIOR)[1] < np.inf


def test_latent_values_stay_in_the_interval_of_their_score() -> None:
    rng = np.random.default_rng(0)
    categories = np.repeat(np.arange(6), [4, 0, 9, 30, 2, 5]).astype(np.intp)
    chain = _Chain(categories, 6, PRIOR, rng)
    thresholds = _thresholds(6)
    np.testing.assert_allclose(thresholds, np.linspace(-10, 10, 7))
    for _ in range(200):
        chain.sweep()
        inner = np.searchsorted(thresholds[1:-1], chain.z)
        np.testing.assert_array_equal(inner, categories)
        assert np.all(np.isfinite(chain.z)) and np.all(np.isfinite(chain.means))
        assert chain.weights.sum() == pytest.approx(1.0)


def test_joint_distribution_test_of_the_sampler() -> None:
    # Geweke (2004): alternate "data given the parameters" with a sweep of the sampler; the
    # parameters then have their prior distribution.
    rng = np.random.default_rng(42)
    n_components, n = 4, 12
    chain = _Chain(np.zeros(n, dtype=np.intp), n_components, PRIOR, rng)
    inner = _thresholds(n_components)[1:-1]
    n_sweeps = 60_000
    record = np.empty((n_sweeps, 6))
    for sweep in range(n_sweeps):
        labels = rng.choice(n_components, size=n, p=chain.weights / chain.weights.sum())
        z = chain.means[labels] + rng.standard_normal(n) / np.sqrt(chain.precisions[labels])
        chain.labels, chain.z = labels.astype(np.intp), z
        chain.set_categories(np.searchsorted(inner, z).astype(np.intp))
        chain.sweep()
        record[sweep] = (
            chain.mass,
            chain.beta,
            chain.lam,
            np.log(chain.tau),
            np.log(chain.precisions[1]),
            chain.sticks[0] < 0.5,
        )
    stick_below_half = 1 - (PRIOR.mass_rate / (PRIOR.mass_rate + np.log(2))) ** PRIOR.mass_shape
    expected = np.array(
        [
            PRIOR.mass_shape / PRIOR.mass_rate,
            PRIOR.beta_shape / PRIOR.beta_rate,
            PRIOR.lambda_mean,
            np.log(PRIOR.tau_scale) - digamma(PRIOR.tau_shape),
            digamma(PRIOR.precision_shape) - (digamma(PRIOR.beta_shape) - np.log(PRIOR.beta_rate)),
            stick_below_half,
        ]
    )
    batches = record.reshape(100, -1, 6).mean(axis=1)
    standard_error = batches.std(axis=0, ddof=1) / np.sqrt(batches.shape[0])
    z_scores = (record.mean(axis=0) - expected) / standard_error
    assert np.all(np.abs(z_scores) < 4.0), z_scores
    variances = np.array(
        [
            PRIOR.mass_shape / PRIOR.mass_rate**2,
            PRIOR.beta_shape / PRIOR.beta_rate**2,
            PRIOR.lambda_variance,
        ]
    )
    np.testing.assert_allclose(record[:, :3].var(axis=0), variances, rtol=0.15)
    assert record[:, 3].var() == pytest.approx(float(polygamma(1, PRIOR.tau_shape)), rel=0.15)


# --- from the draws to the equated scores ----------------------------------------------------


def test_mixture_quantile_inverts_the_distribution_function() -> None:
    rng = np.random.default_rng(1)
    weights = rng.dirichlet(np.ones(5), size=7)
    means = rng.normal(0, 4, size=(7, 5))
    precisions = rng.gamma(2.0, size=(7, 5))
    values = np.tile(np.linspace(-9, 9, 13), (7, 1))
    probabilities = _mixture_cdf(values, weights, means, precisions)
    np.testing.assert_allclose(
        probabilities[0, 3],
        weights[0] @ norm.cdf((values[0, 3] - means[0]) * np.sqrt(precisions[0])),
    )
    survival = _mixture_cdf(values, weights, means, precisions, upper=True)
    np.testing.assert_allclose(probabilities + survival, 1.0)
    back = _mixture_quantile(probabilities, survival, weights, means, precisions)
    np.testing.assert_allclose(back, values, atol=1e-6)


def test_highest_density_interval() -> None:
    draws = np.column_stack([np.arange(100.0), np.r_[np.zeros(90), np.arange(1.0, 11.0)]])
    lower, upper = _highest_density_interval(draws, 0.9)
    assert (lower[0], upper[0]) == (0.0, 89.0)
    assert (lower[1], upper[1]) == (0.0, 0.0)
    rng = np.random.default_rng(2)
    lower, upper = _highest_density_interval(rng.standard_normal((200_000, 1)), 0.95)
    assert lower[0] == pytest.approx(-1.96, abs=0.03) and upper[0] == pytest.approx(1.96, abs=0.03)


def test_convergence_diagnostics() -> None:
    rng = np.random.default_rng(3)
    independent = rng.standard_normal((4, 2000, 2))
    np.testing.assert_allclose(_split_r_hat(independent), 1.0, atol=0.01)
    np.testing.assert_allclose(_effective_sample_size(independent), 8000, rtol=0.1)
    shifted = independent + np.arange(4)[:, None, None]
    assert np.all(_split_r_hat(shifted) > 1.5)
    # AR(1) with coefficient 0.8: effective size n (1 - 0.8) / (1 + 0.8).
    series = np.empty((4, 20_000, 1))
    series[:, 0] = rng.standard_normal((4, 1)) / 0.6
    noise = rng.standard_normal(series.shape)
    for t in range(1, series.shape[1]):
        series[:, t] = 0.8 * series[:, t - 1] + noise[:, t]
    assert _effective_sample_size(series)[0] == pytest.approx(80_000 / 9, rel=0.15)
    assert np.isnan(_effective_sample_size(np.zeros((2, 10, 1)))[0])


# --- synthetic data ------------------------------------------------------------------------

N_CATEGORIES = 9
SETTINGS: dict[str, Any] = {"n_iterations": 2400, "n_burn_in": 1200, "thinning": 3, "n_chains": 2}


def _latent_cdf(kind: str, z: np.ndarray) -> np.ndarray:
    if kind == "normal":
        return np.asarray(norm.cdf(z, -1.0, 3.5))
    return np.asarray(0.45 * norm.cdf(z, -3.5, 1.6) + 0.55 * norm.cdf(z, 3.0, 2.2))  # bimodal


def _true_probabilities(kind: str) -> np.ndarray:
    cumulative = _latent_cdf(kind, _thresholds(N_CATEGORIES)[1:-1])
    return np.diff(np.concatenate([[0.0], cumulative, [1.0]]))


def _simulated(kind: str, seed: int, n: int = 1500) -> ScoreDistribution:
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n, _true_probabilities(kind))
    return ScoreDistribution.from_frequencies(scores=range(N_CATEGORIES), frequencies=counts)


X_NORMAL = _simulated("normal", 10)
Y_BIMODAL = _simulated("bimodal", 11)


def _quiet(x: ScoreDistribution, y: ScoreDistribution, **arguments: Any) -> LatentEquatingResult:
    """Fit without the warning about convergence (the runs of the tests are short)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return latent_equate(x, y, **arguments)


@pytest.fixture(scope="module")
def recovery() -> LatentEquatingResult:
    return _quiet(X_NORMAL, Y_BIMODAL, rng=7, **SETTINGS)


@pytest.fixture(scope="module")
def same_data() -> LatentEquatingResult:
    return _quiet(Y_BIMODAL, Y_BIMODAL, rng=8, **SETTINGS)


def test_category_probabilities_are_recovered(recovery: LatentEquatingResult) -> None:
    for fitted, kind, sample in (
        (recovery.x_probabilities, "normal", X_NORMAL),
        (recovery.y_probabilities, "bimodal", Y_BIMODAL),
    ):
        assert fitted.sum() == pytest.approx(1.0)
        truth = _true_probabilities(kind)
        standard_error = np.sqrt(truth * (1 - truth) / sample.n)
        assert np.max(np.abs(fitted - truth) / standard_error) < 4.0
        assert np.max(np.abs(fitted - sample.probabilities)) < 0.015


def test_latent_equating_function_is_recovered(recovery: LatentEquatingResult) -> None:
    table = recovery.table
    grid = np.linspace(-25.0, 25.0, 500_001)
    truth = np.interp(
        _latent_cdf("normal", table["latent_score"].to_numpy()), _latent_cdf("bimodal", grid), grid
    )
    inside = slice(1, -1)  # the two end scores have little information
    error = (table["latent_equated"].to_numpy() - truth)[inside]
    assert np.max(np.abs(error) / table["latent_see"].to_numpy()[inside]) < 4.0
    assert np.max(np.abs(error)) < 0.8
    covered = (table["latent_lower"].to_numpy() <= truth) & (
        truth <= table["latent_upper"].to_numpy()
    )
    assert covered[inside].mean() >= 0.7
    # Equation 19 with the true function.
    expected = Y_BIMODAL.scores[np.searchsorted(_thresholds(N_CATEGORIES)[1:-1], truth)]
    assert np.max(np.abs(table["equated"].to_numpy() - expected)[inside]) <= 1.0
    assert np.mean(table["equated"].to_numpy() == expected) >= 0.7
    assert np.nanmax(table["r_hat"]) < 1.3


def test_the_table_is_consistent_with_the_draws(recovery: LatentEquatingResult) -> None:
    table, draws = recovery.table, recovery.draws
    assert draws.shape == (2, 400, N_CATEGORIES)
    pooled = draws.reshape(-1, N_CATEGORIES)
    np.testing.assert_allclose(table["latent_equated"], pooled.mean(axis=0))
    np.testing.assert_allclose(table["latent_see"], pooled.std(axis=0, ddof=1))
    # In units of the scores (increment 1): one category is 20 / (C + 1) wide on the latent scale.
    np.testing.assert_allclose(table["see"], table["latent_see"] * 1.0 / (20 / N_CATEGORIES))
    thresholds = _thresholds(N_CATEGORIES)
    np.testing.assert_allclose(table["latent_score"], (thresholds[:-1] + thresholds[1:]) / 2)
    inner = thresholds[1:-1]
    for h in range(N_CATEGORIES):
        counts = np.bincount(np.searchsorted(inner, pooled[:, h]), minlength=N_CATEGORIES)
        assert table["equated"][h] == Y_BIMODAL.scores[np.argmax(counts)]
        inside = (pooled[:, h] >= table["latent_lower"][h]) & (
            pooled[:, h] <= table["latent_upper"][h]
        )
        share = np.mean(inside)
        assert share == pytest.approx(0.95, abs=0.005)
    assert "max_r_hat" in repr(recovery)
    assert not draws.flags.writeable


def test_same_data_give_the_identity_at_the_midpoints(same_data: LatentEquatingResult) -> None:
    table = same_data.table
    np.testing.assert_array_equal(table["equated"], table["score"])
    assert np.max(np.abs(table["latent_equated"] - table["latent_score"])[1:-1]) < 0.3


def test_left_ends_put_the_equated_score_on_a_border() -> None:
    # The formula printed in the article: phi(gamma_h) = gamma_h is the border between the
    # scores h - 1 and h of form Y, so that equation 19 is close to a coin toss.
    result = _quiet(Y_BIMODAL, Y_BIMODAL, rng=8, position="left", **SETTINGS)
    thresholds = _thresholds(N_CATEGORIES)
    np.testing.assert_allclose(result.table["latent_score"], thresholds[:-1])
    pooled = result.draws.reshape(-1, N_CATEGORIES)
    above = np.mean(pooled[:, 1:] > thresholds[1:-1], axis=0)
    assert np.all((above > 0.2) & (above < 0.8))
    assert np.any(result.table["equated"] != result.table["score"])


def test_scores_of_form_y_on_another_scale(same_data: LatentEquatingResult) -> None:
    scaled = ScoreDistribution.from_frequencies(
        scores=10 + 2.5 * np.arange(N_CATEGORIES), frequencies=Y_BIMODAL.frequencies
    )
    result = _quiet(Y_BIMODAL, scaled, rng=8, **SETTINGS)
    np.testing.assert_allclose(result.draws, same_data.draws)
    np.testing.assert_allclose(result.table["equated"], 10 + 2.5 * same_data.table["equated"])
    np.testing.assert_allclose(result.table["see"], 2.5 * same_data.table["see"])
    np.testing.assert_allclose(result.table["latent_see"], same_data.table["latent_see"])


def test_the_same_seed_gives_the_same_result() -> None:
    small: dict[str, Any] = {"n_iterations": 300, "n_burn_in": 100, "thinning": 2, "n_chains": 2}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        first = latent_equate(X_NORMAL, Y_BIMODAL, rng=5, **small)
        second = latent_equate(X_NORMAL, Y_BIMODAL, rng=np.random.default_rng(5), **small)
        third = latent_equate(X_NORMAL, Y_BIMODAL, rng=6, **small)
    np.testing.assert_array_equal(first.draws, second.draws)
    assert first.table.equals(second.table)
    assert not np.allclose(first.draws, third.draws)
    assert first.draws.shape == (2, 100, N_CATEGORIES)


def test_a_short_run_warns() -> None:
    with pytest.warns(ConvergenceWarning, match="n_iterations"):
        latent_equate(X_NORMAL, Y_BIMODAL, rng=1, n_iterations=8, n_burn_in=0, thinning=1)


def test_other_hyperparameters_are_used() -> None:
    small: dict[str, Any] = {"n_iterations": 200, "n_burn_in": 100, "thinning": 1, "n_chains": 1}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        default = latent_equate(X_NORMAL, Y_BIMODAL, rng=5, **small)
        other = latent_equate(
            X_NORMAL, Y_BIMODAL, rng=5, prior=LatentPrior(beta_rate=10.0), **small
        )
    assert other.prior.beta_rate == 10.0 and default.prior == LatentPrior()
    assert not np.allclose(default.draws, other.draws)


# --- errors -----------------------------------------------------------------------------------


def test_arguments_are_checked() -> None:
    shorter = ScoreDistribution.from_frequencies(scores=range(8), frequencies=[5] * 8)
    with pytest.raises(SpecificationError, match="same number"):
        latent_equate(X_NORMAL, shorter, rng=1)
    fractional = ScoreDistribution.from_frequencies(
        scores=range(N_CATEGORIES), frequencies=[2.5] * N_CATEGORIES
    )
    with pytest.raises(SpecificationError, match="integers"):
        latent_equate(fractional, Y_BIMODAL, rng=1)
    with pytest.raises(SpecificationError, match="ScoreDistribution"):
        latent_equate(cast(Any, [1, 2]), Y_BIMODAL, rng=1)
    with pytest.raises(TypeError):
        latent_equate(X_NORMAL, Y_BIMODAL)  # type: ignore[call-arg]
    bad: list[dict[str, Any]] = [
        {"rng": None},
        {"rng": -1},
        {"rng": 1.5},
        {"prior": "default"},
        {"position": "right"},
        {"n_iterations": 0},
        {"n_iterations": 10.0},
        {"n_burn_in": -1},
        {"thinning": 0},
        {"n_chains": 0},
        {"n_iterations": 100, "n_burn_in": 99},
        {"credible_level": 1.0},
    ]
    for changes in bad:
        arguments: dict[str, Any] = {"rng": 1}
        arguments.update(changes)
        with pytest.raises(SpecificationError):
            latent_equate(X_NORMAL, Y_BIMODAL, **arguments)


def test_hyperparameters_are_checked() -> None:
    for changes in (
        {"precision_shape": 0.0},
        {"lambda_variance": -1.0},
        {"lambda_mean": float("nan")},
        {"mass_rate": "2"},
        {"beta_rate": True},
    ):
        with pytest.raises(SpecificationError):
            LatentPrior(**cast(Any, changes))
    prior = LatentPrior()
    assert (
        prior.precision_shape,
        prior.lambda_mean,
        prior.lambda_variance,
        prior.tau_shape,
        prior.tau_scale,
    ) == (3.0, 0.0, 49.0, 3.0, 49.0)
    assert (prior.beta_shape, prior.beta_rate, prior.mass_shape, prior.mass_rate) == (
        20.0,
        2.0,
        4.0,
        2.0,
    )


# --- shape of the result ---------------------------------------------------------------------


def test_result_has_scores_equated_and_a_table(recovery: LatentEquatingResult) -> None:
    table = recovery.table
    assert list(table.columns) == [
        "score",
        "equated",
        "see",
        "latent_score",
        "latent_equated",
        "latent_see",
        "latent_lower",
        "latent_upper",
        "r_hat",
        "effective_sample_size",
    ]
    np.testing.assert_array_equal(recovery.scores, X_NORMAL.scores)
    np.testing.assert_array_equal(recovery.latent_scores, table["latent_score"])
    for name in table.columns[1:]:
        if name == "latent_score":
            continue
        values = getattr(recovery, name)
        np.testing.assert_array_equal(values, table[name])
        assert not values.flags.writeable
    assert set(recovery.equated) <= set(Y_BIMODAL.scores)
    table.loc[0, "equated"] = -99.0  # the table is a copy
    assert recovery.equated[0] != -99.0
    assert not hasattr(recovery, "transform")
    for old in ("see_score", "lower", "upper"):
        assert not hasattr(recovery, old) and old not in table.columns


def test_names_of_the_article_are_not_arguments_of_the_prior() -> None:
    for name in ("alpha0", "q0", "Q0", "w0", "W0", "c0", "C0", "a0", "b0"):
        with pytest.raises(TypeError):
            LatentPrior(**cast(Any, {name: 1.0}))
