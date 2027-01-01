"""Polynomial log-linear presmoothing of score distributions (Holland & Thayer, 2000).

Fitting (``presmooth``), comparison of fitted models (``compare_presmoothing``) and choice of
one of them (``select_presmoothing``).
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, overload

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.special import gammaln
from scipy.stats import chi2

from flexpyequate.distributions import (
    BivariateScoreDistribution,
    FloatArray,
    ScoreDistribution,
    _freeze,
)
from flexpyequate.errors import ConvergenceWarning, SpecificationError

__all__ = [
    "LoglinearResult",
    "PresmoothingSelection",
    "compare_presmoothing",
    "presmooth",
    "select_presmoothing",
]

SelectionCriterion = Literal["aic", "bic", "caic", "likelihood_ratio"]
_CRITERIA: tuple[str, ...] = ("aic", "bic", "caic", "likelihood_ratio")
# A model is nested in another when its design columns are in the span of the other's, up to
# this relative residual.
_NESTED_RTOL = 1e-8


@dataclass(frozen=True, eq=False)
class LoglinearResult:
    r"""A fitted polynomial log-linear model for a score distribution.

    Attributes
    ----------
    distribution : ScoreDistribution or BivariateScoreDistribution
        The presmoothed distribution: the fitted frequencies on the same possible scores. Its
        total equals the observed total.
    observed : ScoreDistribution or BivariateScoreDistribution
        The distribution that was smoothed.
    terms : tuple of str
        Names of the terms, e.g. ``("x^1", "x^2")``, ``("x^1", "y^1", "x^1*y^1")`` or, with
        indicator terms, ``("x^1", "x^2", "x=0", "x in {5, 10}")``.
    design_matrix : numpy.ndarray of shape (n_cells, n_terms)
        The terms evaluated at every cell (no intercept column). Scores are rescaled to
        :math:`[-1, 1]` before taking powers; this changes neither the model nor the fit. For a
        bivariate distribution the cells are in row-major order (X varies slowest).
    log_likelihood : float
        Poisson log-likelihood at the fitted frequencies,
        :math:`\sum_j [n_j \log m_j - m_j - \log n_j!]`.
    n_iterations : int
        Number of Newton iterations.
    converged : bool
        Whether the score equations were solved to the requested tolerance.
    """

    distribution: ScoreDistribution | BivariateScoreDistribution
    observed: ScoreDistribution | BivariateScoreDistribution
    terms: tuple[str, ...]
    design_matrix: FloatArray
    log_likelihood: float
    n_iterations: int
    converged: bool

    @property
    def n_parameters(self) -> int:
        """Number of free parameters: the polynomial terms plus the intercept."""
        return len(self.terms) + 1

    @property
    def degrees_of_freedom(self) -> int:
        """Residual degrees of freedom: number of cells minus number of parameters."""
        return int(self.design_matrix.shape[0]) - self.n_parameters

    @property
    def fit_statistics(self) -> pd.Series:
        r"""Goodness-of-fit statistics of the model.

        With observed frequencies :math:`n_j` and fitted frequencies :math:`m_j`:

        .. math::

            G^2 &= 2 \sum_j n_j \log(n_j / m_j) \\
            \chi^2_{\mathrm{Pearson}} &= \sum_j (n_j - m_j)^2 / m_j \\
            \chi^2_{\mathrm{FT}} &= \sum_j \bigl(\sqrt{n_j} + \sqrt{n_j + 1}
                                    - \sqrt{4 m_j + 1}\bigr)^2 \\
            \mathrm{AIC} &= -2 \ell + 2 p \\
            \mathrm{BIC} &= -2 \ell + p \log N \\
            \mathrm{CAIC} &= -2 \ell + p\,(1 + \log N)

        where :math:`\ell` is the Poisson log-likelihood, :math:`p` the number of parameters
        (the terms and the intercept) and :math:`N` the number of examinees (Holland & Thayer,
        2000; Akaike, 1974; Schwarz, 1978; Bozdogan, 1987; Liu & Kolen, 2019). ``AIC`` equals R
        ``glm``'s for the same Poisson model. R's ``BIC`` of that model, and with it R
        ``equate``'s, uses the number of cells in place of :math:`N`.

        Liu & Kolen (2019) write the three criteria as :math:`G^2` plus the penalty. That form
        is ``likelihood_ratio`` plus the penalty; it differs from the values here by a constant
        that is the same for all models of one observed distribution.

        Returns
        -------
        pandas.Series
            ``likelihood_ratio``, ``pearson``, ``freeman_tukey``, ``degrees_of_freedom``,
            ``n_parameters``, ``log_likelihood``, ``aic``, ``bic`` and ``caic``.
        """
        observed = np.ravel(self.observed.frequencies)
        fitted = np.ravel(self.distribution.frequencies)
        positive = observed > 0
        likelihood_ratio = 2.0 * float(
            np.sum(observed[positive] * np.log(observed[positive] / fitted[positive]))
            - np.sum(observed - fitted)
        )
        # An empty cell contributes m_j, also where m_j underflows to 0.
        pearson = float(
            np.sum((observed[positive] - fitted[positive]) ** 2 / fitted[positive])
            + np.sum(fitted[~positive])
        )
        freeman_tukey = float(
            np.sum((np.sqrt(observed) + np.sqrt(observed + 1) - np.sqrt(4 * fitted + 1)) ** 2)
        )
        return pd.Series(
            {
                "likelihood_ratio": likelihood_ratio,
                "pearson": pearson,
                "freeman_tukey": freeman_tukey,
                "degrees_of_freedom": float(self.degrees_of_freedom),
                "n_parameters": float(self.n_parameters),
                "log_likelihood": self.log_likelihood,
                "aic": -2.0 * self.log_likelihood + 2.0 * self.n_parameters,
                "bic": -2.0 * self.log_likelihood + np.log(_sample_size(self)) * self.n_parameters,
                "caic": -2.0 * self.log_likelihood
                + (1.0 + np.log(_sample_size(self))) * self.n_parameters,
            }
        )

    @property
    def freeman_tukey_residuals(self) -> FloatArray:
        r"""Freeman-Tukey residuals of the cells.

        .. math::

            \mathrm{FT}_j = \sqrt{n_j} + \sqrt{n_j + 1} - \sqrt{4 m_j + 1}

        with observed frequencies :math:`n_j` and fitted frequencies :math:`m_j`. Under the model
        they are approximately standard normal (Holland & Thayer, 2000); the sum of their
        squares is ``fit_statistics["freeman_tukey"]``.

        Returns
        -------
        numpy.ndarray
            Same shape as the frequencies of the distribution.
        """
        observed = np.asarray(self.observed.frequencies)
        fitted = np.asarray(self.distribution.frequencies)
        return _freeze(np.sqrt(observed) + np.sqrt(observed + 1) - np.sqrt(4 * fitted + 1))

    @property
    def c_matrix(self) -> FloatArray:
        r"""The C-matrix of the fitted score probabilities (Holland & Thayer, 1987).

        With :math:`r` the fitted probabilities, :math:`B` the design matrix and the QR
        factorization :math:`(D_{\sqrt r} - \sqrt r\, r^\top) B = QR`,

        .. math::

            C = D_{\sqrt r}\, Q, \qquad
            \operatorname{Cov}(\hat r) \approx \tfrac{1}{N}\, C C^\top .

        Returns
        -------
        numpy.ndarray of shape (n_cells, n_terms)
            Any matrix with the same :math:`C C^\top` serves equally; the columns themselves are
            not unique.
        """
        probabilities = np.ravel(self.distribution.probabilities)
        return _loglinear_c_matrix(probabilities, self.design_matrix)

    def __repr__(self) -> str:
        """Return a one-line summary."""
        stats = self.fit_statistics
        return (
            f"LoglinearResult(terms={len(self.terms)}, "
            f"likelihood_ratio={stats['likelihood_ratio']:.3f}, "
            f"degrees_of_freedom={self.degrees_of_freedom}, aic={stats['aic']:.3f})"
        )


def _sample_size(result: LoglinearResult) -> float:
    """Sample size of the BIC and the CAIC: the number of examinees (Liu & Kolen, 2019).

    The only place where the definition is fixed (DESIGN.md, section 4.11). R's ``BIC`` of the
    Poisson ``glm`` uses the number of cells, ``result.design_matrix.shape[0]``.
    """
    return float(result.observed.n)


def _loglinear_c_matrix(probabilities: FloatArray, design_matrix: FloatArray) -> FloatArray:
    r"""C-matrix :math:`D_{\sqrt r} Q` with :math:`(D_{\sqrt r} - \sqrt r\, r^\top) B = QR`."""
    root = np.sqrt(probabilities)
    projected = root[:, None] * design_matrix - np.outer(root, probabilities @ design_matrix)
    q_factor, _ = np.linalg.qr(projected)
    return np.asarray(root[:, None] * q_factor, dtype=np.float64)


def _saturated_c_matrix(probabilities: FloatArray) -> FloatArray:
    r"""C-matrix without presmoothing: :math:`D_{\sqrt r} - r \sqrt r^\top`.

    :math:`C C^\top = D_r - r r^\top`, the multinomial covariance of the sample proportions times
    :math:`N`.
    """
    root = np.sqrt(probabilities)
    return np.asarray(np.diag(root) - np.outer(probabilities, root), dtype=np.float64)


def _rescale(scores: FloatArray) -> FloatArray:
    """Map the possible scores linearly onto [-1, 1]."""
    middle = (scores[0] + scores[-1]) / 2
    half_range = (scores[-1] - scores[0]) / 2
    return np.asarray((scores - middle) / half_range, dtype=np.float64)


def _fit_poisson(
    frequencies: FloatArray, design_matrix: FloatArray, max_iterations: int, tolerance: float
) -> tuple[FloatArray, FloatArray, int, bool]:
    r"""Maximize the Poisson log-likelihood of :math:`\log m = \beta_0 + B\beta` by Newton's method.

    Returns :math:`m`, :math:`\log m`, the number of iterations and whether they converged.

    The columns of :math:`[1, B]` are orthonormalized first; the fitted frequencies depend only on
    their span. Convergence: every score equation, :math:`|q^\top (n - m)| / N` for an orthonormal
    column :math:`q`, is below ``tolerance``.
    """
    total = float(frequencies.sum())
    full = np.column_stack([np.ones(frequencies.size), design_matrix])
    basis, triangular = np.linalg.qr(full)
    diagonal = np.abs(np.diag(triangular))
    if np.any(diagonal < 1e-10 * diagonal.max()):
        raise SpecificationError(
            "The terms of the model are linearly dependent on these scores; lower the degree "
            "or remove an indicator term."
        )

    def log_likelihood(coefficients: FloatArray) -> float:
        linear_predictor = basis @ coefficients
        return float(frequencies @ linear_predictor - np.exp(linear_predictor).sum())

    # Start from the least-squares fit to the log of the (slightly flattened) frequencies.
    coefficients = basis.T @ np.log(frequencies + 0.5)
    current = log_likelihood(coefficients)
    converged = False
    n_iterations = 0
    while True:
        fitted = np.exp(basis @ coefficients)
        gradient = basis.T @ (frequencies - fitted)
        if np.max(np.abs(gradient)) / total < tolerance:
            converged = True
            break
        if n_iterations == max_iterations:
            break
        information = basis.T @ (fitted[:, None] * basis)
        step = np.linalg.solve(information, gradient)
        # Step halving keeps the log-likelihood from decreasing.
        scale = 1.0
        while True:
            candidate = coefficients + scale * step
            with np.errstate(over="ignore"):
                value = log_likelihood(candidate)
            if (np.isfinite(value) and value >= current - 1e-12 * abs(current)) or scale < 1e-10:
                break
            scale /= 2
        coefficients, current = candidate, value
        n_iterations += 1
    log_fitted = np.asarray(basis @ coefficients, dtype=np.float64)
    fitted = np.asarray(np.exp(log_fitted), dtype=np.float64)
    return fitted, log_fitted, n_iterations, converged


def _poisson_log_likelihood(observed: FloatArray, log_fitted: FloatArray) -> float:
    r"""Return :math:`\sum_j [n_j \log m_j - m_j - \log n_j!]`.

    It takes :math:`\log m_j`, which stays finite where :math:`m_j` underflows to 0.
    """
    return float(np.sum(observed * log_fitted - np.exp(log_fitted) - gammaln(observed + 1)))


@overload
def presmooth(
    distribution: ScoreDistribution,
    *,
    degree: int = ...,
    indicators: Sequence[float | Sequence[float]] = ...,
    max_iterations: int = ...,
    tolerance: float = ...,
) -> LoglinearResult: ...
@overload
def presmooth(
    distribution: BivariateScoreDistribution,
    *,
    degree: tuple[int, int] = ...,
    cross_terms: Sequence[tuple[int, int]] = ...,
    additional_terms: Mapping[str, ArrayLike] | None = ...,
    max_iterations: int = ...,
    tolerance: float = ...,
) -> LoglinearResult: ...
def presmooth(
    distribution: ScoreDistribution | BivariateScoreDistribution,
    *,
    degree: int | tuple[int, int] | None = None,
    cross_terms: Sequence[tuple[int, int]] = ((1, 1),),
    indicators: Sequence[float | Sequence[float]] = (),
    additional_terms: Mapping[str, ArrayLike] | None = None,
    max_iterations: int = 100,
    tolerance: float = 1e-12,
) -> LoglinearResult:
    r"""Presmooth a score distribution with a polynomial log-linear model.

    For one score with frequencies :math:`n_j` (Holland & Thayer, 2000),

    .. math::

        \log m_j = \beta_0 + \sum_{i=1}^{C} \beta_i\, x_j^{\,i},

    and for the joint distribution of two scores

    .. math::

        \log m_{jk} = \beta_0 + \sum_{i=1}^{C_X} \beta_{Xi}\, x_j^{\,i}
                      + \sum_{i=1}^{C_Y} \beta_{Yi}\, y_k^{\,i}
                      + \sum_{(a, b)} \beta_{ab}\, x_j^{\,a} y_k^{\,b},

    fitted by maximum likelihood (Newton's method). The fitted distribution has the observed
    total and the same first :math:`C` moments as the observed one; in the bivariate model it
    also preserves the cross moments :math:`E[X^a Y^b]` of the included cross terms.

    The model of one score can also have indicator terms :math:`\beta_S\, 1\{x_j \in S\}` for
    sets :math:`S` of scores that the polynomial cannot follow, such as the score 0 or the
    multiples of 5. The fitted total over :math:`S` then equals the observed one; for a single
    score the fitted frequency equals the observed frequency.

    The model of a joint distribution can have additional terms :math:`\gamma_t\, u_{t,jk}` with
    known values :math:`u_{t,jk}` in every cell (the general log-linear model
    :math:`\log p_{jl} = \alpha + u_{jl}^\top \beta` of Wiberg & Bränberg, 2015, eq. 1). They are
    for a second variable that is not a score: when it is the index of a combination of
    covariates, the terms are indicators of the levels of a covariate, powers of an ordered
    covariate, and their products with powers of the score. The fitted distribution then
    preserves the observed totals :math:`\sum_{jk} u_{t,jk}\, n_{jk}`.

    Parameters
    ----------
    distribution : ScoreDistribution or BivariateScoreDistribution
        The observed distribution.
    degree : int or tuple of int, optional
        Polynomial degree :math:`C` (default 6) for one score, or :math:`(C_X, C_Y)` (default
        ``(6, 6)``) for a bivariate distribution. It is R ``equate``'s ``degrees`` and the degree
        of the polynomial in a ``glm`` formula.
    cross_terms : sequence of tuple of int, default ((1, 1),)
        Bivariate only: the powers :math:`(a, b)` of the cross terms :math:`x^a y^b`. Pass an
        empty sequence for a model in which the two scores are independent.
    indicators : sequence of float or of sequences of float, default ()
        One score only: the indicator terms. Each element is one term: a score, or several
        scores that share the term, e.g. ``[0, (5, 10, 15)]``. Every set needs a positive
        observed frequency, and a score can be in one term only.
    additional_terms : mapping of str to array_like, optional
        Bivariate only: further terms of the model. Each key is the name of a term and each
        value an array of shape ``(n_x_scores, n_y_scores)`` with the value of the term in every
        cell. The values are used as given. With additional terms the second element of
        ``degree`` may be 0 (no powers of the second variable).
    max_iterations : int, default 100
        Maximum number of Newton iterations.
    tolerance : float, default 1e-12
        Convergence tolerance on the score equations (differences between observed and fitted
        moments of the orthonormalized terms, as proportions).

    Returns
    -------
    LoglinearResult
        The presmoothed distribution and the fit statistics.

    Raises
    ------
    SpecificationError
        If a degree is not a positive integer, exceeds what the number of possible scores
        supports, the cross terms, the indicator terms or the additional terms are invalid, or
        the terms of the model are linearly dependent.

    Warns
    -----
    ConvergenceWarning
        If Newton's method does not converge within ``max_iterations``.

    References
    ----------
    Holland, P. W., & Thayer, D. T. (2000). Univariate and bivariate loglinear models for discrete
    test score distributions. *Journal of Educational and Behavioral Statistics, 25*, 133-183.

    Wiberg, M., & Bränberg, K. (2015). Kernel equating under the non-equivalent groups with
    covariates design. *Applied Psychological Measurement, 39*(5), 349-361.
    """
    if max_iterations < 1:
        raise SpecificationError("max_iterations must be at least 1.")
    if not tolerance > 0:
        raise SpecificationError("tolerance must be positive.")

    if isinstance(distribution, ScoreDistribution):
        if degree is None:
            degree = 6
        if isinstance(degree, tuple) or not _is_positive_int(degree):
            raise SpecificationError(
                f"degree must be a positive integer for one score, got {degree!r}."
            )
        if additional_terms is not None:
            raise SpecificationError(
                "additional_terms are for the model of a joint distribution; the model of one "
                "score has indicators."
            )
        if degree > distribution.n_scores - 2:
            raise SpecificationError(
                f"degree {degree} is too high for {distribution.n_scores} possible scores "
                f"(at most {distribution.n_scores - 2})."
            )
        observed = np.asarray(distribution.frequencies)
        indicator_columns, indicator_names = _indicator_terms(distribution, indicators)
        if degree + len(indicator_columns) > distribution.n_scores - 2:
            raise SpecificationError(
                f"degree {degree} with {len(indicator_columns)} indicator terms is too much for "
                f"{distribution.n_scores} possible scores (at most "
                f"{distribution.n_scores - 2} terms)."
            )
        scaled = _rescale(distribution.scores)
        design_matrix = np.column_stack(
            [scaled**power for power in range(1, degree + 1)] + indicator_columns
        )
        terms = tuple(f"x^{power}" for power in range(1, degree + 1)) + indicator_names
    elif isinstance(distribution, BivariateScoreDistribution):
        if degree is None:
            degree = (6, 6)
        extra_columns, extra_names = _additional_terms(distribution, additional_terms)
        if (
            not isinstance(degree, tuple)
            or len(degree) != 2
            or not _is_positive_int(degree[0])
            or not (_is_positive_int(degree[1]) or (degree[1] == 0 and len(extra_names) > 0))
            or isinstance(degree[1], bool)
        ):
            raise SpecificationError(
                f"degree must be a pair of positive integers for two scores, got {degree!r} "
                "(the second may be 0 when additional_terms are given)."
            )
        if len(indicators) > 0:
            raise SpecificationError(
                "indicators are for the model of one score; a joint distribution has none."
            )
        sizes = distribution.frequencies.shape
        for value, size, label in zip(degree, sizes, ("x", "y"), strict=True):
            if value > size - 1:
                raise SpecificationError(
                    f"degree {value} is too high for {size} possible {label} scores "
                    f"(at most {size - 1})."
                )
        pairs = [tuple(pair) for pair in cross_terms]
        for pair in pairs:
            if len(pair) != 2 or not all(_is_positive_int(value) for value in pair):
                raise SpecificationError(
                    f"cross_terms must be pairs of positive integers, got {pair!r}."
                )
        if len(set(pairs)) != len(pairs):
            raise SpecificationError("cross_terms contains a repeated pair.")
        x_scaled, y_scaled = np.meshgrid(
            _rescale(distribution.x_scores), _rescale(distribution.y_scores), indexing="ij"
        )
        x_flat, y_flat = x_scaled.ravel(), y_scaled.ravel()
        columns = [x_flat**power for power in range(1, degree[0] + 1)]
        columns += [y_flat**power for power in range(1, degree[1] + 1)]
        columns += [x_flat**a * y_flat**b for a, b in pairs]
        columns += extra_columns
        design_matrix = np.column_stack(columns)
        terms = (
            tuple(f"x^{power}" for power in range(1, degree[0] + 1))
            + tuple(f"y^{power}" for power in range(1, degree[1] + 1))
            + tuple(f"x^{a}*y^{b}" for a, b in pairs)
        )
        repeated = set(terms) & set(extra_names)
        if repeated:
            raise SpecificationError(
                f"additional_terms repeats the name of a polynomial term: {sorted(repeated)}."
            )
        terms += extra_names
        observed = np.ravel(distribution.frequencies)
        if design_matrix.shape[1] > observed.size - 2:
            raise SpecificationError("The model has as many parameters as there are cells.")
    else:
        raise SpecificationError(
            "presmooth() needs a ScoreDistribution or a BivariateScoreDistribution."
        )

    fitted, log_fitted, n_iterations, converged = _fit_poisson(
        observed, design_matrix, max_iterations, tolerance
    )
    if not converged:
        warnings.warn(
            f"Log-linear presmoothing did not converge in {max_iterations} iterations.",
            ConvergenceWarning,
            stacklevel=2,
        )
    smoothed: ScoreDistribution | BivariateScoreDistribution
    if isinstance(distribution, ScoreDistribution):
        smoothed = ScoreDistribution(scores=distribution.scores, frequencies=fitted)
    else:
        smoothed = BivariateScoreDistribution(
            x_scores=distribution.x_scores,
            y_scores=distribution.y_scores,
            frequencies=fitted.reshape(distribution.frequencies.shape),
        )
    return LoglinearResult(
        distribution=smoothed,
        observed=distribution,
        terms=terms,
        design_matrix=_freeze(design_matrix),
        log_likelihood=_poisson_log_likelihood(observed, log_fitted),
        n_iterations=n_iterations,
        converged=converged,
    )


def _is_positive_int(value: object) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool) and int(value) >= 1


def _additional_terms(
    distribution: BivariateScoreDistribution, additional_terms: Mapping[str, ArrayLike] | None
) -> tuple[list[FloatArray], tuple[str, ...]]:
    """Check the additional terms of a bivariate model; return their columns and names."""
    if additional_terms is None:
        return [], ()
    if not isinstance(additional_terms, Mapping):
        raise SpecificationError(
            "additional_terms must be a mapping from the name of a term to its values."
        )
    shape = distribution.frequencies.shape
    observed = np.ravel(distribution.frequencies)
    columns: list[FloatArray] = []
    names: list[str] = []
    for name, values in additional_terms.items():
        if not isinstance(name, str) or not name:
            raise SpecificationError("The names of additional_terms must be non-empty strings.")
        try:
            column = np.asarray(values, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise SpecificationError(f"additional term {name!r} must hold numbers.") from error
        if column.shape != shape:
            raise SpecificationError(
                f"additional term {name!r} has shape {column.shape}; it needs one value per "
                f"cell, shape {shape}."
            )
        if not np.all(np.isfinite(column)):
            raise SpecificationError(f"additional term {name!r} must hold finite numbers.")
        flat = np.ravel(column)
        one_signed = np.all(flat >= 0) or np.all(flat <= 0)
        if one_signed and not float(np.abs(flat) @ observed) > 0:
            raise SpecificationError(
                f"additional term {name!r} is zero in every cell with a positive observed "
                "frequency, so its coefficient has no maximum-likelihood estimate."
            )
        columns.append(np.asarray(flat, dtype=np.float64))
        names.append(name)
    return columns, tuple(names)


def _indicator_terms(
    distribution: ScoreDistribution, indicators: Sequence[float | Sequence[float]]
) -> tuple[list[FloatArray], tuple[str, ...]]:
    """Return the indicator columns and their names, after checking the sets of scores."""
    scores = distribution.scores
    tolerance = 1e-9 * max(1.0, float(np.max(np.abs(scores))))
    columns: list[FloatArray] = []
    names: list[str] = []
    used = np.zeros(scores.size, dtype=bool)
    for element in indicators:
        if isinstance(element, (str, bytes)):
            raise SpecificationError(f"indicators must be scores, got {element!r}.")
        try:
            values = np.atleast_1d(np.asarray(element, dtype=np.float64))
        except (TypeError, ValueError) as error:
            raise SpecificationError(
                f"indicators must be scores or sequences of scores, got {element!r}."
            ) from error
        if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
            raise SpecificationError(
                f"indicators must be scores or sequences of scores, got {element!r}."
            )
        column = np.zeros(scores.size, dtype=bool)
        for value in values:
            position = int(np.argmin(np.abs(scores - value)))
            if abs(scores[position] - value) > tolerance:
                raise SpecificationError(f"indicators: {value:g} is not a possible score.")
            if column[position] or used[position]:
                raise SpecificationError(f"indicators: the score {value:g} is in two terms.")
            column[position] = True
        used |= column
        if not distribution.frequencies[column].sum() > 0:
            raise SpecificationError(
                "indicators: no examinee has a score in "
                f"{{{', '.join(f'{v:g}' for v in scores[column])}}}, so the term cannot be "
                "estimated."
            )
        columns.append(column.astype(np.float64))
        listed = [f"{value:g}" for value in scores[column]]
        names.append(f"x={listed[0]}" if len(listed) == 1 else f"x in {{{', '.join(listed)}}}")
    return columns, tuple(names)


@dataclass(frozen=True, eq=False)
class PresmoothingSelection:
    """The model chosen by :func:`select_presmoothing`.

    Attributes
    ----------
    index : int
        Position of the chosen model in the sequence that was passed (from 0).
    model : LoglinearResult
        The chosen model, ``models[index]``.
    criterion : {"aic", "bic", "caic", "likelihood_ratio"}
        The criterion that was used.
    significance_level : float or None
        Level of each likelihood-ratio test; ``None`` for the other criteria.
    comparison : pandas.DataFrame
        The table of :func:`compare_presmoothing` for the models.
    """

    index: int
    model: LoglinearResult
    criterion: SelectionCriterion
    significance_level: float | None
    comparison: pd.DataFrame

    def __repr__(self) -> str:
        """Return a one-line summary."""
        return (
            f"PresmoothingSelection(index={self.index}, criterion={self.criterion!r}, "
            f"terms={len(self.model.terms)})"
        )


def _check_models(models: Sequence[LoglinearResult]) -> list[LoglinearResult]:
    """Return the models as a list after checking that they fit the same observed distribution."""
    if isinstance(models, LoglinearResult):
        raise SpecificationError("models must be a sequence of LoglinearResult, not a single one.")
    listed = list(models)
    if not listed:
        raise SpecificationError("models is empty.")
    for model in listed:
        if not isinstance(model, LoglinearResult):
            raise SpecificationError(
                f"models must contain LoglinearResult objects, got {type(model).__name__}."
            )
    first = listed[0].observed
    for model in listed[1:]:
        other = model.observed
        same = type(other) is type(first) and np.array_equal(other.frequencies, first.frequencies)
        if same and isinstance(other, ScoreDistribution):
            assert isinstance(first, ScoreDistribution)
            same = np.array_equal(other.scores, first.scores)
        elif same:
            assert isinstance(other, BivariateScoreDistribution)
            assert isinstance(first, BivariateScoreDistribution)
            same = np.array_equal(other.x_scores, first.x_scores) and np.array_equal(
                other.y_scores, first.y_scores
            )
        if not same:
            raise SpecificationError("The models are not fitted to the same observed distribution.")
    return listed


def _is_nested(smaller: LoglinearResult, larger: LoglinearResult) -> bool:
    """Whether the terms of ``smaller`` lie in the span of the terms of ``larger``."""
    ones = np.ones(larger.design_matrix.shape[0])
    basis, _ = np.linalg.qr(np.column_stack([ones, larger.design_matrix]))
    columns = smaller.design_matrix
    residual = columns - basis @ (basis.T @ columns)
    return bool(np.linalg.norm(residual) <= _NESTED_RTOL * max(np.linalg.norm(columns), 1.0))


def compare_presmoothing(models: Sequence[LoglinearResult]) -> pd.DataFrame:
    r"""Compare log-linear models fitted to the same observed distribution.

    For every model: the fit statistics of :attr:`LoglinearResult.fit_statistics`, and the
    likelihood-ratio test against the model before it in the sequence,

    .. math::

        \Delta G^2_k = G^2_{k-1} - G^2_k, \qquad
        \Delta\mathrm{df}_k = p_k - p_{k-1}, \qquad
        P_k = \Pr\bigl(\chi^2_{\Delta\mathrm{df}_k} > \Delta G^2_k\bigr),

    where :math:`G^2` is the likelihood-ratio chi-square and :math:`p` the number of parameters.
    The test is given only where model :math:`k - 1` is nested in model :math:`k` (its terms lie
    in the span of the terms of model :math:`k`) and has fewer parameters.

    Parameters
    ----------
    models : sequence of LoglinearResult
        Models fitted with :func:`presmooth` to the same observed distribution, e.g.
        ``[presmooth(x, degree=d) for d in range(1, 9)]``.

    Returns
    -------
    pandas.DataFrame
        One row per model, in the order given (index ``model``, from 0), with columns
        ``n_parameters``, ``degrees_of_freedom``, ``likelihood_ratio``, ``pearson``,
        ``freeman_tukey``, ``aic``, ``bic``, ``caic``, ``difference`` (:math:`\Delta G^2`),
        ``difference_df`` and ``p_value``. The last three are NaN for the first model and where
        the model before is not nested in the model.

    Raises
    ------
    SpecificationError
        If ``models`` is empty or the models are not fitted to the same observed distribution.

    References
    ----------
    Holland, P. W., & Thayer, D. T. (2000). Univariate and bivariate loglinear models for discrete
    test score distributions. *Journal of Educational and Behavioral Statistics, 25*, 133-183.
    """
    listed = _check_models(models)
    rows = []
    previous: LoglinearResult | None = None
    previous_ratio = np.nan
    for model in listed:
        statistics = model.fit_statistics
        ratio = float(statistics["likelihood_ratio"])
        difference = difference_df = p_value = np.nan
        if previous is not None:
            added = model.n_parameters - previous.n_parameters
            if added > 0 and _is_nested(previous, model):
                difference = max(previous_ratio - ratio, 0.0)
                difference_df = float(added)
                p_value = float(chi2.sf(difference, added))
        rows.append(
            {
                "n_parameters": model.n_parameters,
                "degrees_of_freedom": model.degrees_of_freedom,
                "likelihood_ratio": ratio,
                "pearson": float(statistics["pearson"]),
                "freeman_tukey": float(statistics["freeman_tukey"]),
                "aic": float(statistics["aic"]),
                "bic": float(statistics["bic"]),
                "caic": float(statistics["caic"]),
                "difference": difference,
                "difference_df": difference_df,
                "p_value": p_value,
            }
        )
        previous, previous_ratio = model, ratio
    return pd.DataFrame(rows, index=pd.RangeIndex(len(rows), name="model"))


def select_presmoothing(
    models: Sequence[LoglinearResult],
    *,
    criterion: SelectionCriterion = "aic",
    significance_level: float = 0.05,
) -> PresmoothingSelection:
    r"""Choose one of several log-linear models fitted to the same observed distribution.

    - ``"aic"``: the smallest :math:`\mathrm{AIC} = -2\ell + 2p` (Akaike, 1974).
    - ``"bic"``: the smallest :math:`\mathrm{BIC} = -2\ell + p \log N` with :math:`N` the number
      of examinees (Schwarz, 1978).
    - ``"caic"``: the smallest :math:`\mathrm{CAIC} = -2\ell + p\,(1 + \log N)`
      (Bozdogan, 1987).
    - ``"likelihood_ratio"``: with the tests :math:`P_k` of :func:`compare_presmoothing` between
      consecutive models, the last model that is significantly better than the one before it,
      :math:`\max\{k : P_k < \alpha\}`, or the first model if there is none. This is the
      smallest model after which no step is significant.

    Parameters
    ----------
    models : sequence of LoglinearResult
        Models fitted with :func:`presmooth` to the same observed distribution. For
        ``"likelihood_ratio"`` each must be nested in the next and have fewer parameters.
    criterion : {"aic", "bic", "caic", "likelihood_ratio"}, default "aic"
        How the model is chosen. On ties of an information criterion the first model is chosen.
    significance_level : float, default 0.05
        ``"likelihood_ratio"`` only: the level :math:`\alpha` of each test. R ``equate``'s
        default is :math:`1 - 0.95^{1/(M-1)}` for :math:`M` models.

    Returns
    -------
    PresmoothingSelection
        The chosen model, its position and the comparison table.

    Raises
    ------
    SpecificationError
        If the criterion is unknown or not finite for a model, the level is not in (0, 1), the
        models are not fitted to
        the same observed distribution or, for ``"likelihood_ratio"``, are not nested in the
        order given.

    References
    ----------
    Akaike, H. (1974). A new look at the statistical model identification. *IEEE Transactions on
    Automatic Control, 19*, 716-723.

    Bozdogan, H. (1987). Model selection and Akaike's Information Criterion (AIC): The general
    theory and its analytical extensions. *Psychometrika, 52*, 345-370.

    Liu, C., & Kolen, M. J. (2019). A new statistic for selecting the smoothing parameter for
    polynomial loglinear equating under the random groups design. *Journal of Educational
    Measurement, 57*, 458-479.

    Schwarz, G. (1978). Estimating the dimension of a model. *The Annals of Statistics, 6*,
    461-464.
    """
    if criterion not in _CRITERIA:
        raise SpecificationError(
            f"Unknown criterion {criterion!r}; use one of {', '.join(map(repr, _CRITERIA))}."
        )
    comparison = compare_presmoothing(models)
    listed = list(models)
    level: float | None = None
    if criterion == "likelihood_ratio":
        if not 0 < significance_level < 1:
            raise SpecificationError(
                f"significance_level must be between 0 and 1, got {significance_level!r}."
            )
        level = float(significance_level)
        p_values = comparison["p_value"].to_numpy()[1:]
        if np.any(np.isnan(p_values)):
            raise SpecificationError(
                'criterion="likelihood_ratio" needs nested models: each model must contain the '
                "terms of the one before it and have more parameters."
            )
        significant = np.flatnonzero(p_values < level)
        index = int(significant[-1]) + 1 if significant.size else 0
    else:
        values = comparison[criterion].to_numpy()
        if not np.all(np.isfinite(values)):
            raise SpecificationError(
                f"The {criterion} of model(s) {np.flatnonzero(~np.isfinite(values)).tolist()} is "
                "not finite; leave them out."
            )
        index = int(np.argmin(values))
    return PresmoothingSelection(
        index=index,
        model=listed[index],
        criterion=criterion,
        significance_level=level,
        comparison=comparison,
    )
