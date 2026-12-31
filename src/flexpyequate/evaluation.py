r"""Evaluation of equating functions: population invariance, weighted averages and chains.

The standard error of the difference between two methods is
:func:`flexpyequate.standard_error_of_difference`; bootstrap bias and root mean squared error
are part of :class:`flexpyequate.Bootstrap`.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Literal, cast

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from flexpyequate.distributions import FloatArray, _freeze
from flexpyequate.equating import EquatingResult
from flexpyequate.errors import SpecificationError
from flexpyequate.kernel import KernelEquatingResult

__all__ = [
    "CompositeEquatingResult",
    "PopulationInvariance",
    "average_equatings",
    "compose_equatings",
    "population_invariance",
]

CompositeKind = Literal["average", "chain"]


@dataclass(frozen=True, eq=False)
class CompositeEquatingResult:
    r"""A weighted average or a chain of equating functions.

    Returned by :func:`average_equatings` and :func:`compose_equatings`.

    Attributes
    ----------
    kind : str
        ``"average"`` or ``"chain"``.
    components : tuple
        The equating functions that were combined, in the order given: results of
        :func:`flexpyequate.equate`, :func:`flexpyequate.kernel_equate`, or composites.
    weights : tuple of float or None
        The weights of an average; ``None`` for a chain.
    scores : numpy.ndarray
        The possible scores of form X (of the first link of a chain).
    equated : numpy.ndarray
        The equivalents of ``scores`` on the scale of form Y (of the last link of a chain).
    slope, intercept : float or None
        Coefficients of :math:`e(x) = \mathrm{intercept} + \mathrm{slope}\,x` when every
        component is linear; ``None`` otherwise.
    target_scores : numpy.ndarray
        The possible scores of the form that the function leads to.
    """

    kind: CompositeKind
    components: tuple[EquatingFunction, ...]
    weights: tuple[float, ...] | None
    scores: FloatArray
    equated: FloatArray
    slope: float | None
    intercept: float | None
    target_scores: FloatArray

    def transform(self, values: ArrayLike) -> FloatArray:
        """Equate arbitrary form-X scores (also between possible scores).

        Parameters
        ----------
        values : array_like
            Form-X scores.

        Returns
        -------
        numpy.ndarray
            The weighted average of the components' equivalents, or the equivalents passed
            through the links of the chain; same shape as ``values``.

        Notes
        -----
        Every component is evaluated with its own ``transform``, so scores outside the score
        range are treated as each component treats them (see
        :meth:`flexpyequate.EquatingResult.transform`): a linear component continues its line,
        an equipercentile component returns the equivalent of percentile rank 0 or 100.
        """
        points = np.asarray(values, dtype=np.float64)
        if self.kind == "chain":
            for component in self.components:
                points = component.transform(points)
            return np.asarray(points, dtype=np.float64)
        assert self.weights is not None
        total = np.zeros_like(points)
        for weight, component in zip(self.weights, self.components, strict=True):
            total = total + weight * component.transform(points)
        return np.asarray(total, dtype=np.float64)

    @property
    def table(self) -> pd.DataFrame:
        """Conversion table: columns ``score`` (form X) and ``equated``."""
        return pd.DataFrame({"score": self.scores, "equated": self.equated})

    def __repr__(self) -> str:
        """Return a short description."""
        return (
            f"CompositeEquatingResult(kind={self.kind!r}, n_components={len(self.components)}, "
            f"n_scores={self.scores.size})"
        )


EquatingFunction = EquatingResult | KernelEquatingResult | CompositeEquatingResult


def _components(functions: object, name: str, minimum: int) -> tuple[EquatingFunction, ...]:
    if isinstance(functions, (EquatingResult, KernelEquatingResult, CompositeEquatingResult)):
        raise SpecificationError(f"{name} must be a sequence of equating results.")
    try:
        components: tuple[EquatingFunction, ...] = tuple(
            cast(Iterable[EquatingFunction], functions)
        )
    except TypeError:
        raise SpecificationError(f"{name} must be a sequence of equating results.") from None
    if len(components) < minimum:
        raise SpecificationError(f"{name} needs at least {minimum} equating result(s).")
    for component in components:
        if not isinstance(
            component, (EquatingResult, KernelEquatingResult, CompositeEquatingResult)
        ):
            raise SpecificationError(
                f"{name} must hold results of equate(), kernel_equate(), average_equatings() or "
                f"compose_equatings(), got {type(component).__name__}."
            )
    return components


def _target_scores(function: EquatingFunction) -> FloatArray:
    """Return the possible scores of the form that ``function`` equates to."""
    if isinstance(function, CompositeEquatingResult):
        return function.target_scores
    return function.y.scores


def _linear(function: EquatingFunction) -> tuple[float, float] | None:
    """Return (slope, intercept) of a linear function, ``None`` for any other."""
    slope = getattr(function, "slope", None)
    intercept = getattr(function, "intercept", None)
    if slope is None or intercept is None:
        return None
    return float(slope), float(intercept)


def _same_scores(first: FloatArray, second: FloatArray) -> bool:
    return first.shape == second.shape and bool(np.allclose(first, second, rtol=0, atol=1e-9))


def average_equatings(
    functions: Sequence[EquatingFunction], *, weights: ArrayLike | None = None
) -> CompositeEquatingResult:
    r"""Weighted average of equating functions from form X to form Y.

    .. math:: \mathrm{avg}_Y(x) = \sum_h w_h\, e_h(x), \qquad w_h \ge 0, \quad \sum_h w_h = 1

    (Albano, 2016, eq. 31). The average of linear functions is linear, with slope
    :math:`\sum_h w_h b_h` and intercept :math:`\sum_h w_h c_h`. In general the average is not
    symmetric: the inverse of the average from X to Y is not the average of the functions from
    Y to X.

    Parameters
    ----------
    functions : sequence of EquatingResult, KernelEquatingResult or CompositeEquatingResult
        Equating functions with the same possible scores of form X and of form Y.
    weights : array_like, optional
        One non-negative weight per function, summing to 1. By default the functions have equal
        weights.

    Returns
    -------
    CompositeEquatingResult
        With ``kind="average"``.

    Raises
    ------
    SpecificationError
        If ``functions`` is empty or holds something else than equating results, the functions
        do not have the same possible scores, or the weights are not as described.

    References
    ----------
    Albano, A. D. (2016). equate: An R package for observed-score linking and equating. *Journal
    of Statistical Software, 74*(8).

    Examples
    --------
    >>> import flexpyequate as fe
    >>> x = fe.ScoreDistribution.from_frequencies(scores=range(5), frequencies=[2, 6, 9, 5, 2])
    >>> y = fe.ScoreDistribution.from_frequencies(scores=range(5), frequencies=[1, 4, 9, 7, 3])
    >>> linear = fe.equate(x, y, method="linear")
    >>> identity = fe.equate(x, y, method="identity")
    >>> average = fe.average_equatings([linear, identity], weights=[0.75, 0.25])
    >>> average.equated.round(3)
    array([0.306, 1.277, 2.249, 3.22 , 4.192])
    """
    components = _components(functions, "functions", 1)
    if weights is None:
        weight_values = np.full(len(components), 1.0 / len(components))
    else:
        try:
            weight_values = np.asarray(weights, dtype=np.float64)
        except (TypeError, ValueError):
            raise SpecificationError(f"weights must be numbers, got {weights!r}.") from None
        if weight_values.shape != (len(components),):
            raise SpecificationError(
                f"weights must have one value per function ({len(components)}), got "
                f"{weight_values.size}."
            )
        if not np.all(np.isfinite(weight_values)) or np.any(weight_values < 0):
            raise SpecificationError(f"weights must be non-negative and finite, got {weights!r}.")
        if abs(float(weight_values.sum()) - 1.0) > 1e-9:
            raise SpecificationError(
                f"weights must sum to 1, got a sum of {float(weight_values.sum())!r}."
            )
    first = components[0]
    for component in components[1:]:
        if not _same_scores(first.scores, component.scores):
            raise SpecificationError(
                "The functions of an average must have the same possible scores of form X."
            )
        if not _same_scores(_target_scores(first), _target_scores(component)):
            raise SpecificationError(
                "The functions of an average must have the same possible scores of form Y."
            )
    equated = np.zeros_like(first.scores)
    for weight, component in zip(weight_values, components, strict=True):
        equated = equated + weight * component.equated
    coefficients = [_linear(component) for component in components]
    slope: float | None = None
    intercept: float | None = None
    linear = [pair for pair in coefficients if pair is not None]
    if len(linear) == len(components):
        slope = float(weight_values @ np.array([pair[0] for pair in linear]))
        intercept = float(weight_values @ np.array([pair[1] for pair in linear]))
    return CompositeEquatingResult(
        kind="average",
        components=components,
        weights=tuple(float(value) for value in weight_values),
        scores=first.scores,
        equated=_freeze(np.asarray(equated, dtype=np.float64)),
        slope=slope,
        intercept=intercept,
        target_scores=_target_scores(first),
    )


def compose_equatings(links: Sequence[EquatingFunction]) -> CompositeEquatingResult:
    r"""Chain of equating functions through intermediate forms.

    For links :math:`e_1` from X to :math:`Y_1`, :math:`e_2` from :math:`Y_1` to :math:`Y_2`,
    and so on,

    .. math:: \mathrm{chain}(x) = e_L\bigl(\cdots e_2(e_1(x)) \cdots\bigr) .

    Each link is evaluated at the equated scores of the one before it, which in general lie
    between its possible scores (``transform``). A chain of linear functions is linear: two
    links give the slope :math:`b_2 b_1` and the intercept :math:`c_2 + b_2 c_1`.

    Parameters
    ----------
    links : sequence of EquatingResult, KernelEquatingResult or CompositeEquatingResult
        At least two equating functions, in the order in which they are applied. The possible
        scores of form Y of every link must be the possible scores of form X of the next.

    Returns
    -------
    CompositeEquatingResult
        With ``kind="chain"``.

    Raises
    ------
    SpecificationError
        If there are fewer than two links, something else than an equating result is given, or
        the score scales of consecutive links do not match.

    Examples
    --------
    >>> import flexpyequate as fe
    >>> x = fe.ScoreDistribution.from_frequencies(scores=range(5), frequencies=[2, 6, 9, 5, 2])
    >>> y = fe.ScoreDistribution.from_frequencies(scores=range(5), frequencies=[1, 4, 9, 7, 3])
    >>> z = fe.ScoreDistribution.from_frequencies(scores=range(5), frequencies=[3, 7, 8, 4, 2])
    >>> chain = fe.compose_equatings(
    ...     [fe.equate(x, y, method="linear"), fe.equate(y, z, method="linear")]
    ... )
    >>> round(chain.slope, 3), round(chain.intercept, 3)
    (1.054, -0.273)
    """
    components = _components(links, "links", 2)
    for position, (link, following) in enumerate(pairwise(components)):
        if not _same_scores(_target_scores(link), following.scores):
            raise SpecificationError(
                f"Link {position + 1} leads to a form with other possible scores than the form "
                f"that link {position + 2} starts from."
            )
    first = components[0]
    equated = np.asarray(first.scores, dtype=np.float64)
    slope: float | None = 1.0
    intercept: float | None = 0.0
    for component in components:
        equated = component.transform(equated)
        pair = _linear(component)
        if pair is None or slope is None or intercept is None:
            slope, intercept = None, None
        else:
            slope, intercept = pair[0] * slope, pair[1] + pair[0] * intercept
    return CompositeEquatingResult(
        kind="chain",
        components=components,
        weights=None,
        scores=first.scores,
        equated=_freeze(np.asarray(equated, dtype=np.float64)),
        slope=slope,
        intercept=intercept,
        target_scores=_target_scores(components[-1]),
    )


@dataclass(frozen=True, eq=False)
class PopulationInvariance:
    r"""Population invariance of an equating function (Dorans & Holland, 2000).

    Returned by :func:`population_invariance`.

    Attributes
    ----------
    scores : numpy.ndarray
        The possible scores of form X.
    rmsd : numpy.ndarray
        Root mean square difference :math:`\mathrm{RMSD}(x)` at each possible score, in units of
        the standard deviation of form Y in the whole population.
    remsd : float
        Root expected mean square difference, in the same units.
    weights : numpy.ndarray
        The weights :math:`w_j` of the subpopulations.
    differences : numpy.ndarray of shape (n_subgroups, n_scores)
        :math:`e_{P_j}(x) - e_P(x)`, in score units of form Y.
    sd_y : float
        The standard deviation :math:`\sigma_{YP}` of form Y in the whole population.
    """

    scores: FloatArray
    rmsd: FloatArray
    remsd: float
    weights: FloatArray
    differences: FloatArray
    sd_y: float

    @property
    def table(self) -> pd.DataFrame:
        """One row per possible score of form X: ``score`` and ``rmsd``."""
        return pd.DataFrame({"score": self.scores, "rmsd": self.rmsd})

    def __repr__(self) -> str:
        """Return a short description."""
        return (
            f"PopulationInvariance(n_subgroups={self.weights.size}, "
            f"n_scores={self.scores.size}, remsd={self.remsd:.6g})"
        )


def population_invariance(
    total: EquatingResult | KernelEquatingResult,
    subgroups: Sequence[EquatingResult | KernelEquatingResult],
    *,
    weights: ArrayLike | None = None,
    ddof: int = 0,
) -> PopulationInvariance:
    r"""Measure how much an equating function depends on the subpopulation.

    The population :math:`P` is divided into subpopulations :math:`P_j` with weights
    :math:`w_j`. With :math:`e_P` the equating function computed on :math:`P`, :math:`e_{P_j}`
    the one computed on :math:`P_j` (by any method) and :math:`\sigma_{YP}` the standard
    deviation of form Y in :math:`P`,

    .. math::

        \mathrm{RMSD}(x) = \frac{\sqrt{\sum_j w_j\,[e_{P_j}(x) - e_P(x)]^2}}{\sigma_{YP}},
        \qquad
        \mathrm{REMSD} = \frac{\sqrt{\sum_j w_j\,
        E_P\{[e_{P_j}(X) - e_P(X)]^2\}}}{\sigma_{YP}},

    where :math:`E_P` averages over the distribution of form X in :math:`P` (Dorans & Holland,
    2000, eqs. 2 and 3; they link Y to X and divide by the standard deviation of X). Both are
    zero when the function is the same in every subpopulation.

    Parameters
    ----------
    total : EquatingResult or KernelEquatingResult
        The equating function computed on the whole population, for equivalent groups or a
        single group. Its ``x`` gives the distribution for :math:`E_P` and its ``y`` gives
        :math:`\sigma_{YP}`.
    subgroups : sequence of EquatingResult or KernelEquatingResult
        The equating functions computed on the subpopulations, with the same possible scores of
        form X as ``total``.
    weights : array_like, optional
        The weights :math:`w_j`: non-negative, summing to 1. By default they are proportional
        to the numbers of examinees of form X in the subgroups.
    ddof : int, default 0
        Delta degrees of freedom of :math:`\sigma_{YP}`: 0 (population form) or 1.

    Returns
    -------
    PopulationInvariance
        ``rmsd`` at every possible score of form X, and ``remsd``.

    Raises
    ------
    SpecificationError
        If ``total`` or a subgroup is not a result for equivalent groups or a single group, the
        possible scores differ, there is no subgroup, or the weights are not as described.

    References
    ----------
    Dorans, N. J., & Holland, P. W. (2000). Population invariance and the equatability of tests:
    Basic theory and the linear case. *Journal of Educational Measurement, 37*(4), 281-306.

    Examples
    --------
    >>> import flexpyequate as fe
    >>> def form(frequencies):
    ...     return fe.ScoreDistribution.from_frequencies(scores=range(5), frequencies=frequencies)
    >>> x_1, y_1 = form([2, 6, 9, 5, 2]), form([1, 4, 9, 7, 3])
    >>> x_2, y_2 = form([4, 8, 7, 3, 1]), form([3, 6, 9, 4, 2])
    >>> total = fe.equate(form([6, 14, 16, 8, 3]), form([4, 10, 18, 11, 5]), method="linear")
    >>> groups = [fe.equate(x_1, y_1, method="linear"), fe.equate(x_2, y_2, method="linear")]
    >>> round(fe.population_invariance(total, groups).remsd, 4)
    0.0442
    """
    results = [total, *_invariance_results(subgroups)]
    for name, result in zip(["total"] + ["A subgroup"] * (len(results) - 1), results, strict=True):
        if not isinstance(result, (EquatingResult, KernelEquatingResult)):
            raise SpecificationError(
                f"{name} must be a result of equate() or kernel_equate(), got "
                f"{type(result).__name__}."
            )
        if result.design not in ("equivalent_groups", "single_group"):
            raise SpecificationError(
                "population_invariance() covers equivalent groups and a single group; "
                f"{name} has the design {result.design!r}."
            )
        if not _same_scores(total.scores, result.scores):
            raise SpecificationError(
                "The subgroups must have the same possible scores of form X as total."
            )
    groups = results[1:]
    if weights is None:
        sizes = np.array([group.x.n for group in groups], dtype=np.float64)
        weight_values = sizes / sizes.sum()
    else:
        try:
            weight_values = np.asarray(weights, dtype=np.float64)
        except (TypeError, ValueError):
            raise SpecificationError(f"weights must be numbers, got {weights!r}.") from None
        if weight_values.shape != (len(groups),):
            raise SpecificationError(
                f"weights must have one value per subgroup ({len(groups)}), got "
                f"{weight_values.size}."
            )
        if not np.all(np.isfinite(weight_values)) or np.any(weight_values < 0):
            raise SpecificationError(f"weights must be non-negative and finite, got {weights!r}.")
        if abs(float(weight_values.sum()) - 1.0) > 1e-9:
            raise SpecificationError(
                f"weights must sum to 1, got a sum of {float(weight_values.sum())!r}."
            )
    if ddof not in (0, 1):
        raise SpecificationError(f"ddof must be 0 or 1, got {ddof}.")
    sd_y = float(total.y.sd(ddof=ddof))
    if not sd_y > 0:
        raise SpecificationError("Form Y has no variance in the whole population.")
    differences = np.array([group.equated - total.equated for group in groups])
    mean_square = weight_values @ differences**2
    rmsd = np.sqrt(mean_square) / sd_y
    remsd = float(np.sqrt(total.x.probabilities @ mean_square) / sd_y)
    return PopulationInvariance(
        scores=total.scores,
        rmsd=_freeze(np.asarray(rmsd, dtype=np.float64)),
        remsd=remsd,
        weights=_freeze(np.asarray(weight_values, dtype=np.float64)),
        differences=_freeze(np.asarray(differences, dtype=np.float64)),
        sd_y=sd_y,
    )


def _invariance_results(subgroups: object) -> list[EquatingResult | KernelEquatingResult]:
    if isinstance(subgroups, (EquatingResult, KernelEquatingResult)):
        raise SpecificationError("subgroups must be a sequence of equating results.")
    try:
        groups = list(cast(Iterable[EquatingResult | KernelEquatingResult], subgroups))
    except TypeError:
        raise SpecificationError("subgroups must be a sequence of equating results.") from None
    if not groups:
        raise SpecificationError("population_invariance() needs at least one subgroup.")
    return groups
