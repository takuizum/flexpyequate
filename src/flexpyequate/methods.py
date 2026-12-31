"""Equating methods and standard errors that take options, and what the methods report back.

A method without options is named by a string (``method="linear"``). A method with options is
specified by a small frozen dataclass (``method=CircleArc(arc="symmetric")``), so that an option
can only be given to the method it belongs to; the string ``"circle_arc"`` is short for
``CircleArc()`` and ``"nominal_weights"`` for ``NominalWeights()``. The Levine methods need the
kind of anchor and have no short form. The bootstrap standard error is specified in the same
way (``standard_error=Bootstrap(rng=1)``). The values that a method resolved from the data are
returned in ``EquatingResult.details``, in one class per method.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, get_args

import numpy as np
from numpy.typing import ArrayLike

from flexpyequate._neat import Anchor
from flexpyequate._small_sample import ArcForm
from flexpyequate.errors import SpecificationError

if TYPE_CHECKING:
    import pandas as pd

    from flexpyequate.distributions import ScoreDistribution

__all__ = [
    "Anchor",
    "ArcForm",
    "Bootstrap",
    "BraunHollandDetails",
    "ChainedEquipercentileDetails",
    "CircleArc",
    "CircleArcDetails",
    "FrequencyEstimationDetails",
    "LevineObserved",
    "LevineObservedDetails",
    "LevineTrue",
    "LevineTrueDetails",
    "MidpointMethod",
    "NominalWeights",
    "NominalWeightsDetails",
    "TuckerDetails",
]

MidpointMethod = Literal[
    "nominal_weights",
    "tucker",
    "levine_observed",
    "braun_holland",
    "chained_mean",
    "chained_linear",
]


def _as_point(value: object, name: str) -> tuple[float, float]:
    """Return ``value`` as a pair of finite floats (form-X score, form-Y score)."""
    try:
        x_value, y_value = (float(item) for item in value)  # type: ignore[attr-defined]
    except (TypeError, ValueError):
        raise SpecificationError(
            f"{name} must be a pair (form-X score, form-Y score), got {value!r}."
        ) from None
    if not (np.isfinite(x_value) and np.isfinite(y_value)):
        raise SpecificationError(f"{name} must be finite, got {value!r}.")
    return x_value, y_value


def _check_anchor(anchor: object, name: str) -> None:
    if not (isinstance(anchor, str) and anchor in get_args(Anchor)):
        raise SpecificationError(
            f'{name} needs anchor="internal" (the anchor items count towards the total score) '
            f'or anchor="external" (the anchor is scored separately), got {anchor!r}.'
        )


@dataclass(frozen=True, kw_only=True)
class LevineObserved:
    r"""Levine observed-score linear equating (Kolen & Brennan, 2014, section 4.2).

    Pass it as ``method`` of :func:`flexpyequate.equate`, or as ``midpoint`` of
    :class:`CircleArc`. See :func:`flexpyequate.equate` for the formulas.

    Parameters
    ----------
    anchor : {"internal", "external"}
        ``"internal"`` if the anchor items count towards the total scores, ``"external"`` if the
        anchor is scored separately. The two give different :math:`\gamma`, so there is no
        default.

    Raises
    ------
    SpecificationError
        If ``anchor`` is not one of the two choices.

    Examples
    --------
    >>> import flexpyequate as fe
    >>> fe.LevineObserved(anchor="internal")
    LevineObserved(anchor='internal')
    """

    anchor: Anchor

    def __post_init__(self) -> None:
        """Check the kind of anchor."""
        _check_anchor(self.anchor, "LevineObserved")


@dataclass(frozen=True, kw_only=True)
class LevineTrue:
    r"""Levine true-score linear equating (Kolen & Brennan, 2014, section 4.2).

    Pass it as ``method`` of :func:`flexpyequate.equate`. See :func:`flexpyequate.equate` for
    the formulas.

    Parameters
    ----------
    anchor : {"internal", "external"}
        ``"internal"`` if the anchor items count towards the total scores, ``"external"`` if the
        anchor is scored separately. There is no default.

    Raises
    ------
    SpecificationError
        If ``anchor`` is not one of the two choices.

    Examples
    --------
    >>> import flexpyequate as fe
    >>> fe.LevineTrue(anchor="external")
    LevineTrue(anchor='external')
    """

    anchor: Anchor

    def __post_init__(self) -> None:
        """Check the kind of anchor."""
        _check_anchor(self.anchor, "LevineTrue")


@dataclass(frozen=True, kw_only=True)
class Bootstrap:
    r"""Bootstrap standard errors of equating (Kolen & Brennan, 2014, section 7.2).

    Pass it as ``standard_error`` of :func:`flexpyequate.equate`. Every replication draws
    :math:`N` examinees with replacement from every sample and repeats the whole procedure.

    Parameters
    ----------
    rng : numpy.random.Generator or int
        Random number generator or non-negative integer seed. Required, so that a result can be
        reproduced.
    n_replications : int, default 1000
        Number of bootstrap samples :math:`B` (R ``equate::bootstrap``'s ``reps``), at least 2.
    criterion : array_like, optional
        The equating function that the bootstrap samples are compared with, as one value for
        every possible score of form X (R ``equate::bootstrap``'s ``crit``): for example the
        ``equated`` scores of another method, or the true function in a simulation. The result
        then has ``bootstrap_bias`` and ``bootstrap_rmse`` with respect to it. By default the
        criterion is the function estimated from the whole sample, which gives the bootstrap
        estimate of bias.

    Raises
    ------
    SpecificationError
        If ``rng`` is neither a generator nor a non-negative integer, ``n_replications`` is
        not an integer of at least 2, or ``criterion`` is not a sequence of finite numbers.

    Examples
    --------
    >>> import flexpyequate as fe
    >>> fe.Bootstrap(rng=1, n_replications=500)
    Bootstrap(rng=1, n_replications=500, criterion=None)
    """

    rng: np.random.Generator | int
    n_replications: int = 1000
    criterion: ArrayLike | None = None

    def __post_init__(self) -> None:
        """Check the generator, the number of replications and the criterion."""
        _as_generator(self.rng)
        _check_replications(self.n_replications)
        if self.criterion is not None:
            try:
                values = np.asarray(self.criterion, dtype=np.float64)
            except (TypeError, ValueError):
                raise SpecificationError(
                    "criterion must be a sequence of numbers, one for every possible score of "
                    f"form X, got {self.criterion!r}."
                ) from None
            if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
                raise SpecificationError(
                    "criterion must be a one-dimensional sequence of finite numbers, one for "
                    "every possible score of form X."
                )
            object.__setattr__(self, "criterion", tuple(float(value) for value in values))

    def _generator(self) -> np.random.Generator:
        """Return ``rng`` itself, or a new generator seeded with the integer ``rng``."""
        return _as_generator(self.rng)


def _as_generator(rng: object) -> np.random.Generator:
    """Return ``rng`` itself, or a new generator seeded with the integer ``rng``."""
    if isinstance(rng, np.random.Generator):
        return rng
    if isinstance(rng, (int, np.integer)) and not isinstance(rng, bool) and rng >= 0:
        return np.random.default_rng(int(rng))
    raise SpecificationError(
        "The bootstrap needs rng: a numpy.random.Generator or a non-negative integer seed "
        f"(standard_error=Bootstrap(rng=...)), got {rng!r}."
    )


def _check_replications(n_replications: object) -> None:
    if not (
        isinstance(n_replications, (int, np.integer))
        and not isinstance(n_replications, bool)
        and n_replications >= 2
    ):
        raise SpecificationError(
            f"n_replications must be an integer of at least 2, got {n_replications!r}."
        )


@dataclass(frozen=True, kw_only=True)
class NominalWeights:
    r"""Nominal weights mean equating (Babcock, Albano & Raymond, 2012).

    Mean equating in the synthetic population of the anchor-test design,
    :math:`e_Y(x) = x - \mu_s(X) + \mu_s(Y)`, with the regression slopes of the Tucker method
    replaced by ratios of the numbers of items,

    .. math:: \gamma_1 = \frac{K_X}{K_V}, \qquad \gamma_2 = \frac{K_Y}{K_V} .

    Pass it as ``method`` of :func:`flexpyequate.equate`, or as ``midpoint`` of
    :class:`CircleArc`. ``method="nominal_weights"`` is short for ``NominalWeights()``.

    Parameters
    ----------
    n_items_x, n_items_y, n_items_anchor : float, optional
        The numbers of items :math:`K_X`, :math:`K_Y` and :math:`K_V` of form X, form Y and the
        anchor. Give all three or none. By default each is the number of score steps of its
        scale, (highest - lowest possible score) / increment, which is the number of items for
        number-right scores. Babcock, Albano & Raymond (2012) write the method for an internal
        anchor, where :math:`K_X` and :math:`K_Y` count all items of a form, the anchor items
        included; they do not treat an external anchor.

    Raises
    ------
    SpecificationError
        If only some of the three numbers are given, or one is not a positive finite number.

    Examples
    --------
    >>> import flexpyequate as fe
    >>> fe.NominalWeights(n_items_x=36, n_items_y=36, n_items_anchor=12)
    NominalWeights(n_items_x=36.0, n_items_y=36.0, n_items_anchor=12.0)
    """

    n_items_x: float | None = None
    n_items_y: float | None = None
    n_items_anchor: float | None = None

    def __post_init__(self) -> None:
        """Check the numbers of items and store them as floats."""
        names = ("n_items_x", "n_items_y", "n_items_anchor")
        values = [getattr(self, name) for name in names]
        given = [value is not None for value in values]
        if any(given) and not all(given):
            missing = ", ".join(name for name, has in zip(names, given, strict=True) if not has)
            raise SpecificationError(
                "Give all three numbers of items (n_items_x, n_items_y, n_items_anchor) or "
                f"none; missing {missing}."
            )
        for name, value in zip(names, values, strict=True):
            if value is None:
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                raise SpecificationError(f"{name} must be a number, got {value!r}.") from None
            if isinstance(value, bool) or not (np.isfinite(number) and number > 0):
                raise SpecificationError(f"{name} must be positive and finite, got {value!r}.")
            object.__setattr__(self, name, number)

    def _n_items(self) -> tuple[float, float, float] | None:
        """Return the numbers of items :math:`(K_X, K_Y, K_V)`, or ``None`` if not given."""
        if self.n_items_x is None or self.n_items_y is None or self.n_items_anchor is None:
            return None
        return self.n_items_x, self.n_items_y, self.n_items_anchor


@dataclass(frozen=True, kw_only=True)
class CircleArc:
    r"""Circle-arc equating (Livingston & Kim, 2009).

    The equating function is an arc of a circle through a low point :math:`(x_L, y_L)`, a high
    point :math:`(x_H, y_H)` and a middle point :math:`(x_M, y_M)` estimated from the data; see
    :func:`flexpyequate.equate` for the formulas. Pass it as ``method`` of
    :func:`flexpyequate.equate`. ``method="circle_arc"`` is short for ``CircleArc()``.

    Parameters
    ----------
    arc : {"simplified", "symmetric"}, default "simplified"
        The simplified arc (the line through the end points plus an arc; the form that
        Livingston & Kim, 2009, propose, R ``equate``'s ``simple = TRUE``) or the symmetric arc
        (the circle through the three points; Kim & Livingston, 2010).
    midpoint : str or NominalWeights or LevineObserved, optional
        With an anchor test (required there, not allowed otherwise): the method that equates the
        mean of form X, ``"nominal_weights"``, ``"tucker"``, ``"braun_holland"``,
        ``"chained_mean"`` or ``"chained_linear"``, a :class:`NominalWeights` object with the
        numbers of items, or a :class:`LevineObserved` object with the kind of anchor.
        ``"nominal_weights"`` is short for ``NominalWeights()``. (The string
        ``"levine_observed"`` with ``anchor`` of :func:`flexpyequate.equate` is deprecated.)
        Livingston & Kim (2009) propose ``"chained_linear"``.
    low_point, high_point : tuple of float, optional
        The end points as pairs (form-X score, form-Y score). By default the lowest possible
        scores and the highest possible scores of the two forms (as R ``equate``). Livingston &
        Kim (2009) take the lowest *meaningful* scores as the low point and recommend the scores
        expected by chance for multiple-choice tests, for example ``low_point=(10, 10)`` for 40
        four-option items on each form. Scores below the low point are then equated by the line
        from the lowest possible scores to the low point (Livingston & Kim, 2009, p. 332), and
        scores above a high point that is not the top of the scale by the line from the high
        point to the highest possible scores.

    Raises
    ------
    SpecificationError
        If ``arc`` or ``midpoint`` is not one of the choices, an end point is not a pair of
        finite numbers, or the low point does not lie below the high point on the form-X scale.

    Examples
    --------
    >>> import flexpyequate as fe
    >>> fe.CircleArc(arc="symmetric", low_point=(5, 5))
    CircleArc(arc='symmetric', midpoint=None, low_point=(5.0, 5.0), high_point=None)
    """

    arc: ArcForm = "simplified"
    midpoint: MidpointMethod | NominalWeights | LevineObserved | None = None
    low_point: tuple[float, float] | None = None
    high_point: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        """Check the choices and store the end points as pairs of floats."""
        if self.arc not in get_args(ArcForm):
            raise SpecificationError(
                f"Unknown arc {self.arc!r}; choose one of {', '.join(get_args(ArcForm))}."
            )
        if not (
            self.midpoint is None
            or isinstance(self.midpoint, (NominalWeights, LevineObserved))
            or (isinstance(self.midpoint, str) and self.midpoint in get_args(MidpointMethod))
        ):
            raise SpecificationError(
                f"Unknown midpoint {self.midpoint!r}; choose one of "
                f"{', '.join(get_args(MidpointMethod))}, or a NominalWeights or LevineObserved "
                "object."
            )
        for name in ("low_point", "high_point"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _as_point(value, name))
        if (
            self.low_point is not None
            and self.high_point is not None
            and not self.low_point[0] < self.high_point[0]
        ):
            raise SpecificationError(
                "low_point must lie below high_point on the form-X scale, got "
                f"{self.low_point} and {self.high_point}."
            )


@dataclass(frozen=True)
class TuckerDetails:
    r"""What the Tucker method used.

    Attributes
    ----------
    synthetic_weight : float
        Weight :math:`w_1` of the population that took form X in the synthetic population.
    gamma : tuple of float
        The regression slopes :math:`(\gamma_1, \gamma_2)`.
    synthetic_moments : pandas.DataFrame or None
        Mean and standard deviation of X and Y in the synthetic population (rows ``x`` and
        ``y``, columns ``mean`` and ``sd``); ``None`` when the method only supplies the middle
        point of a circle arc. Not part of the comparison of two details objects.
    """

    synthetic_weight: float
    gamma: tuple[float, float]
    synthetic_moments: pd.DataFrame | None = field(default=None, compare=False)


@dataclass(frozen=True)
class LevineObservedDetails:
    r"""What the Levine observed-score method used.

    Attributes
    ----------
    anchor : str
        ``"internal"`` or ``"external"``.
    synthetic_weight : float
        Weight :math:`w_1` of the population that took form X in the synthetic population.
    gamma : tuple of float
        :math:`(\gamma_1, \gamma_2)` under the classical congeneric model.
    synthetic_moments : pandas.DataFrame or None
        Mean and standard deviation of X and Y in the synthetic population (rows ``x`` and
        ``y``, columns ``mean`` and ``sd``); ``None`` when the method only supplies the middle
        point of a circle arc. Not part of the comparison of two details objects.
    """

    anchor: Anchor
    synthetic_weight: float
    gamma: tuple[float, float]
    synthetic_moments: pd.DataFrame | None = field(default=None, compare=False)


@dataclass(frozen=True)
class LevineTrueDetails:
    r"""What the Levine true-score method used.

    Attributes
    ----------
    anchor : str
        ``"internal"`` or ``"external"``.
    gamma : tuple of float
        :math:`(\gamma_1, \gamma_2)` under the classical congeneric model.
    """

    anchor: Anchor
    gamma: tuple[float, float]


@dataclass(frozen=True)
class BraunHollandDetails:
    """What the Braun-Holland method used.

    Attributes
    ----------
    synthetic_weight : float
        Weight :math:`w_1` of the population that took form X in the synthetic population.
    synthetic_moments : pandas.DataFrame or None
        Mean and standard deviation of X and Y in the synthetic population (rows ``x`` and
        ``y``, columns ``mean`` and ``sd``); ``None`` when the method only supplies the middle
        point of a circle arc. Not part of the comparison of two details objects.
    """

    synthetic_weight: float
    synthetic_moments: pd.DataFrame | None = field(default=None, compare=False)


@dataclass(frozen=True)
class FrequencyEstimationDetails:
    """What frequency estimation (post-stratification) equipercentile equating used.

    Attributes
    ----------
    synthetic_weight : float
        Weight :math:`w_1` of the population that took form X in the synthetic population.
    synthetic_moments : pandas.DataFrame
        Mean and standard deviation of X and Y in the synthetic population (rows ``x`` and
        ``y``, columns ``mean`` and ``sd``). Not part of the comparison of two details objects.
    """

    synthetic_weight: float
    synthetic_moments: pd.DataFrame = field(compare=False)


@dataclass(frozen=True)
class ChainedEquipercentileDetails:
    """What chained equipercentile equating used.

    Attributes
    ----------
    anchor_distributions : tuple of ScoreDistribution
        The anchor distributions in the population that took X and in the population that took
        Y.
    """

    anchor_distributions: tuple[ScoreDistribution, ScoreDistribution]


@dataclass(frozen=True)
class NominalWeightsDetails:
    r"""What nominal weights mean equating used.

    Attributes
    ----------
    n_items_x, n_items_y, n_items_anchor : float
        The numbers of items of form X, form Y and the anchor: as given, or the numbers of
        score steps of the three scales.
    synthetic_weight : float
        Weight :math:`w_1` of the population that took form X in the synthetic population.
    gamma : tuple of float
        :math:`(\gamma_1, \gamma_2) = (K_X / K_V, K_Y / K_V)`.
    synthetic_moments : pandas.DataFrame or None
        Means of X and Y in the synthetic population (rows ``x`` and ``y``, columns ``mean`` and
        ``sd``; the method estimates no standard deviation, so ``sd`` is NaN); ``None`` when
        the method only supplies the middle point of a circle arc. Not part of the comparison
        of two details objects.
    """

    n_items_x: float
    n_items_y: float
    n_items_anchor: float
    synthetic_weight: float
    gamma: tuple[float, float]
    synthetic_moments: pd.DataFrame | None = field(default=None, compare=False)


@dataclass(frozen=True)
class CircleArcDetails:
    r"""What circle-arc equating used.

    Attributes
    ----------
    arc : str
        ``"simplified"`` or ``"symmetric"``.
    midpoint_method : str or None
        With an anchor test: the method that gave the middle point; ``None`` otherwise (the
        middle point is then the pair of means).
    low_point, midpoint, high_point : tuple of float
        The three points :math:`(x, y)` the arc passes through.
    center : tuple of float or None
        Center :math:`(x_c, y_c)` of the circle in the formula (for the simplified arc, of the
        circle that is added to the line through the end points); ``None`` when the middle
        point lies on that line.
    radius : float or None
        Radius of that circle; ``None`` when the middle point lies on the line.
    midpoint_details : NominalWeightsDetails, TuckerDetails, LevineObservedDetails, \
BraunHollandDetails or None
        What the method of the middle point used (its ``synthetic_moments`` is ``None``);
        ``None`` without an anchor test and for the chained middle points.
    """

    arc: ArcForm
    midpoint_method: MidpointMethod | None
    low_point: tuple[float, float]
    midpoint: tuple[float, float]
    high_point: tuple[float, float]
    center: tuple[float, float] | None
    radius: float | None
    midpoint_details: (
        NominalWeightsDetails | TuckerDetails | LevineObservedDetails | BraunHollandDetails | None
    ) = None
