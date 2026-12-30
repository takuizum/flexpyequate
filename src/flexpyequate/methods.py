"""Equating methods that take options, and what they report back.

A method without options is named by a string (``method="linear"``). A method with options is
specified by a small frozen dataclass (``method=CircleArc(arc="symmetric")``), so that an option
can only be given to the method it belongs to; the string ``"circle_arc"`` is short for
``CircleArc()`` and ``"nominal_weights"`` for ``NominalWeights()``. The values that a method
resolved from the data are returned in ``EquatingResult.details``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np

from flexpyequate._small_sample import ArcForm
from flexpyequate.errors import SpecificationError

__all__ = [
    "ArcForm",
    "CircleArc",
    "CircleArcDetails",
    "MidpointMethod",
    "NominalWeights",
    "NominalWeightsDetails",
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

    @property
    def n_items(self) -> tuple[float, float, float] | None:
        """The three numbers of items :math:`(K_X, K_Y, K_V)`, or ``None`` if not given."""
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
    midpoint : str or NominalWeights, optional
        With an anchor test (required there, not allowed otherwise): the method that equates the
        mean of form X, ``"nominal_weights"``, ``"tucker"``, ``"levine_observed"`` (needs
        ``anchor`` of :func:`flexpyequate.equate`), ``"braun_holland"``, ``"chained_mean"`` or
        ``"chained_linear"``, or a :class:`NominalWeights` object with the numbers of items.
        ``"nominal_weights"`` is short for ``NominalWeights()``. Livingston & Kim (2009)
        propose ``"chained_linear"``.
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
    midpoint: MidpointMethod | NominalWeights | None = None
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
            or isinstance(self.midpoint, NominalWeights)
            or (isinstance(self.midpoint, str) and self.midpoint in get_args(MidpointMethod))
        ):
            raise SpecificationError(
                f"Unknown midpoint {self.midpoint!r}; choose one of "
                f"{', '.join(get_args(MidpointMethod))}, or a NominalWeights object."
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
class NominalWeightsDetails:
    """What nominal weights mean equating used.

    Attributes
    ----------
    n_items_x, n_items_y, n_items_anchor : float
        The numbers of items of form X, form Y and the anchor: as given, or the numbers of
        score steps of the three scales.
    """

    n_items_x: float
    n_items_y: float
    n_items_anchor: float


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
    midpoint_details : NominalWeightsDetails or None
        With the nominal weights middle point: the numbers of items that were used.
    """

    arc: ArcForm
    midpoint_method: MidpointMethod | None
    low_point: tuple[float, float]
    midpoint: tuple[float, float]
    high_point: tuple[float, float]
    center: tuple[float, float] | None
    radius: float | None
    midpoint_details: NominalWeightsDetails | None = None
