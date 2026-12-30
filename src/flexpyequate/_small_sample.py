"""Small-sample equating: circle-arc equating and the nominal weights method.

Formulas as written out by Albano (2016), who attributes circle-arc equating to Livingston & Kim
(2009, 2010) and nominal weights mean equating to Babcock, Albano & Raymond (2012). Pure functions
on numbers and arrays; the public interface is :func:`flexpyequate.equate`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from flexpyequate._neat import GroupMoments
from flexpyequate.distributions import FloatArray
from flexpyequate.errors import SpecificationError

ArcForm = Literal["simplified", "symmetric"]
Point = tuple[float, float]

# The middle point counts as lying on the line through the end points when its vertical distance
# from the line is at most this times max(1, |y_H - y_L|).
_COLLINEAR_TOLERANCE = 1e-12


def synthetic_means(
    group_1: GroupMoments, group_2: GroupMoments, gamma_1: float, gamma_2: float, weight_1: float
) -> Point:
    r"""Means of X and Y in the synthetic population :math:`T = w_1 P_1 + w_2 P_2`.

    .. math::

        \mu_s(X) &= \mu_1(X) - w_2 \gamma_1 [\mu_1(V) - \mu_2(V)] \\
        \mu_s(Y) &= \mu_2(Y) + w_1 \gamma_2 [\mu_1(V) - \mu_2(V)]

    (Kolen & Brennan, 2014, ch. 4). With the nominal weights
    :math:`\gamma_1 = K_X / K_V` and :math:`\gamma_2 = K_Y / K_V` (ratios of the numbers of
    items; Babcock, Albano & Raymond, 2012; Albano, 2016) these are the means of nominal weights
    mean equating.
    """
    mean_gap = group_1.mean_anchor - group_2.mean_anchor
    return (
        group_1.mean_total - (1.0 - weight_1) * gamma_1 * mean_gap,
        group_2.mean_total + weight_1 * gamma_2 * mean_gap,
    )


def chained_midpoint(group_1: GroupMoments, group_2: GroupMoments, *, linear: bool) -> Point:
    r"""Chained mean or chained linear equating of the mean of X.

    .. math::

        \text{chained mean:}\quad & \bigl(\mu_1(X),\ \mu_2(Y) + \mu_1(V) - \mu_2(V)\bigr) \\
        \text{chained linear:}\quad & \Bigl(\mu_1(X),\ \mu_2(Y)
            + \frac{\sigma_2(Y)}{\sigma_2(V)}\,[\mu_1(V) - \mu_2(V)]\Bigr)

    (Albano, 2016, appendix on chained linear equating).
    """
    slope = float(np.sqrt(group_2.variance_total / group_2.variance_anchor)) if linear else 1.0
    return (
        group_1.mean_total,
        group_2.mean_total + slope * (group_1.mean_anchor - group_2.mean_anchor),
    )


@dataclass(frozen=True)
class CircleArc:
    """A circle-arc equating function through a low, a middle and a high point.

    ``center`` and ``radius`` describe the circle of the formula: for the symmetric form the
    circle through the three points, for the simplified form the circle through
    :math:`(x_L, 0)`, :math:`(x_M, y_M^*)` and :math:`(x_H, 0)`. Both are ``None`` and ``sign``
    is 0 when the middle point lies on the line through the end points.
    """

    low: Point
    middle: Point
    high: Point
    form: ArcForm
    center: Point | None
    radius: float | None
    sign: float

    def line(self, values: FloatArray) -> FloatArray:
        r"""Line through the end points, :math:`\ell(x)`."""
        slope = (self.high[1] - self.low[1]) / (self.high[0] - self.low[0])
        return np.asarray(self.low[1] + slope * (values - self.low[0]), dtype=np.float64)

    def __call__(self, values: FloatArray) -> FloatArray:
        """Equated scores: the arc between the end points, the line outside them."""
        line = self.line(values)
        if self.center is None or self.radius is None:
            return line
        inside = (values >= self.low[0]) & (values <= self.high[0])
        center_x, center_y = self.center
        distance = values - center_x
        root = np.sqrt(np.maximum(self.radius**2 - distance**2, 0.0))
        if self.form == "symmetric":
            curve = center_y + self.sign * root
        else:
            # The center lies beyond the chord (sign * y_c <= 0), so
            # y_c + sign * root = sign * (root - |y_c|) = sign * (h^2 - d^2) / (root + |y_c|),
            # using r^2 - y_c^2 = h^2: two large numbers are not subtracted.
            chord = (self.high[0] - values) * (values - self.low[0])
            denominator = root + abs(center_y)
            arc = np.divide(chord, denominator, out=np.zeros_like(root), where=denominator > 0)
            curve = line + self.sign * arc
        return np.asarray(np.where(inside, curve, line), dtype=np.float64)


def circle_arc(low: Point, middle: Point, high: Point, form: ArcForm) -> CircleArc:
    r"""Circle-arc equating function through three points.

    With the line through the end points
    :math:`\ell(x) = y_L + \frac{y_H - y_L}{x_H - x_L}(x - x_L)`:

    *Symmetric* form: the circle through :math:`(x_L, y_L)`, :math:`(x_M, y_M)` and
    :math:`(x_H, y_H)`. Its center solves

    .. math::

        2(x_L - x_H)\,x_c + 2(y_L - y_H)\,y_c &= x_L^2 - x_H^2 + y_L^2 - y_H^2 \\
        2(x_M - x_H)\,x_c + 2(y_M - y_H)\,y_c &= x_M^2 - x_H^2 + y_M^2 - y_H^2,

    :math:`r = \sqrt{(x_c - x_L)^2 + (y_c - y_L)^2}` and
    :math:`e_Y(x) = y_c \pm \sqrt{r^2 - (x - x_c)^2}`, with :math:`+` when
    :math:`y_M > \ell(x_M)` and :math:`-` when :math:`y_M < \ell(x_M)`.

    *Simplified* form: :math:`\ell` plus the arc through :math:`(x_L, 0)`,
    :math:`(x_M, y_M^*)` and :math:`(x_H, 0)`, :math:`y_M^* = y_M - \ell(x_M)`:

    .. math::

        x_c^* = \frac{x_H^2 - x_L^2}{2(x_H - x_L)}, \qquad
        y_c^* = \frac{x_L^2 (x_H - x_M) - (x_M^2 + y_M^{*2})(x_H - x_L) + x_H^2 (x_M - x_L)}
                     {2\,y_M^* (x_L - x_H)},

    :math:`r^* = \sqrt{(x_c^* - x_L)^2 + y_c^{*2}}` and
    :math:`e_Y(x) = \ell(x) + y_c^* \pm \sqrt{r^{*2} - (x - x_c^*)^2}` with the sign of
    :math:`y_M^*` (Livingston & Kim, 2009, 2010, as given by Albano, 2016).

    Outside :math:`[x_L, x_H]`, and everywhere when the middle point lies on :math:`\ell`, the
    function is :math:`\ell`.

    The formulas take one half of a circle, which passes through both end points only if the
    middle point is not too far from :math:`\ell`: for the simplified form
    :math:`(x_M - x_c^*)^2 + y_M^{*2} \le (x_H - x_L)^2 / 4` (the center then lies beyond the
    chord, :math:`\pm y_c^* \le 0`), for the symmetric form :math:`\pm (y_L - y_c) \ge 0` and
    :math:`\pm (y_H - y_c) \ge 0`.

    Raises
    ------
    SpecificationError
        If not :math:`x_L < x_M < x_H`, or if the arc is not a function of :math:`x` between
        the end points (an end point lies on the other half of the circle).
    """
    x_low, y_low = low
    x_mid, y_mid = middle
    x_high, y_high = high
    if not x_low < x_mid < x_high:
        raise SpecificationError(
            "Circle-arc equating needs the middle point between the end points on the form-X "
            f"scale: low {x_low:g} < middle {x_mid:g} < high {x_high:g} does not hold."
        )
    slope = (y_high - y_low) / (x_high - x_low)
    offset = y_mid - (y_low + slope * (x_mid - x_low))
    if abs(offset) <= _COLLINEAR_TOLERANCE * max(1.0, abs(y_high - y_low)):
        return CircleArc(low, middle, high, form, center=None, radius=None, sign=0.0)
    sign = 1.0 if offset > 0 else -1.0
    if form == "symmetric":
        matrix = np.array(
            [
                [2 * (x_low - x_high), 2 * (y_low - y_high)],
                [2 * (x_mid - x_high), 2 * (y_mid - y_high)],
            ]
        )
        right = np.array(
            [
                x_low**2 - x_high**2 + y_low**2 - y_high**2,
                x_mid**2 - x_high**2 + y_mid**2 - y_high**2,
            ]
        )
        center_x, center_y = (float(value) for value in np.linalg.solve(matrix, right))
        radius = float(np.hypot(center_x - x_low, center_y - y_low))
        slack = 1e-9 * radius
        if sign * (y_low - center_y) < -slack or sign * (y_high - center_y) < -slack:
            raise _not_a_function("symmetric", offset)
        return CircleArc(low, middle, high, form, (center_x, center_y), radius, sign)
    center_x = (x_high**2 - x_low**2) / (2 * (x_high - x_low))
    center_y = (
        x_low**2 * (x_high - x_mid)
        - (x_mid**2 + offset**2) * (x_high - x_low)
        + x_high**2 * (x_mid - x_low)
    ) / (2 * offset * (x_low - x_high))
    radius = float(np.hypot(center_x - x_low, center_y))
    if sign * center_y > 1e-9 * radius:
        raise _not_a_function("simplified", offset)
    return CircleArc(low, middle, high, form, (float(center_x), float(center_y)), radius, sign)


def _not_a_function(form: ArcForm, offset: float) -> SpecificationError:
    return SpecificationError(
        f"The {form} circle arc through the three points is not a function of the form-X "
        "score: an end point lies on the other half of the circle. The middle point is "
        f"{abs(offset):.4g} away from the line through the end points, too far for an arc."
    )
