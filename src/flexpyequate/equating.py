"""Observed-score equating of score distributions.

Identity, mean, linear and equipercentile equating for equivalent groups and a single group, and
the methods for non-equivalent groups with an anchor test: linear (Tucker, Levine, Braun-Holland,
chained) and equipercentile (frequency estimation, chained). Methods for small samples: nominal
weights mean equating, circle-arc equating and the synthetic function (an average with the
identity). Standard errors of equating by the delta method (where a formula exists) and by the
bootstrap.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, cast, get_args

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from flexpyequate._neat import (
    Anchor,
    GroupMoments,
    chained_linear_coefficients,
    levine_gamma,
    levine_true_coefficients,
    post_stratified_distributions,
    synthetic_moments,
    tucker_gamma,
)
from flexpyequate._small_sample import (
    CircleArcFunction,
    chained_midpoint,
    circle_arc,
    synthetic_means,
)
from flexpyequate._standard_errors import (
    MiddlePoint,
    anchor_linear_gradients,
    braun_holland_se,
    gradient_se,
    lord_equipercentile_se,
    mean_linear_gradients,
    middle_point_gradients,
    moment_covariance,
    post_stratified_mean_se,
    quadratic_form_se,
    univariate_moment_covariance,
)
from flexpyequate.distributions import (
    BivariateScoreDistribution,
    FloatArray,
    ScoreDistribution,
    _freeze,
    _percentile_from_proportion,
    _percentile_rank_proportion,
    _snap_to_flat_levels,
)
from flexpyequate.errors import ScoreDistributionError, SparseDataWarning, SpecificationError
from flexpyequate.methods import (
    ArcForm,
    Bootstrap,
    BraunHollandDetails,
    ChainedEquipercentileDetails,
    CircleArc,
    CircleArcDetails,
    FrequencyEstimationDetails,
    LevineObserved,
    LevineObservedDetails,
    LevineTrue,
    LevineTrueDetails,
    MidpointMethod,
    NominalWeights,
    NominalWeightsDetails,
    TuckerDetails,
    _as_generator,
    _check_replications,
)

__all__ = [
    "EquatingMethod",
    "EquatingResult",
    "StandardError",
    "equate",
    "standard_error_of_difference",
]

EquatingMethod = Literal[
    "identity",
    "mean",
    "linear",
    "equipercentile",
    "tucker",
    "levine_observed",
    "levine_true",
    "braun_holland",
    "chained_linear",
    "frequency_estimation",
    "chained_equipercentile",
    "nominal_weights",
    "circle_arc",
]
Design = Literal["equivalent_groups", "single_group", "nonequivalent_groups"]
StandardError = Literal["analytic", "analytic_normal", "bootstrap"]

MethodOptions = CircleArc | NominalWeights | LevineObserved | LevineTrue
MethodDetails = (
    CircleArcDetails
    | NominalWeightsDetails
    | TuckerDetails
    | LevineObservedDetails
    | LevineTrueDetails
    | BraunHollandDetails
    | FrequencyEstimationDetails
    | ChainedEquipercentileDetails
)

_ANCHOR_METHODS = (
    "tucker",
    "levine_observed",
    "levine_true",
    "braun_holland",
    "chained_linear",
    "frequency_estimation",
    "chained_equipercentile",
    "nominal_weights",
)
_SYNTHETIC_METHODS = (
    "tucker",
    "levine_observed",
    "braun_holland",
    "frequency_estimation",
    "nominal_weights",
)
# Methods (and circle-arc middle points) that use no variance or covariance.
_MEAN_ONLY = ("nominal_weights", "chained_mean")


@dataclass(frozen=True)
class _Options:
    """The keyword arguments of :func:`equate` that define the equating function."""

    ddof: int = 0
    synthetic_weight: float | None = None
    anchor: Anchor | None = None
    arc: ArcForm = "simplified"
    midpoint: MidpointMethod | None = None
    low_point: tuple[float, float] | None = None
    high_point: tuple[float, float] | None = None
    n_items: tuple[float, float, float] | None = None
    identity_weight: float | None = None
    spec: MethodOptions | None = None


@dataclass(frozen=True, eq=False)
class EquatingResult:
    r"""An equating function from form X to the scale of form Y.

    Attributes
    ----------
    method : str
        The name of the equating method (``"circle_arc"`` also when a
        :class:`~flexpyequate.CircleArc` object was passed to :func:`equate`).
    design : str
        ``"equivalent_groups"``, ``"single_group"`` or ``"nonequivalent_groups"``.
    x, y : ScoreDistribution
        The distributions of form X and form Y that were equated: the margins for a single
        group; for non-equivalent groups, form X in the population that took it and form Y in the
        population that took it. Frequency estimation is the exception: there they are the
        distributions of X and Y in the synthetic population, which is where the equating is
        defined (their total frequency is :math:`N_1 + N_2`).
    scores : numpy.ndarray
        The possible scores of form X.
    equated : numpy.ndarray
        Form-Y equivalents :math:`e_Y(x_j)` of the possible scores of form X.
    slope, intercept : float or None
        Coefficients of :math:`e_Y(x) = \mathrm{intercept} + \mathrm{slope}\,x` for the
        linear methods (with ``identity_weight``, of the averaged function); ``None`` for the
        equipercentile methods and circle-arc equating.
    ddof : int
        Delta degrees of freedom used for the variances and covariances of the linear methods.
    see : numpy.ndarray or None
        Standard error of equating at each possible score of form X, if ``standard_error`` was
        asked for; ``None`` otherwise.
    standard_error_method : str or None
        How ``see`` was obtained: ``"analytic"``, ``"analytic_normal"`` or ``"bootstrap"``;
        ``None`` without standard errors.
    n_replications : int or None
        Bootstrap: the number of bootstrap samples that ``see`` is based on (samples that could
        not be equated are left out).
    bootstrap_mean : numpy.ndarray or None
        Bootstrap: mean of the equated scores over the bootstrap samples.
    bootstrap_bias : numpy.ndarray or None
        Bootstrap: ``bootstrap_mean`` minus the criterion. The criterion is ``equated`` (the
        function estimated from the whole sample; this is the bootstrap estimate of bias)
        unless ``Bootstrap(criterion=...)`` gave another one.
    bootstrap_rmse : numpy.ndarray or None
        Bootstrap: root mean squared error of the bootstrap samples about the criterion.
    method_options : CircleArc, NominalWeights, LevineObserved, LevineTrue or None
        The specification of a method that takes options, as passed to :func:`equate` (for the
        strings ``"circle_arc"`` and ``"nominal_weights"``, the object they are short for);
        ``None`` for the other methods.
    details : object or None
        What the method used after resolving its defaults from the data, in a class of its own
        for each method (:class:`~flexpyequate.TuckerDetails`,
        :class:`~flexpyequate.LevineObservedDetails`, :class:`~flexpyequate.LevineTrueDetails`,
        :class:`~flexpyequate.BraunHollandDetails`,
        :class:`~flexpyequate.FrequencyEstimationDetails`,
        :class:`~flexpyequate.ChainedEquipercentileDetails`,
        :class:`~flexpyequate.NominalWeightsDetails`, :class:`~flexpyequate.CircleArcDetails`):
        the synthetic weight, :math:`(\gamma_1, \gamma_2)`, the moments in the synthetic
        population, the kind of anchor, the anchor distributions, the numbers of items, the
        three points and the circle of a circle arc. ``None`` for the methods that resolve
        nothing (identity, mean, linear, equipercentile, chained linear).
    identity_weight : float or None
        Weight :math:`w_I` of the identity in the synthetic function
        :math:`(1 - w_I)\,e_Y(x) + w_I\,x`, if one was asked for. ``equated``, ``slope``,
        ``intercept`` and :meth:`transform` describe the averaged function.

    Notes
    -----
    ``synthetic_weight``, ``anchor``, ``gamma``, ``synthetic_moments`` and
    ``anchor_distributions`` were fields of the result in version 0.1. They are now fields of
    ``details``; reading them from the result still works, issues a ``DeprecationWarning``, and
    will be removed in version 0.3. The field ``standard_error`` of version 0.1, which held the
    name of the method and not the values, is ``standard_error_method``; the old name is
    deprecated in the same way.
    """

    method: EquatingMethod
    design: Design
    x: ScoreDistribution
    y: ScoreDistribution
    scores: FloatArray
    equated: FloatArray
    slope: float | None
    intercept: float | None
    ddof: int
    see: FloatArray | None = None
    standard_error_method: StandardError | None = None
    n_replications: int | None = None
    bootstrap_mean: FloatArray | None = None
    bootstrap_bias: FloatArray | None = None
    bootstrap_rmse: FloatArray | None = None
    identity_weight: float | None = None
    method_options: MethodOptions | None = None
    details: MethodDetails | None = None

    @property
    def standard_error(self) -> StandardError | None:
        """Deprecated: use ``standard_error_method`` (the values are in ``see``)."""
        warnings.warn(
            "EquatingResult.standard_error is deprecated and will be removed in flexpyequate "
            f"{_REMOVED_IN}; use result.standard_error_method for the name of the method (the "
            "standard errors themselves are in result.see).",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.standard_error_method

    @property
    def synthetic_weight(self) -> float | None:
        """Deprecated: use ``details.synthetic_weight``."""
        return _deprecated_field(self, "synthetic_weight")  # type: ignore[no-any-return]

    @property
    def anchor(self) -> Anchor | None:
        """Deprecated: use ``details.anchor``."""
        return _deprecated_field(self, "anchor")  # type: ignore[no-any-return]

    @property
    def gamma(self) -> tuple[float, float] | None:
        """Deprecated: use ``details.gamma``."""
        return _deprecated_field(self, "gamma")  # type: ignore[no-any-return]

    @property
    def synthetic_moments(self) -> pd.DataFrame | None:
        """Deprecated: use ``details.synthetic_moments``."""
        return _deprecated_field(self, "synthetic_moments")  # type: ignore[no-any-return]

    @property
    def anchor_distributions(self) -> tuple[ScoreDistribution, ScoreDistribution] | None:
        """Deprecated: use ``details.anchor_distributions``."""
        return _deprecated_field(self, "anchor_distributions")  # type: ignore[no-any-return]

    def transform(self, values: ArrayLike) -> FloatArray:
        r"""Equate arbitrary form-X scores (also between possible scores) to the form-Y scale.

        Parameters
        ----------
        values : array_like
            Form-X scores.

        Returns
        -------
        numpy.ndarray
            Form-Y equivalents, same shape as ``values``.

        Notes
        -----
        Scores outside the form-X score range are accepted.

        - Mean and linear equating and the linear methods with an anchor test (every result with
          a ``slope`` and an ``intercept``): the line is applied to any score, so it continues
          beyond the score range.
        - Equipercentile methods: a score more than half an increment below the lowest possible
          form-X score has percentile rank 0, and a score half an increment or more above the
          highest one has percentile rank 100. Wherever the rank is 0 or 100, which also happens
          inside the range below the lowest and above the highest observed form-X score, the
          equivalent is the mean of the upper and lower percentiles of form Y at that rank
          (Kolen & Brennan, 2014, ch. 2). This is the end of the form-Y range,
          :math:`y_1 - \delta_Y / 2` or :math:`y_K + \delta_Y / 2`, when form Y has observations
          at its lowest (highest) possible score; otherwise it is the middle of the stretch of
          form Y without observations, halfway between that end and
          :math:`y_{\min} - \delta_Y / 2` (or :math:`y_{\max} + \delta_Y / 2`), with
          :math:`y_{\min}` and :math:`y_{\max}` the lowest and highest observed scores. R
          ``equate`` returns the end of the form-Y range in both cases. Frequency estimation
          applies the same rule to the synthetic distributions, and chained equipercentile
          equating to each of its two links.
        - Circle-arc equating: scores below the low point follow the line from the lowest
          possible scores of the two forms to the low point, and scores above the high point the
          line from the high point to the highest possible scores.
        - With ``identity_weight`` the equivalent above is averaged with the score itself.
        """
        points = np.asarray(values, dtype=np.float64)
        if self.slope is not None and self.intercept is not None:
            return np.asarray(self.intercept + self.slope * points, dtype=np.float64)
        if isinstance(self.details, CircleArcDetails):
            equated = _arc_function(self.details, self.x, self.y)(points)
        elif isinstance(self.details, ChainedEquipercentileDetails):
            anchors = self.details.anchor_distributions
            equated = _chained_equipercentile(self.x, self.y, *anchors, points)
        else:
            equated = _equipercentile(self.x, self.y, points)
        return _with_identity(equated, points, self.identity_weight)

    @property
    def table(self) -> pd.DataFrame:
        """Conversion table: columns ``score`` (form X) and ``equated`` (form-Y equivalent).

        A column ``see`` (standard error of equating) follows when standard errors were computed.
        """
        table = pd.DataFrame({"score": self.scores, "equated": self.equated})
        if self.see is not None:
            table["see"] = self.see
        return table

    @property
    def moments(self) -> pd.DataFrame:
        """Moments of form X, form Y and the equated form-X scores.

        Returns
        -------
        pandas.DataFrame
            Rows ``x``, ``y`` and ``equated``; columns ``mean``, ``sd``, ``skewness`` and
            ``kurtosis`` (population forms). The ``equated`` row describes :math:`e_Y(X)`, which
            takes the value :math:`e_Y(x_j)` with the relative frequency of :math:`x_j`.
        """
        weights = self.x.probabilities
        mean = float(weights @ self.equated)
        centered = self.equated - mean
        variance = float(weights @ centered**2)
        rows = {
            "x": [self.x.mean, self.x.sd(), self.x.skewness, self.x.kurtosis],
            "y": [self.y.mean, self.y.sd(), self.y.skewness, self.y.kurtosis],
            "equated": [
                mean,
                float(np.sqrt(variance)),
                float(weights @ centered**3 / variance**1.5) if variance > 0 else float("nan"),
                float(weights @ centered**4 / variance**2) if variance > 0 else float("nan"),
            ],
        }
        return pd.DataFrame.from_dict(
            rows, orient="index", columns=["mean", "sd", "skewness", "kurtosis"]
        )

    def __repr__(self) -> str:
        """Return a one-line summary."""
        line = f"EquatingResult(method={self.method!r}, design={self.design!r}"
        if self.slope is not None and self.intercept is not None:
            line += f", slope={self.slope:.6f}, intercept={self.intercept:.6f}"
        return line + f", n_scores={self.scores.size})"


_REMOVED_IN = "0.3.0"


def _detail(result: EquatingResult, name: str) -> Any:
    """Return the field ``name`` of the details of ``result``, or ``None`` if it has none.

    For circle-arc equating the field is looked up in the details of the middle point.
    """
    details: object = result.details
    if isinstance(details, CircleArcDetails):
        details = details.midpoint_details
    return getattr(details, name, None)


def _deprecated_field(result: EquatingResult, name: str) -> Any:
    where = "details.midpoint_details" if result.method == "circle_arc" else "details"
    warnings.warn(
        f"EquatingResult.{name} is deprecated and will be removed in flexpyequate "
        f"{_REMOVED_IN}; use result.{where}.{name} (a method that has no such value has no "
        "such field).",
        DeprecationWarning,
        stacklevel=3,
    )
    return _detail(result, name)


def _with_identity(equated: FloatArray, scores: FloatArray, weight: float | None) -> FloatArray:
    r"""Synthetic function :math:`(1 - w_I)\,e_Y(x) + w_I\,x` (Kim, von Davier & Haberman, 2008)."""
    if weight is None:
        return equated
    return np.asarray((1.0 - weight) * equated + weight * scores, dtype=np.float64)


def _equipercentile(x: ScoreDistribution, y: ScoreDistribution, values: FloatArray) -> FloatArray:
    r"""Equipercentile equivalents :math:`e_Y(x) = Q^{-1}(P(x))`.

    Kolen & Brennan (2014), ch. 2.
    """
    rank = _percentile_rank_proportion(x.scores, x.cumulative, values)
    return _percentile_from_proportion(y.scores, y.cumulative, rank)


def _chained_equipercentile(
    x: ScoreDistribution,
    y: ScoreDistribution,
    anchor_1: ScoreDistribution,
    anchor_2: ScoreDistribution,
    values: FloatArray,
) -> FloatArray:
    r"""Chained equipercentile equivalents.

    .. math:: e_Y(x) = Q_2^{-1}\Bigl(H_2\bigl(H_1^{-1}(P_1(x))\bigr)\Bigr)

    X is equated to the anchor in population 1 and the anchor to Y in population 2, with the
    percentile-rank functions :math:`P_1` (X) and :math:`H_1` (anchor) of population 1 and
    :math:`H_2` (anchor) and :math:`Q_2` (Y) of population 2 (Kolen & Brennan, 2014, ch. 5).
    """
    on_anchor = _equipercentile(x, anchor_1, values)
    return _equipercentile(anchor_2, y, on_anchor)


def _weighted_moments(scores: FloatArray, probabilities: FloatArray) -> tuple[float, float]:
    mean = float(probabilities @ scores)
    return mean, float(np.sqrt(probabilities @ (scores - mean) ** 2))


def _synthetic_frame(mean_x: float, sd_x: float, mean_y: float, sd_y: float) -> pd.DataFrame:
    return pd.DataFrame({"mean": [mean_x, mean_y], "sd": [sd_x, sd_y]}, index=["x", "y"])


def _post_stratify(
    x: BivariateScoreDistribution, y: BivariateScoreDistribution, weight: float
) -> tuple[FloatArray, FloatArray]:
    """Synthetic score probabilities of X and Y, warning about anchor scores without data."""
    synthetic_x, synthetic_y, dropped = post_stratified_distributions(
        x.probabilities, y.probabilities, weight
    )
    if dropped > 0:
        warnings.warn(
            "Some anchor scores were observed in one population only; that part of the other "
            f"population (probability up to {dropped:.4g}) is left out of the synthetic "
            "distributions. Presmoothing the joint distributions avoids this.",
            SparseDataWarning,
            stacklevel=5,
        )
    return synthetic_x, synthetic_y


def _arc_function(
    details: CircleArcDetails, x: ScoreDistribution, y: ScoreDistribution
) -> CircleArcFunction:
    """Return the circle-arc equating function described by ``details`` on the scales of x, y."""
    return circle_arc(
        details.low_point,
        details.midpoint,
        details.high_point,
        details.arc,
        scale_low=(float(x.scores[0]), float(y.scores[0])),
        scale_high=(float(x.scores[-1]), float(y.scores[-1])),
    )


def _number_of_items(
    n_items: tuple[float, float, float] | None,
    x: ScoreDistribution,
    y: ScoreDistribution,
    anchor: ScoreDistribution,
) -> tuple[float, float, float]:
    """Numbers of items of X, Y and the anchor: as given, or the number of score steps."""
    if n_items is not None:
        return n_items
    steps = [float((form.scores[-1] - form.scores[0]) / form.increment) for form in (x, y, anchor)]
    return steps[0], steps[1], steps[2]


def _circle_arc_result(
    x: ScoreDistribution,
    y: ScoreDistribution,
    middle: tuple[float, float],
    design: Design,
    options: _Options,
    *,
    midpoint_method: MidpointMethod | None = None,
    midpoint_details: (
        NominalWeightsDetails | TuckerDetails | LevineObservedDetails | BraunHollandDetails | None
    ) = None,
) -> EquatingResult:
    """Circle-arc equating of the possible scores of X through the given middle point."""
    if midpoint_method is None and options.midpoint is not None:
        raise SpecificationError(
            "midpoint applies to circle-arc equating with an anchor test; for equivalent groups "
            "and a single group the middle point is the pair of means."
        )
    low = (
        (float(x.scores[0]), float(y.scores[0])) if options.low_point is None else options.low_point
    )
    high = (
        (float(x.scores[-1]), float(y.scores[-1]))
        if options.high_point is None
        else options.high_point
    )
    if not low[0] < high[0]:
        raise SpecificationError(
            f"low_point must lie below high_point on the form-X scale, got {low} and {high}."
        )
    function = circle_arc(
        low,
        middle,
        high,
        options.arc,
        scale_low=(float(x.scores[0]), float(y.scores[0])),
        scale_high=(float(x.scores[-1]), float(y.scores[-1])),
    )
    return EquatingResult(
        method="circle_arc",
        design=design,
        x=x,
        y=y,
        scores=x.scores,
        equated=_freeze(function(x.scores)),
        slope=None,
        intercept=None,
        ddof=options.ddof,
        method_options=options.spec,
        details=CircleArcDetails(
            arc=options.arc,
            midpoint_method=midpoint_method,
            low_point=low,
            midpoint=middle,
            high_point=high,
            center=function.center,
            radius=function.radius,
            midpoint_details=midpoint_details,
        ),
    )


def _equate_with_anchor(
    x: BivariateScoreDistribution,
    y: BivariateScoreDistribution,
    method: EquatingMethod,
    options: _Options,
) -> EquatingResult:
    """Equating for non-equivalent groups with an anchor test."""
    ddof, anchor = options.ddof, options.anchor
    # The anchor method that does the work: for a circle arc, the one giving the middle point.
    source: str = method
    if method == "circle_arc":
        if options.midpoint is None:
            raise SpecificationError(
                "Circle-arc equating with an anchor test needs midpoint, the method that equates "
                'the mean of form X: method=CircleArc(midpoint="chained_linear"), or one of '
                f"{', '.join(get_args(MidpointMethod))}, or a NominalWeights object."
            )
        source = str(options.midpoint)
    if x.y_scores.shape != y.y_scores.shape or not np.allclose(x.y_scores, y.y_scores):
        raise SpecificationError(
            "The anchor must be the same test in both populations: x and y need the same "
            "possible anchor scores (their second variable)."
        )
    if source not in _MEAN_ONLY:
        for name, joint in (("x", x), ("y", y)):
            if not (joint.x.variance() > 0 and joint.y.variance() > 0):
                raise SpecificationError(
                    f"The total and the anchor score of {name} must both have positive variance."
                )
    weight: float | None = None
    if source in _SYNTHETIC_METHODS:
        weight = (
            x.n / (x.n + y.n)
            if options.synthetic_weight is None
            else float(options.synthetic_weight)
        )
        if not 0.0 <= weight <= 1.0:
            raise SpecificationError(f"synthetic_weight must lie in [0, 1], got {weight}.")
    uses_levine = source in ("levine_observed", "levine_true")
    if uses_levine and anchor not in ("internal", "external"):
        name = {"levine_observed": "LevineObserved", "levine_true": "LevineTrue"}[source]
        raise SpecificationError(
            f"{'midpoint' if method == 'circle_arc' else 'method'}={source!r} needs anchor: "
            f'pass {name}(anchor="internal") (the anchor items count towards the total score) '
            f'or {name}(anchor="external").'
        )
    if method in ("nominal_weights", "circle_arc"):
        return _small_sample_with_anchor(x, y, method, source, weight, options)

    if method == "chained_equipercentile":
        anchors = (x.y, y.y)
        equated = _chained_equipercentile(x.x, y.x, *anchors, x.x_scores)
        return EquatingResult(
            method=method,
            design="nonequivalent_groups",
            x=x.x,
            y=y.x,
            scores=x.x_scores,
            equated=_freeze(equated),
            slope=None,
            intercept=None,
            ddof=ddof,
            details=ChainedEquipercentileDetails(anchors),
        )
    if method == "frequency_estimation":
        assert weight is not None
        synthetic_x, synthetic_y = _post_stratify(x, y, weight)
        total = x.n + y.n
        x_synthetic = ScoreDistribution(scores=x.x_scores, frequencies=synthetic_x * total)
        y_synthetic = ScoreDistribution(scores=y.x_scores, frequencies=synthetic_y * total)
        return EquatingResult(
            method=method,
            design="nonequivalent_groups",
            x=x_synthetic,
            y=y_synthetic,
            scores=x.x_scores,
            equated=_freeze(_equipercentile(x_synthetic, y_synthetic, x.x_scores)),
            slope=None,
            intercept=None,
            ddof=ddof,
            details=FrequencyEstimationDetails(
                weight,
                _synthetic_frame(
                    x_synthetic.mean, x_synthetic.sd(), y_synthetic.mean, y_synthetic.sd()
                ),
            ),
        )

    group_1 = GroupMoments.of(x, ddof)
    group_2 = GroupMoments.of(y, ddof)
    gamma: tuple[float, float] | None = None
    synthetic: pd.DataFrame | None = None
    assert anchor is None or anchor in ("internal", "external")

    if method == "chained_linear":
        slope, intercept = chained_linear_coefficients(group_1, group_2)
    elif method == "braun_holland":
        assert weight is not None
        synthetic_x, synthetic_y = _post_stratify(x, y, weight)
        mean_x, sd_x = _weighted_moments(x.x_scores, synthetic_x)
        mean_y, sd_y = _weighted_moments(y.x_scores, synthetic_y)
        slope = sd_y / sd_x
        intercept = mean_y - slope * mean_x
        synthetic = _synthetic_frame(mean_x, sd_x, mean_y, sd_y)
    else:
        if method == "tucker":
            gamma = (tucker_gamma(group_1), tucker_gamma(group_2))
        else:
            assert anchor is not None
            if not (group_1.covariance > 0 and group_2.covariance > 0):
                raise SpecificationError(
                    "Levine's methods need a positive covariance between total and anchor score "
                    "in both populations."
                )
            gamma = (levine_gamma(group_1, anchor), levine_gamma(group_2, anchor))
        if method == "levine_true":
            slope, intercept = levine_true_coefficients(group_1, group_2, *gamma)
        else:
            assert weight is not None
            moments = synthetic_moments(group_1, group_2, gamma[0], gamma[1], weight)
            slope = moments.sd_y / moments.sd_x
            intercept = moments.mean_y - slope * moments.mean_x
            synthetic = _synthetic_frame(moments.mean_x, moments.sd_x, moments.mean_y, moments.sd_y)

    details: MethodDetails | None = None
    if method == "tucker":
        assert weight is not None and gamma is not None
        details = TuckerDetails(weight, gamma, synthetic)
    elif method == "levine_observed":
        assert weight is not None and gamma is not None and anchor is not None
        details = LevineObservedDetails(anchor, weight, gamma, synthetic)
    elif method == "levine_true":
        assert gamma is not None and anchor is not None
        details = LevineTrueDetails(anchor, gamma)
    elif method == "braun_holland":
        assert weight is not None
        details = BraunHollandDetails(weight, synthetic)
    x_margin, y_margin = x.x, y.x
    return EquatingResult(
        method=method,
        design="nonequivalent_groups",
        x=x_margin,
        y=y_margin,
        scores=x_margin.scores,
        equated=_freeze(intercept + slope * x_margin.scores),
        slope=float(slope),
        intercept=float(intercept),
        ddof=ddof,
        method_options=options.spec,
        details=details,
    )


def _small_sample_with_anchor(
    x: BivariateScoreDistribution,
    y: BivariateScoreDistribution,
    method: EquatingMethod,
    source: str,
    weight: float | None,
    options: _Options,
) -> EquatingResult:
    r"""Nominal weights mean equating, or circle-arc equating with the middle point of ``source``.

    The middle point is :math:`(\mu_s(X), \mu_s(Y))` for the methods with a synthetic
    population and the chained equivalent of :math:`\mu_1(X)` otherwise (Albano, 2016).
    """
    group_1 = GroupMoments.of(x, options.ddof)
    group_2 = GroupMoments.of(y, options.ddof)
    gamma: tuple[float, float] | None = None
    items: tuple[float, float, float] | None = None
    if source in ("chained_mean", "chained_linear"):
        middle = chained_midpoint(group_1, group_2, linear=source == "chained_linear")
    elif source == "braun_holland":
        assert weight is not None
        synthetic_x, synthetic_y = _post_stratify(x, y, weight)
        middle = (float(synthetic_x @ x.x_scores), float(synthetic_y @ y.x_scores))
    else:
        assert weight is not None
        if source == "nominal_weights":
            items = _number_of_items(options.n_items, x.x, y.x, x.y)
            gamma = (items[0] / items[2], items[1] / items[2])
        elif source == "tucker":
            gamma = (tucker_gamma(group_1), tucker_gamma(group_2))
        else:
            assert options.anchor is not None
            if not (group_1.covariance > 0 and group_2.covariance > 0):
                raise SpecificationError(
                    "Levine's methods need a positive covariance between total and anchor score "
                    "in both populations."
                )
            gamma = (
                levine_gamma(group_1, options.anchor),
                levine_gamma(group_2, options.anchor),
            )
        middle = synthetic_means(group_1, group_2, gamma[0], gamma[1], weight)
    if method == "circle_arc":
        midpoint_details: (
            NominalWeightsDetails
            | TuckerDetails
            | LevineObservedDetails
            | BraunHollandDetails
            | None
        ) = None
        if source == "braun_holland":
            assert weight is not None
            midpoint_details = BraunHollandDetails(weight)
        elif gamma is not None:
            assert weight is not None
            if items is not None:
                midpoint_details = NominalWeightsDetails(*items, weight, gamma)
            elif source == "tucker":
                midpoint_details = TuckerDetails(weight, gamma)
            else:
                assert options.anchor is not None
                midpoint_details = LevineObservedDetails(options.anchor, weight, gamma)
        return _circle_arc_result(
            x.x,
            y.x,
            middle,
            "nonequivalent_groups",
            options,
            midpoint_method=cast(MidpointMethod, source),
            midpoint_details=midpoint_details,
        )
    assert items is not None and weight is not None and gamma is not None
    intercept = middle[1] - middle[0]
    return EquatingResult(
        method=method,
        design="nonequivalent_groups",
        x=x.x,
        y=y.x,
        scores=x.x_scores,
        equated=_freeze(intercept + x.x_scores),
        slope=1.0,
        intercept=float(intercept),
        ddof=options.ddof,
        method_options=options.spec,
        details=NominalWeightsDetails(
            *items,
            weight,
            gamma,
            _synthetic_frame(middle[0], float("nan"), middle[1], float("nan")),
        ),
    )


def equate(
    x: ScoreDistribution | BivariateScoreDistribution,
    y: ScoreDistribution | BivariateScoreDistribution | None = None,
    *,
    method: EquatingMethod | MethodOptions = "equipercentile",
    design: Design | None = None,
    ddof: int = 0,
    synthetic_weight: float | None = None,
    standard_error: StandardError | Bootstrap | None = None,
    identity_weight: float | None = None,
    anchor: Anchor | None = None,
    n_replications: int | None = None,
    rng: np.random.Generator | int | None = None,
) -> EquatingResult:
    r"""Equate form X to the scale of form Y from their score distributions.

    The data collection design follows from the input:

    - two ``ScoreDistribution`` objects: equivalent groups;
    - one ``BivariateScoreDistribution``: a single group, whose two margins are equated;
    - two ``BivariateScoreDistribution`` objects: non-equivalent groups with an anchor test. The
      first holds form X and the anchor in the population that took X, the second form Y and the
      anchor in the population that took Y; in both, the anchor is the second variable.

    **Equivalent groups and single group** (Kolen & Brennan, 2014, ch. 2), with :math:`\mu` and
    :math:`\sigma` the means and standard deviations, :math:`P` the percentile-rank function of X
    and :math:`Q^{-1}` the percentile function of Y:

    .. math::

        \text{identity:}\quad & e_Y(x) = x \\
        \text{mean:}\quad & e_Y(x) = x - \mu_X + \mu_Y \\
        \text{linear:}\quad & e_Y(x) = \frac{\sigma_Y}{\sigma_X}(x - \mu_X) + \mu_Y \\
        \text{equipercentile:}\quad & e_Y(x) = Q^{-1}\bigl(P(x)\bigr)

    The percentile rank treats each possible score as uniform on an interval one score increment
    wide (see :meth:`ScoreDistribution.percentile_rank` and
    :meth:`ScoreDistribution.percentile`).

    **Non-equivalent groups with an anchor test** (Kolen & Brennan, 2014, ch. 4). Population 1
    takes X and the anchor V, population 2 takes Y and V. ``"tucker"``, ``"levine_observed"`` and
    ``"braun_holland"`` equate linearly in the synthetic population
    :math:`T = w_1 P_1 + w_2 P_2`,

    .. math::

        l_Y(x) = \frac{\sigma_s(Y)}{\sigma_s(X)}\,[x - \mu_s(X)] + \mu_s(Y),

    with

    .. math::

        \mu_s(X) &= \mu_1(X) - w_2 \gamma_1 [\mu_1(V) - \mu_2(V)] \\
        \mu_s(Y) &= \mu_2(Y) + w_1 \gamma_2 [\mu_1(V) - \mu_2(V)] \\
        \sigma_s^2(X) &= \sigma_1^2(X) - w_2 \gamma_1^2 [\sigma_1^2(V) - \sigma_2^2(V)]
                         + w_1 w_2 \gamma_1^2 [\mu_1(V) - \mu_2(V)]^2 \\
        \sigma_s^2(Y) &= \sigma_2^2(Y) + w_1 \gamma_2^2 [\sigma_1^2(V) - \sigma_2^2(V)]
                         + w_1 w_2 \gamma_2^2 [\mu_1(V) - \mu_2(V)]^2

    for the Tucker and Levine observed-score methods, where

    .. math::

        \text{Tucker:}\quad & \gamma_1 = \frac{\sigma_1(X, V)}{\sigma_1^2(V)} \\
        \text{Levine, internal anchor:}\quad & \gamma_1 = \frac{\sigma_1^2(X)}{\sigma_1(X, V)} \\
        \text{Levine, external anchor:}\quad &
            \gamma_1 = \frac{\sigma_1^2(X) + \sigma_1(X, V)}{\sigma_1^2(V) + \sigma_1(X, V)}

    and :math:`\gamma_2` likewise from Y and V in population 2. The Braun-Holland method takes
    the synthetic means and standard deviations from the frequency-estimation distributions
    :math:`f_s(x) = w_1 f_1(x) + w_2 \sum_v f_1(x \mid v) h_2(v)` and
    :math:`g_s(y) = w_1 \sum_v g_2(y \mid v) h_1(v) + w_2 g_2(y)`. Two methods do not use a
    synthetic population:

    .. math::

        \text{Levine true score:}\quad & l_Y(x) = \frac{\gamma_2}{\gamma_1}[x - \mu_1(X)]
            + \mu_2(Y) + \gamma_2 [\mu_1(V) - \mu_2(V)] \\
        \text{chained linear:}\quad & l_Y(x) = \mu_2(Y) + \frac{\sigma_2(Y)}{\sigma_2(V)}
            \Bigl[\mu_1(V) + \frac{\sigma_1(V)}{\sigma_1(X)}(x - \mu_1(X)) - \mu_2(V)\Bigr]

    The equipercentile methods for this design (Kolen & Brennan, 2014, ch. 5) are
    ``"frequency_estimation"``, :math:`e_Y(x) = Q_s^{-1}(P_s(x))` with the percentile-rank
    functions of the synthetic distributions :math:`f_s` and :math:`g_s` above, and
    ``"chained_equipercentile"``,
    :math:`e_Y(x) = Q_2^{-1}\bigl(H_2(H_1^{-1}(P_1(x)))\bigr)`: X is equated to the anchor in
    population 1 (:math:`P_1`, :math:`H_1`) and the anchor to Y in population 2 (:math:`H_2`,
    :math:`Q_2`). Pass presmoothed joint distributions (:func:`presmooth`) to smooth either.

    **Small samples.** The formulas are those of Babcock, Albano & Raymond (2012, eqs. 11-15)
    and Livingston & Kim (2009, pp. 334-336), as also written out by Albano (2016).

    ``"nominal_weights"`` (non-equivalent groups; Babcock, Albano & Raymond, 2012) is mean
    equating in the synthetic population, :math:`e_Y(x) = x - \mu_s(X) + \mu_s(Y)`, with the
    Tucker :math:`\gamma` replaced by ratios of the numbers of items,

    .. math:: \gamma_1 = \frac{K_X}{K_V}, \qquad \gamma_2 = \frac{K_Y}{K_V} .

    ``"circle_arc"`` (every design; Livingston & Kim, 2009) draws an arc of a circle through a
    low point :math:`(x_L, y_L)`, a high point :math:`(x_H, y_H)` and a middle point
    :math:`(x_M, y_M)`. With :math:`\ell(x) = y_L + \frac{y_H - y_L}{x_H - x_L}(x - x_L)` the
    line through the end points, the symmetric arc (the name is that of Kim & Livingston, 2010)
    is the circle through the three points,

    .. math:: e_Y(x) = y_c \pm \sqrt{r^2 - (x - x_c)^2},

    and the simplified arc adds to :math:`\ell` the circle through :math:`(x_L, 0)`,
    :math:`(x_M, y_M^*)` and :math:`(x_H, 0)`, where :math:`y_M^* = y_M - \ell(x_M)`:

    .. math::

        e_Y(x) = \ell(x) + y_c^* \pm \sqrt{r^{*2} - (x - x_c^*)^2}, \qquad
        x_c^* = \frac{x_L + x_H}{2},

    .. math::

        y_c^* = \frac{x_L^2 (x_H - x_M) - (x_M^2 + y_M^{*2})(x_H - x_L) + x_H^2 (x_M - x_L)}
                     {2\,y_M^* (x_L - x_H)}, \qquad
        r^* = \sqrt{(x_c^* - x_L)^2 + y_c^{*2}} .

    The sign is that of :math:`y_M - \ell(x_M)`; if the middle point lies on :math:`\ell`, the
    result is :math:`\ell`. The end points default to the lowest and highest possible scores.
    The middle point is :math:`(\mu_X, \mu_Y)` for equivalent groups and a single group. With an
    anchor test, ``CircleArc(midpoint=...)`` names the method that supplies it:
    :math:`(\mu_s(X), \mu_s(Y))` for ``"nominal_weights"``, ``"tucker"``,
    ``"levine_observed"`` and ``"braun_holland"``;
    :math:`(\mu_1(X),\ \mu_2(Y) + \mu_1(V) - \mu_2(V))` for ``"chained_mean"``; and
    :math:`(\mu_1(X),\ \mu_2(Y) + \frac{\sigma_2(Y)}{\sigma_2(V)}[\mu_1(V) - \mu_2(V)])` for
    ``"chained_linear"``.

    ``identity_weight`` :math:`w_I` averages the equating function of any method with the
    identity (the synthetic function of Kim, von Davier & Haberman, 2008):

    .. math:: e_Y^{syn}(x) = (1 - w_I)\,e_Y(x) + w_I\,x .

    **Standard errors of equating** (``standard_error``; Kolen & Brennan, 2014, ch. 7).

    ``"analytic"`` is the delta method without a distributional assumption. The linear methods
    are functions :math:`e_Y(x) = c(\theta) + b(\theta)x` of the means, variances and covariances
    :math:`\theta` of the samples, and

    .. math::

        \mathrm{SE}[\hat e_Y(x)]^2 = g(x)^\top \Omega\, g(x), \qquad
        g(x) = \nabla c + x \nabla b, \qquad \Omega = \operatorname{Cov}(\hat\theta),

    where :math:`N\operatorname{Cov}(\bar A, \bar B) = \sigma_{AB}`,
    :math:`N\operatorname{Cov}(\bar A, s_{BC}) = \mu_{ABC}` and
    :math:`N\operatorname{Cov}(s_{AB}, s_{CD}) = \mu_{ABCD} - \sigma_{AB}\sigma_{CD}` with the
    central moments :math:`\mu` of the observed distributions (Kolen, 1985; Zu & Yuan, 2012).
    For linear equating of equivalent groups this is the formula of Braun & Holland (1982),

    .. math::

        \mathrm{SE}^2 = \sigma_Y^2 \Bigl\{ \frac{1}{N_X} + \frac{1}{N_Y}
        + \Bigl[\frac{\mathrm{sk}(X)}{N_X} + \frac{\mathrm{sk}(Y)}{N_Y}\Bigr] z
        + \Bigl[\frac{\mathrm{ku}(X) - 1}{4 N_X} + \frac{\mathrm{ku}(Y) - 1}{4 N_Y}\Bigr] z^2
        \Bigr\}, \qquad z = \frac{x - \mu_X}{\sigma_X} .

    The Braun-Holland method is differentiated with respect to the cell probabilities of the two
    joint distributions instead. For equipercentile equating of equivalent groups the formula of
    Lord (1982) is used: with :math:`p = P(x)`, :math:`y^*_U = \min\{y_k : G(y_k) > p\}`,
    :math:`G_0 = G(y^*_U - \delta_Y)` and :math:`g = G(y^*_U) - G_0`,

    .. math::

        \mathrm{SE}^2 = \frac{\delta_Y^2}{g^2} \Bigl\{ \frac{p(1 - p)}{N_X}
        + \frac{1}{N_Y}\Bigl[G_0 - p^2 + \frac{(p - G_0)^2}{g}\Bigr] \Bigr\} .

    Nominal weights mean equating is linear in the sample means, with the constant
    :math:`c = w_2\gamma_1 + w_1\gamma_2`, so its variance is exact and the same at every score:

    .. math::

        \mathrm{SE}^2 = \frac{\sigma_1^2(X) - 2c\,\sigma_1(X, V) + c^2\sigma_1^2(V)}{N_1}
        + \frac{\sigma_2^2(Y) - 2c\,\sigma_2(Y, V) + c^2\sigma_2^2(V)}{N_2} .

    A circle arc depends on the data through its middle point only, so
    :math:`\mathrm{SE}^2 = g(x)^\top \operatorname{Cov}(\hat x_M, \hat y_M)\, g(x)` with
    :math:`g(x) = (\partial e_Y(x)/\partial x_M, \partial e_Y(x)/\partial y_M)`; it is zero at
    the end points, which are fixed. With ``identity_weight`` the standard error of every method
    is multiplied by :math:`1 - w_I`, because the identity is not estimated. R ``equate`` has no
    standard errors for these three; they are derived by the delta method and checked against
    closed forms, an independent numerical delta method and simulation.

    ``"analytic_normal"`` replaces :math:`\Omega` by its value under (bivariate) normality: third
    moments zero and :math:`\mu_{ABCD} - \sigma_{AB}\sigma_{CD} = \sigma_{AC}\sigma_{BD} +
    \sigma_{AD}\sigma_{BC}`. It exists for the methods that depend on moments only.

    ``"bootstrap"`` resamples :math:`N` examinees with replacement from each sample
    (multinomial counts with the observed relative frequencies; the cells of a joint
    distribution, so that the dependence between its two scores is kept), equates each of the
    ``n_replications`` samples and takes the standard deviation (divisor :math:`B - 1`) of the
    equated scores. It works for every method.

    ===================================== ============ =================== =============
    Method (design)                       ``analytic`` ``analytic_normal`` ``bootstrap``
    ===================================== ============ =================== =============
    identity                              0            0                   0
    mean, linear (equivalent groups)      yes          yes                 yes
    mean, linear (single group)           yes          yes                 yes
    equipercentile (equivalent groups)    yes (Lord)   no                  yes
    equipercentile (single group)         no           no                  yes
    tucker, levine_observed, levine_true  yes          yes                 yes
    chained_linear                        yes          yes                 yes
    braun_holland                         yes          no                  yes
    frequency_estimation                  no           no                  yes
    chained_equipercentile                no           no                  yes
    nominal_weights                       yes          yes                 yes
    circle_arc                            yes          yes (a)             yes
    any method with ``identity_weight``   (b)          (b)                 yes
    ===================================== ============ =================== =============

    All of them treat the frequencies as observed. For a presmoothed distribution the analytic
    standard errors and the bootstrap ignore that a model was fitted (the bootstrap then draws
    from the smoothed distribution without refitting it), and the total frequency is taken as
    the sample size.

    (a) Not with ``midpoint="braun_holland"``. (b) Available whenever the method has one.

    Parameters
    ----------
    x : ScoreDistribution or BivariateScoreDistribution
        Distribution of form X (equivalent groups); the joint distribution of forms X and Y taken
        by the same examinees (single group); or the joint distribution of form X and the anchor
        (non-equivalent groups).
    y : ScoreDistribution or BivariateScoreDistribution, optional
        Distribution of form Y from an independent, equivalent group, or the joint distribution
        of form Y and the anchor in the other population. Omit it for a single group.
    method : str or CircleArc or NominalWeights, default "equipercentile"
        ``"identity"``, ``"mean"``, ``"linear"`` or ``"equipercentile"`` for equivalent groups
        and a single group; ``"tucker"``, ``"levine_observed"``, ``"levine_true"``,
        ``"braun_holland"``, ``"chained_linear"``, ``"frequency_estimation"``,
        ``"chained_equipercentile"`` or ``"nominal_weights"`` for non-equivalent groups;
        ``"circle_arc"`` for every design. The methods that take options are specified by an
        object: :class:`~flexpyequate.CircleArc` (``arc``, ``midpoint``, ``low_point``,
        ``high_point``), :class:`~flexpyequate.NominalWeights` (``n_items_x``, ``n_items_y``,
        ``n_items_anchor``), :class:`~flexpyequate.LevineObserved` and
        :class:`~flexpyequate.LevineTrue` (``anchor``). The strings ``"circle_arc"`` and
        ``"nominal_weights"`` are short for ``CircleArc()`` and ``NominalWeights()``; the Levine
        methods need the kind of anchor and have no short form.
    design : {"equivalent_groups", "single_group", "nonequivalent_groups"}, optional
        The data collection design. It follows from the inputs (see above), so it need not be
        given; if it is, it must agree with them.
    ddof : int, default 0
        Delta degrees of freedom of the variances and covariances in the linear methods: 0
        (population form, as in Kolen & Brennan) or 1 (sample form, as R ``equate``). The
        Braun-Holland method always uses the moments of the synthetic distributions.
    synthetic_weight : float, optional
        Weight :math:`w_1` of the population that took form X, between 0 and 1, for the Tucker,
        Levine observed-score, Braun-Holland, frequency-estimation and nominal weights methods
        (also as the ``midpoint`` of a circle arc). By default the weights are proportional to
        the sample sizes, :math:`w_1 = N_1 / (N_1 + N_2)`. Other methods ignore it.
    standard_error : {"analytic", "analytic_normal"} or Bootstrap, optional
        Compute standard errors of equating at the possible scores of form X (see above):
        ``"analytic"``, ``"analytic_normal"``, or a :class:`~flexpyequate.Bootstrap` object with
        the random number generator and the number of replications. By default none are
        computed. The variances and covariances plugged into the analytic formulas follow
        ``ddof``; third and fourth moments always divide by :math:`N` (``ddof=1`` reproduces R
        ``equate``'s standard error of linear equating for equivalent groups).
    identity_weight : float, optional
        Weight :math:`w_I` of the identity, between 0 and 1. The equating function of ``method``
        is averaged with :math:`e(x) = x`; meaningful when the two forms have the same score
        scale. By default no averaging. This is the weight of the identity: in the notation of
        Babcock, Albano & Raymond (2012, eq. 10), :math:`\mathrm{Syn} = w\,e + (1 - w)\,
        \mathrm{ID}`, it is :math:`1 - w`.
    anchor : {"internal", "external"}, optional
        Deprecated since version 0.2, removed in 0.3: pass
        ``method=LevineObserved(anchor=...)`` or ``method=LevineTrue(anchor=...)``.
    n_replications : int, optional
        Deprecated since version 0.2, removed in 0.3: pass
        ``standard_error=Bootstrap(rng=..., n_replications=...)``.
    rng : numpy.random.Generator or int, optional
        Deprecated since version 0.2, removed in 0.3, together with the string
        ``standard_error="bootstrap"``: pass ``standard_error=Bootstrap(rng=...)``.

    Returns
    -------
    EquatingResult
        The conversion table and, for the linear methods, slope and intercept; with
        ``standard_error``, also ``see``. ``details`` holds what the method resolved from the
        data (the synthetic weight, :math:`\gamma`, the three points of a circle arc, ...).

    Raises
    ------
    SpecificationError
        If the inputs do not match a supported design or the ``design`` that was given, the
        method does not belong to the design, a required argument is missing, a deprecated
        argument is given together with the object that replaces it, a variance or
        covariance the method divides by is not positive, the requested analytic standard error
        does not exist for the method, the middle point of a circle arc does not lie between
        its end points, or the symmetric arc is not a function of the form-X score.

    Warns
    -----
    DeprecationWarning
        ``anchor``, ``n_replications``, ``rng`` or ``standard_error="bootstrap"`` is used.
    SparseDataWarning
        Braun-Holland and frequency-estimation methods: an anchor score was observed in one
        population only. Bootstrap: some bootstrap samples could not be equated and were left
        out.

    References
    ----------
    Albano, A. D. (2016). equate: An R package for observed-score linking and equating. *Journal
    of Statistical Software, 74*(8).

    Babcock, B., Albano, A., & Raymond, M. (2012). Nominal weights mean equating: A method for
    very small samples. *Educational and Psychological Measurement, 72*, 608-628.

    Braun, H. I., & Holland, P. W. (1982). Observed-score test equating: A mathematical analysis
    of some ETS equating procedures. In P. W. Holland & D. B. Rubin (Eds.), *Test equating*
    (pp. 9-49). Academic Press.

    Kim, S., von Davier, A. A., & Haberman, S. (2008). Small-sample equating using a synthetic
    linking function. *Journal of Educational Measurement, 45*, 325-342.

    Kim, S., & Livingston, S. A. (2010). Comparisons among small sample equating methods in a
    common-item design. *Journal of Educational Measurement, 47*, 286-298.

    Kolen, M. J. (1985). Standard errors of Tucker equating. *Applied Psychological Measurement,
    9*, 209-223.

    Kolen, M. J., & Brennan, R. L. (2014). *Test equating, scaling, and linking* (3rd ed.).
    Springer.

    Livingston, S. A., & Kim, S. (2009). The circle-arc method for equating in small samples.
    *Journal of Educational Measurement, 46*, 330-343.

    Lord, F. M. (1982). The standard error of equipercentile equating. *Journal of Educational
    Statistics, 7*, 165-174.

    Zu, J., & Yuan, K.-H. (2012). Standard error of linear observed-score equating for the NEAT
    design with nonnormally distributed data. *Journal of Educational Measurement, 49*, 190-213.

    Examples
    --------
    >>> import flexpyequate as fe
    >>> x = fe.ScoreDistribution.from_frequencies(scores=range(5), frequencies=[4, 6, 6, 3, 1])
    >>> y = fe.ScoreDistribution.from_frequencies(scores=range(5), frequencies=[2, 4, 6, 4, 4])
    >>> round(fe.equate(x, y, method="mean").intercept, 2)
    0.65
    """
    if design is not None:
        _check_design(design, x, y)
    if anchor is not None:
        levine_object = isinstance(method, (LevineObserved, LevineTrue)) or (
            isinstance(method, CircleArc) and isinstance(method.midpoint, LevineObserved)
        )
        if levine_object:
            raise SpecificationError(
                "anchor was given both to equate() and in the method object; drop the "
                "deprecated argument anchor of equate()."
            )
        warnings.warn(
            f"The argument anchor of equate() is deprecated and will be removed in flexpyequate "
            f'{_REMOVED_IN}; pass method=LevineObserved(anchor="internal") or '
            'method=LevineTrue(anchor="internal") (as the middle point of a circle arc, '
            "CircleArc(midpoint=LevineObserved(anchor=...))).",
            DeprecationWarning,
            stacklevel=2,
        )
    old_bootstrap = [
        name
        for name, value in (("n_replications", n_replications), ("rng", rng))
        if value is not None
    ]
    if isinstance(standard_error, Bootstrap):
        if old_bootstrap:
            raise SpecificationError(
                f"{' and '.join(old_bootstrap)} was given both to equate() and in the Bootstrap "
                "object; drop the deprecated arguments n_replications and rng of equate()."
            )
    elif old_bootstrap or standard_error == "bootstrap":
        warnings.warn(
            'standard_error="bootstrap" and the arguments n_replications and rng of equate() '
            f"are deprecated and will be removed in flexpyequate {_REMOVED_IN}; pass "
            "standard_error=Bootstrap(rng=..., n_replications=...).",
            DeprecationWarning,
            stacklevel=2,
        )
    method, options = _method_and_options(
        method,
        _Options(
            ddof=ddof,
            synthetic_weight=synthetic_weight,
            anchor=anchor,
            identity_weight=identity_weight,
        ),
    )
    point = _equate_point(x, y, method, options)
    if standard_error is None:
        return point
    if isinstance(standard_error, Bootstrap):
        generator, replications = standard_error._generator(), standard_error.n_replications
        kind: StandardError = "bootstrap"
    elif isinstance(standard_error, str) and standard_error in get_args(StandardError):
        kind = standard_error
    else:
        raise SpecificationError(
            f'Unknown standard_error {standard_error!r}; choose "analytic", '
            '"analytic_normal", a Bootstrap object, or None.'
        )
    if kind == "bootstrap":
        if not isinstance(standard_error, Bootstrap):
            generator = _as_generator(rng)
            replications = 1000 if n_replications is None else n_replications
            _check_replications(replications)
        criterion = point.equated
        if isinstance(standard_error, Bootstrap) and standard_error.criterion is not None:
            criterion = np.asarray(standard_error.criterion, dtype=np.float64)
            if criterion.shape != point.scores.shape:
                raise SpecificationError(
                    f"The criterion of the bootstrap has {criterion.size} values, but form X "
                    f"has {point.scores.size} possible scores."
                )
        (replicates,) = _bootstrap_replicates(
            x, y, [(point, method, options)], int(replications), generator
        )
        see, mean, bias, rmse = _bootstrap_summary(replicates, criterion)
        return replace(
            point,
            see=_freeze(see),
            standard_error_method=kind,
            n_replications=int(replicates.shape[0]),
            bootstrap_mean=_freeze(mean),
            bootstrap_bias=_freeze(bias),
            bootstrap_rmse=_freeze(rmse),
        )
    see = _analytic_see(x, y, point, method, ddof, options.anchor, normal=kind == "analytic_normal")
    return replace(point, see=_freeze(see), standard_error_method=kind)


def standard_error_of_difference(
    x: ScoreDistribution | BivariateScoreDistribution,
    y: ScoreDistribution | BivariateScoreDistribution | None = None,
    *,
    methods: tuple[
        EquatingMethod | MethodOptions,
        EquatingMethod | MethodOptions,
    ],
    standard_error: Literal["analytic", "analytic_normal"] | Bootstrap = "analytic",
    design: Design | None = None,
    ddof: int = 0,
    synthetic_weight: float | None = None,
) -> pd.DataFrame:
    r"""Compute the standard error of the difference between two methods on the same data.

    For two equating functions :math:`e_1` and :math:`e_2` estimated from the same samples, the
    standard error of equating difference (SEED; von Davier, Holland & Thayer, 2004, ch. 5,
    who define it for kernel equating) is

    .. math::

        \mathrm{SEED}(x) = \sqrt{\operatorname{Var}\bigl[\hat e_1(x) - \hat e_2(x)\bigr]}
        = \sqrt{\operatorname{Var}[\hat e_1(x)] + \operatorname{Var}[\hat e_2(x)]
        - 2 \operatorname{Cov}[\hat e_1(x), \hat e_2(x)]} .

    The two estimates are dependent, so it cannot be obtained from the two standard errors of
    equating. For the methods of :func:`equate` it is computed in one of two ways.

    ``"analytic"`` and ``"analytic_normal"``: the delta method on the difference. Both methods
    must be functions of the means, variances and covariances :math:`\theta` of the samples,
    :math:`\hat e_k(x) = e_k(x; \hat\theta)`. With :math:`g_k(x) = \partial e_k(x) / \partial
    \theta` and :math:`\Omega = \operatorname{Cov}(\hat\theta)` as for the standard errors of
    :func:`equate`,

    .. math::

        \mathrm{SEED}(x)^2 = [g_1(x) - g_2(x)]^\top\, \Omega\, [g_1(x) - g_2(x)] .

    These are the identity, mean, linear, Tucker, Levine, chained linear and nominal weights
    methods and circle-arc equating (not with the Braun-Holland middle point).

    ``"analytic"`` with equipercentile equating of equivalent groups (Moses & Zhang, 2011):
    both functions are written in terms of the score probabilities :math:`r_j` of form X and
    :math:`s_k` of form Y, whose covariance matrix is that of two independent multinomial
    samples, :math:`\Sigma_r = (D_r - r r^\top)/N_X` and :math:`\Sigma_s = (D_s - s s^\top)/N_Y`.
    With :math:`p = P(x_{j^*})`, :math:`y_u` the score of form Y in whose interval
    :math:`e_Y(x_{j^*})` lies (:math:`y_u = \min\{y_k : G(y_k) > p\}`) and :math:`\delta_Y`
    the increment of the form-Y scores,

    .. math::

        \frac{\partial e_Y(x_{j^*})}{\partial r_j} = \frac{\delta_Y}{s_u}
        \Bigl[1\{j < j^*\} + \tfrac12\, 1\{j = j^*\}\Bigr], \qquad
        \frac{\partial e_Y(x_{j^*})}{\partial s_k} = -\frac{\delta_Y}{s_u}
        \Bigl[1\{k < u\} + \frac{p - G(y_{u-1})}{s_u}\, 1\{k = u\}\Bigr]

    (zero where :math:`p` is 0 or 1). With these derivatives the variance of
    :math:`\hat e_Y(x_{j^*})` has :math:`[F(x_{j^*-1}) + r_{j^*}/4 - p^2]/N_X` where the
    formula of Lord (1982), which :func:`equate` uses for the standard error of equating, has
    :math:`p(1 - p)/N_X`; the term of form Y is the same. So the SEED of equipercentile
    equating against the identity is a little smaller than that standard error. A method
    that is a function of the moments has the derivatives
    :math:`\partial \mu_X / \partial r_j = x_j` and :math:`\partial \sigma_X^2 / \partial r_j
    = (x_j - \mu_X)^2` by the chain rule. The pair can be equipercentile equating with the
    identity, mean or linear method or circle-arc equating.

    A :class:`~flexpyequate.Bootstrap` object: every bootstrap sample is equated with both
    methods, and the SEED is the standard deviation (divisor :math:`B - 1`) of the differences
    :math:`\hat e_{1,b}(x) - \hat e_{2,b}(x)`. It works for every pair of methods.

    Parameters
    ----------
    x, y : ScoreDistribution or BivariateScoreDistribution
        The data, as for :func:`equate`.
    methods : tuple
        The two methods, each a string or a method object as ``method`` of :func:`equate`.
    standard_error : {"analytic", "analytic_normal"} or Bootstrap, default "analytic"
        How the SEED is computed (see above).
    design : {"equivalent_groups", "single_group", "nonequivalent_groups"}, optional
        The data collection design, as for :func:`equate`.
    ddof : int, default 0
        Delta degrees of freedom of the variances and covariances, for both methods.
    synthetic_weight : float, optional
        Weight of the population that took form X, for both methods (those that use one).

    Returns
    -------
    pandas.DataFrame
        One row per possible score of form X: ``score``, ``difference`` (the first method minus
        the second) and ``seed``.

    Raises
    ------
    SpecificationError
        If ``methods`` is not a pair, a method cannot be used with the data, or the analytic
        SEED is asked for a method that is not a function of the moments.

    Notes
    -----
    Moses & Zhang (2011) give the SEED as the delta method on the difference with one common
    covariance matrix, and work it out for equivalent groups (linear against equipercentile
    equating). For the other designs and methods the same delta method is applied here with
    the gradients and covariance matrices of the standard errors of :func:`equate`; these cases
    are not in a publication and are checked against a numerical delta method on the cell
    probabilities, against simulation and against the bootstrap.

    References
    ----------
    Moses, T., & Zhang, W. (2011). Standard errors of equating differences: Prior developments,
    extensions, and simulations. *Journal of Educational and Behavioral Statistics, 36*(6),
    779-803.

    von Davier, A. A., Holland, P. W., & Thayer, D. T. (2004). *The kernel method of test
    equating*. Springer.

    Examples
    --------
    >>> import flexpyequate as fe
    >>> x = fe.ScoreDistribution.from_frequencies(scores=range(5), frequencies=[2, 6, 9, 5, 2])
    >>> y = fe.ScoreDistribution.from_frequencies(scores=range(5), frequencies=[1, 4, 9, 7, 3])
    >>> fe.standard_error_of_difference(x, y, methods=("linear", "mean")).round(3)
       score  difference   seed
    0    0.0       0.074  0.335
    1    1.0       0.036  0.164
    2    2.0      -0.002  0.011
    3    3.0      -0.039  0.178
    4    4.0      -0.077  0.349
    """
    if isinstance(methods, str) or len(methods) != 2:
        raise SpecificationError(f"methods must be a pair of equating methods, got {methods!r}.")
    if design is not None:
        _check_design(design, x, y)
    specifications = []
    for specification in methods:
        method, options = _method_and_options(
            specification, _Options(ddof=ddof, synthetic_weight=synthetic_weight)
        )
        specifications.append((_equate_point(x, y, method, options), method, options))
    first, second = specifications[0][0], specifications[1][0]
    if isinstance(standard_error, Bootstrap):
        replicates = _bootstrap_replicates(
            x, y, specifications, standard_error.n_replications, standard_error._generator()
        )
        seed = np.std(replicates[0] - replicates[1], axis=0, ddof=1)
    elif isinstance(standard_error, str) and standard_error in ("analytic", "analytic_normal"):
        normal = standard_error == "analytic_normal"
        moment_gradients = [
            _moment_gradient(x, y, point, method, ddof) for point, method, _ in specifications
        ]
        if moment_gradients[0] is not None and moment_gradients[1] is not None:
            seed = gradient_se(
                moment_gradients[0] - moment_gradients[1],
                _moment_omega(x, y, first, ddof, normal),
            )
        else:
            cell_gradients = [
                _cell_gradient(point, method, gradient, ddof, normal=normal)
                for (point, method, _), gradient in zip(
                    specifications, moment_gradients, strict=True
                )
            ]
            for (_, method, _), gradient in zip(specifications, cell_gradients, strict=True):
                if gradient is None:
                    raise SpecificationError(
                        f'standard_error="{standard_error}" is not available for the '
                        f"difference with method={method!r} in this design. Use the bootstrap, "
                        "standard_error=Bootstrap(rng=...)."
                    )
            assert cell_gradients[0] is not None and cell_gradients[1] is not None
            seed = gradient_se(cell_gradients[0] - cell_gradients[1], _cell_omega(first))
    else:
        raise SpecificationError(
            f'Unknown standard_error {standard_error!r}; choose "analytic", '
            '"analytic_normal" or a Bootstrap object.'
        )
    return pd.DataFrame(
        {
            "score": first.scores,
            "difference": first.equated - second.equated,
            "seed": np.asarray(seed, dtype=np.float64),
        }
    )


_N_MOMENTS = {"equivalent_groups": 4, "single_group": 5, "nonequivalent_groups": 10}


def _moment_gradient(
    x: ScoreDistribution | BivariateScoreDistribution,
    y: ScoreDistribution | BivariateScoreDistribution | None,
    point: EquatingResult,
    method: EquatingMethod,
    ddof: int,
) -> FloatArray | None:
    r"""Gradient of the equated scores with respect to the moments of the samples.

    Rows: possible scores of form X. Columns: :math:`(\mu_X, \sigma_X^2, \mu_Y, \sigma_Y^2)`
    for equivalent groups, :math:`(\mu_X, \mu_Y, \sigma_X^2, \sigma_{XY}, \sigma_Y^2)` for a
    single group, and the ten moments of :func:`anchor_linear_gradients` for an anchor test,
    so that the methods of one design share :func:`_moment_omega`. ``None`` for a method that
    is not a function of these moments.
    """
    scores = point.scores
    design = point.design
    zero = np.zeros((scores.size, _N_MOMENTS[design]))
    if method == "identity":
        return zero
    if method in ("nominal_weights", "circle_arc"):
        midpoint_method: str | None = "nominal_weights"
        if isinstance(point.details, CircleArcDetails):
            point_gradient = _arc_function(point.details, point.x, point.y).midpoint_gradient(
                scores
            )
            midpoint_method = point.details.midpoint_method
        else:
            point_gradient = np.tile([-1.0, 1.0], (scores.size, 1))
        if design != "nonequivalent_groups":
            # The middle point is the pair of means: positions of mu_X and mu_Y.
            mean_x, mean_y = (0, 2) if design == "equivalent_groups" else (0, 1)
            zero[:, mean_x] = point_gradient[:, 0]
            zero[:, mean_y] = point_gradient[:, 1]
            return zero
        if midpoint_method == "braun_holland":
            return None
        assert isinstance(x, BivariateScoreDistribution)
        assert isinstance(y, BivariateScoreDistribution)
        d_x, d_y = middle_point_gradients(
            cast(MiddlePoint, midpoint_method),
            GroupMoments.of(x, ddof),
            GroupMoments.of(y, ddof),
            _detail(point, "synthetic_weight"),
            _detail(point, "anchor"),
            _detail(point, "gamma") if midpoint_method == "nominal_weights" else None,
        )
        return np.asarray(
            point_gradient[:, :1] * d_x[None, :] + point_gradient[:, 1:] * d_y[None, :],
            dtype=np.float64,
        )
    if design == "nonequivalent_groups":
        if method not in ("tucker", "levine_observed", "levine_true", "chained_linear"):
            return None
        assert isinstance(x, BivariateScoreDistribution)
        assert isinstance(y, BivariateScoreDistribution)
        slope_gradient, intercept_gradient = anchor_linear_gradients(
            method,
            GroupMoments.of(x, ddof),
            GroupMoments.of(y, ddof),
            _detail(point, "synthetic_weight"),
            _detail(point, "anchor"),
        )
    elif method in ("mean", "linear"):
        slope_gradient, intercept_gradient = mean_linear_gradients(
            method,
            point.x.mean,
            point.x.variance(ddof=ddof),
            point.y.variance(ddof=ddof),
            single_group=design == "single_group",
        )
    else:
        return None
    return np.asarray(
        intercept_gradient[None, :] + scores[:, None] * slope_gradient[None, :], dtype=np.float64
    )


def _cell_gradient(
    point: EquatingResult,
    method: EquatingMethod,
    moment_gradient: FloatArray | None,
    ddof: int,
    *,
    normal: bool,
) -> FloatArray | None:
    r"""Gradient of the equated scores with respect to the score probabilities :math:`(r, s)`.

    Equivalent groups only (Moses & Zhang, 2011): rows are the possible scores of form X,
    columns the probabilities :math:`r_j` of the form-X scores followed by the probabilities
    :math:`s_k` of the form-Y scores. A method that is a function of the moments is mapped by
    the chain rule, :math:`\partial \mu / \partial r_j = x_j` and :math:`\partial \sigma^2 /
    \partial r_j = c\,(x_j - \mu)^2` with :math:`c = N / (N - \mathrm{ddof})`; equipercentile
    equating has the derivatives given in :func:`standard_error_of_difference`. ``None`` when
    the pair cannot be treated this way.
    """
    if point.design != "equivalent_groups" or normal:
        return None
    x, y = point.x, point.y
    if moment_gradient is not None:
        jacobian = np.zeros((4, x.scores.size + y.scores.size))
        for row, margin, columns in (
            (0, x, slice(0, x.scores.size)),
            (2, y, slice(x.scores.size, None)),
        ):
            jacobian[row, columns] = margin.scores
            jacobian[row + 1, columns] = (
                (margin.scores - margin.mean) ** 2 * margin.n / (margin.n - ddof)
            )
        return np.asarray(moment_gradient @ jacobian, dtype=np.float64)
    if method != "equipercentile" or point.identity_weight is not None:
        return None
    increment = float(y.scores[1] - y.scores[0])
    rank = _snap_to_flat_levels(
        _percentile_rank_proportion(x.scores, x.cumulative, x.scores), y.cumulative
    )
    extended = np.concatenate(([0.0], y.cumulative))
    first_above = np.searchsorted(y.cumulative, rank, side="right")
    inside = (rank > 0) & (first_above < y.scores.size)
    index = np.minimum(first_above, y.scores.size - 1)
    below = extended[index]
    step = extended[index + 1] - below
    gradient = np.zeros((x.scores.size, x.scores.size + y.scores.size))
    positions_x = np.arange(x.scores.size)
    positions_y = np.arange(y.scores.size)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(inside, increment / step, 0.0)
        within = np.where(inside, (rank - below) / step, 0.0)
    gradient[:, : x.scores.size] = scale[:, None] * (
        (positions_x[None, :] < positions_x[:, None])
        + 0.5 * (positions_x[None, :] == positions_x[:, None])
    )
    gradient[:, x.scores.size :] = -scale[:, None] * (
        (positions_y[None, :] < index[:, None])
        + within[:, None] * (positions_y[None, :] == index[:, None])
    )
    return gradient


def _cell_omega(point: EquatingResult) -> FloatArray:
    r"""Covariance matrix of the score probabilities of two independent samples.

    .. math:: \Sigma_r = (D_r - r r^\top) / N_X, \qquad \Sigma_s = (D_s - s s^\top) / N_Y .
    """

    def multinomial(margin: ScoreDistribution) -> FloatArray:
        probabilities = margin.probabilities
        return np.asarray(
            (np.diag(probabilities) - np.outer(probabilities, probabilities)) / margin.n,
            dtype=np.float64,
        )

    return _block_diagonal(multinomial(point.x), multinomial(point.y))


def _moment_omega(
    x: ScoreDistribution | BivariateScoreDistribution,
    y: ScoreDistribution | BivariateScoreDistribution | None,
    point: EquatingResult,
    ddof: int,
    normal: bool,
) -> FloatArray:
    """Return the covariance matrix of the moments, ordered as in :func:`_moment_gradient`."""
    if point.design == "equivalent_groups":
        return _block_diagonal(
            univariate_moment_covariance(
                point.x.scores, point.x.probabilities, point.x.n, ddof=ddof, normal=normal
            ),
            univariate_moment_covariance(
                point.y.scores, point.y.probabilities, point.y.n, ddof=ddof, normal=normal
            ),
        )
    assert isinstance(x, BivariateScoreDistribution)
    first = moment_covariance(
        x.x_scores, x.y_scores, x.probabilities, x.n, ddof=ddof, normal=normal
    )
    if point.design == "single_group":
        return first
    assert isinstance(y, BivariateScoreDistribution)
    return _block_diagonal(
        first,
        moment_covariance(y.x_scores, y.y_scores, y.probabilities, y.n, ddof=ddof, normal=normal),
    )


def _check_design(
    design: object,
    x: ScoreDistribution | BivariateScoreDistribution,
    y: ScoreDistribution | BivariateScoreDistribution | None,
) -> None:
    """Check that ``design`` is a design and the one that the inputs determine."""
    if not (isinstance(design, str) and design in get_args(Design)):
        raise SpecificationError(
            f"Unknown design {design!r}; choose one of {', '.join(get_args(Design))}, or None."
        )
    inferred: str | None = None
    if isinstance(x, BivariateScoreDistribution):
        if y is None:
            inferred = "single_group"
        elif isinstance(y, BivariateScoreDistribution):
            inferred = "nonequivalent_groups"
    elif isinstance(x, ScoreDistribution) and isinstance(y, ScoreDistribution):
        inferred = "equivalent_groups"
    # Inputs that match no design are reported by the equating itself.
    if inferred is not None and inferred != design:
        raise SpecificationError(
            f"design={design!r} does not agree with the inputs, which are those of "
            f"{inferred!r}: two ScoreDistribution objects are equivalent groups, one "
            "BivariateScoreDistribution is a single group, two are non-equivalent groups with "
            "an anchor test."
        )


def _method_and_options(method: object, options: _Options) -> tuple[EquatingMethod, _Options]:
    """Split ``method`` into its name and, for a method with options, its specification.

    The strings ``"circle_arc"`` and ``"nominal_weights"`` stand for ``CircleArc()`` and
    ``NominalWeights()``.
    """
    if method == "circle_arc":
        method = CircleArc()
    elif method == "nominal_weights":
        method = NominalWeights()
    if isinstance(method, CircleArc):
        midpoint: MidpointMethod | None
        n_items = None
        if isinstance(method.midpoint, NominalWeights):
            midpoint, n_items = "nominal_weights", method.midpoint._n_items()
        elif isinstance(method.midpoint, LevineObserved):
            midpoint = "levine_observed"
            options = replace(options, anchor=method.midpoint.anchor)
        else:
            midpoint = method.midpoint
        return "circle_arc", replace(
            options,
            arc=method.arc,
            midpoint=midpoint,
            low_point=method.low_point,
            high_point=method.high_point,
            n_items=n_items,
            spec=method,
        )
    if isinstance(method, NominalWeights):
        return "nominal_weights", replace(options, n_items=method._n_items(), spec=method)
    if isinstance(method, LevineObserved):
        return "levine_observed", replace(options, anchor=method.anchor, spec=method)
    if isinstance(method, LevineTrue):
        return "levine_true", replace(options, anchor=method.anchor, spec=method)
    if options.anchor is not None and options.anchor in get_args(Anchor):
        # The deprecated form: the result reports the object that replaces it.
        if method == "levine_observed":
            return "levine_observed", replace(options, spec=LevineObserved(anchor=options.anchor))
        if method == "levine_true":
            return "levine_true", replace(options, spec=LevineTrue(anchor=options.anchor))
    if not (isinstance(method, str) and method in get_args(EquatingMethod)):
        raise SpecificationError(
            f"Unknown method {method!r}; choose one of {', '.join(get_args(EquatingMethod))}, "
            "or a CircleArc, NominalWeights, LevineObserved or LevineTrue object."
        )
    return cast(EquatingMethod, method), options


def _resample(
    distribution: ScoreDistribution | BivariateScoreDistribution, generator: np.random.Generator
) -> ScoreDistribution | BivariateScoreDistribution:
    """Draw one bootstrap sample: multinomial counts with the observed relative frequencies."""
    size = round(distribution.n)
    cells = np.ravel(distribution.frequencies)
    counts = generator.multinomial(size, cells / cells.sum()).astype(np.float64)
    if isinstance(distribution, BivariateScoreDistribution):
        return BivariateScoreDistribution(
            x_scores=distribution.x_scores,
            y_scores=distribution.y_scores,
            frequencies=counts.reshape(distribution.frequencies.shape),
        )
    return ScoreDistribution(scores=distribution.scores, frequencies=counts)


def _replication_options(point: EquatingResult, options: _Options) -> _Options:
    """Fix what the point estimate resolved from the data, for the bootstrap replications."""
    details = point.details
    options = replace(options, synthetic_weight=_detail(point, "synthetic_weight"))
    if isinstance(details, CircleArcDetails):
        options = replace(options, low_point=details.low_point, high_point=details.high_point)
        details = details.midpoint_details
    if isinstance(details, NominalWeightsDetails):
        options = replace(
            options, n_items=(details.n_items_x, details.n_items_y, details.n_items_anchor)
        )
    return options


def _bootstrap_replicates(
    x: ScoreDistribution | BivariateScoreDistribution,
    y: ScoreDistribution | BivariateScoreDistribution | None,
    specifications: Sequence[tuple[EquatingResult, EquatingMethod, _Options]],
    n_replications: int,
    generator: np.random.Generator,
) -> list[FloatArray]:
    r"""Equate bootstrap samples with one or several methods (Kolen & Brennan, 2014, ch. 7).

    Each replication draws :math:`N` examinees with replacement from every sample (that is,
    multinomial counts with the observed relative frequencies; for a joint distribution the
    cells are resampled, which keeps the dependence between the two scores), form X's sample
    first and form Y's second, and equates them with every method in ``specifications`` (point
    estimate, method, options), so that the methods see the same samples.

    The synthetic weight, the end points of a circle arc, the numbers of items and the identity
    weight are those of the point estimate in every replication.

    Returns, for each method, the equated scores of the replications that every method could
    equate (rows: replications; columns: possible scores of form X).
    """
    fixed = [
        (method, _replication_options(point, options)) for point, method, options in specifications
    ]
    names = ", ".join(repr(method) for method, _ in fixed)
    for name, source in (("x", x), ("y", y)):
        if source is not None and round(source.n) < 2:
            raise SpecificationError(f"The bootstrap needs at least two examinees in {name}.")
    n_scores = specifications[0][0].scores.size
    equated = np.full((len(fixed), n_replications, n_scores), np.nan)
    n_sparse = 0
    for replication in range(n_replications):
        x_sample = _resample(x, generator)
        y_sample = None if y is None else _resample(y, generator)
        try:
            with warnings.catch_warnings(record=True) as caught, np.errstate(all="ignore"):
                warnings.simplefilter("always")
                results = [
                    _equate_point(x_sample, y_sample, method, options) for method, options in fixed
                ]
        except (SpecificationError, ScoreDistributionError):
            continue
        n_sparse += any(issubclass(item.category, SparseDataWarning) for item in caught)
        for index, result in enumerate(results):
            equated[index, replication] = result.equated
    valid = np.all(np.isfinite(equated), axis=(0, 2))
    n_used = int(valid.sum())
    if n_used < 2:
        raise SpecificationError(
            "Fewer than two bootstrap samples could be equated; the data are too sparse for "
            f"method={names}."
        )
    if n_used < n_replications:
        warnings.warn(
            f"{n_replications - n_used} of {n_replications} bootstrap samples could not be "
            "equated (a score without variance, a non-positive covariance, or a circle arc that "
            "is not defined) and were left out.",
            SparseDataWarning,
            stacklevel=3,
        )
    if n_sparse:
        warnings.warn(
            f"In {n_sparse} of {n_replications} bootstrap samples some anchor scores were "
            "observed in one population only; that part of the other population was left out of "
            "the synthetic distributions.",
            SparseDataWarning,
            stacklevel=3,
        )
    return [np.asarray(equated[index][valid], dtype=np.float64) for index in range(len(fixed))]


def _bootstrap_summary(
    replicates: FloatArray, criterion: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    r"""Return standard error, mean, bias and root mean squared error of bootstrap replications.

    With :math:`\hat e_b(x)` the equated scores of replication :math:`b = 1, \dots, B` and
    :math:`e^{c}(x)` the criterion,

    .. math::

        \bar e(x) = \frac{1}{B} \sum_b \hat e_b(x), \qquad
        \mathrm{SE}_{boot}(x) = \sqrt{\frac{1}{B - 1} \sum_b
        \bigl[\hat e_b(x) - \bar e(x)\bigr]^2},

    .. math::

        \mathrm{bias}(x) = \bar e(x) - e^{c}(x), \qquad
        \mathrm{RMSE}(x) = \sqrt{\frac{1}{B} \sum_b \bigl[\hat e_b(x) - e^{c}(x)\bigr]^2}
        = \sqrt{\mathrm{bias}(x)^2 + \frac{B - 1}{B}\,\mathrm{SE}_{boot}(x)^2}

    (Kolen & Brennan, 2014, ch. 7, for the standard error; the bias and the root mean squared
    error are those of R ``equate::bootstrap`` with ``crit``).
    """
    mean = replicates.mean(axis=0)
    return (
        np.asarray(replicates.std(axis=0, ddof=1), dtype=np.float64),
        np.asarray(mean, dtype=np.float64),
        np.asarray(mean - criterion, dtype=np.float64),
        np.asarray(np.sqrt(np.mean((replicates - criterion) ** 2, axis=0)), dtype=np.float64),
    )


def _block_diagonal(first: FloatArray, second: FloatArray) -> FloatArray:
    size = first.shape[0] + second.shape[0]
    block = np.zeros((size, size))
    block[: first.shape[0], : first.shape[0]] = first
    block[first.shape[0] :, first.shape[0] :] = second
    return block


def _analytic_see(
    x: ScoreDistribution | BivariateScoreDistribution,
    y: ScoreDistribution | BivariateScoreDistribution | None,
    point: EquatingResult,
    method: EquatingMethod,
    ddof: int,
    anchor: Anchor | None,
    *,
    normal: bool,
) -> FloatArray:
    r"""Delta-method standard errors of equating; see :func:`equate` for what is available.

    With ``identity_weight`` :math:`w_I` the identity is not estimated, so
    :math:`\mathrm{SE}[(1 - w_I)\,\hat e_Y(x) + w_I x] = (1 - w_I)\,\mathrm{SE}[\hat e_Y(x)]`.
    """
    see = _analytic_see_base(x, y, point, method, ddof, anchor, normal=normal)
    if point.identity_weight is None:
        return see
    return np.asarray((1.0 - point.identity_weight) * see, dtype=np.float64)


def _small_sample_see(
    x: ScoreDistribution | BivariateScoreDistribution,
    y: ScoreDistribution | BivariateScoreDistribution | None,
    point: EquatingResult,
    ddof: int,
    *,
    normal: bool,
) -> FloatArray | None:
    r"""Return the standard errors of nominal weights mean equating or circle-arc equating.

    Both are functions of a point :math:`(x_M, y_M)` estimated from the data:
    :math:`e_Y(x) = x - x_M + y_M` for the nominal weights method and the arc through the fixed
    end points for circle-arc equating. With :math:`g(x) = (\partial e/\partial x_M,
    \partial e/\partial y_M)` (:meth:`CircleArcFunction.midpoint_gradient`; :math:`(-1, 1)` for the
    nominal weights method),

    .. math::

        \mathrm{SE}[\hat e_Y(x)]^2 = g(x)^\top \operatorname{Cov}(\hat x_M, \hat y_M)\, g(x).

    The covariance matrix of the point is :math:`\operatorname{diag}(\sigma_X^2/N_X,
    \sigma_Y^2/N_Y)` for equivalent groups, the covariance matrix of the two means over
    :math:`N` for a single group, and :math:`G\,\Omega\,G^\top` with the gradients of
    :func:`flexpyequate._standard_errors.middle_point_gradients` for an anchor test (the delta
    method on the cell probabilities for the Braun-Holland middle point).

    Returns ``None`` when the Braun-Holland middle point has no derivative.
    """
    scores = point.scores
    midpoint_method: str | None = "nominal_weights"
    if isinstance(point.details, CircleArcDetails):
        gradient = _arc_function(point.details, point.x, point.y).midpoint_gradient(scores)
        midpoint_method = point.details.midpoint_method
    else:
        gradient = np.tile([-1.0, 1.0], (scores.size, 1))
    if point.design == "equivalent_groups":
        omega = np.diag(
            [
                point.x.variance(ddof=ddof) / point.x.n,
                point.y.variance(ddof=ddof) / point.y.n,
            ]
        )
        return gradient_se(gradient, omega)
    if point.design == "single_group":
        assert isinstance(x, BivariateScoreDistribution)
        omega = moment_covariance(
            x.x_scores, x.y_scores, x.probabilities, x.n, ddof=ddof, normal=normal
        )[:2, :2]
        return gradient_se(gradient, omega)
    assert isinstance(x, BivariateScoreDistribution)
    assert isinstance(y, BivariateScoreDistribution)
    source = midpoint_method
    if source == "braun_holland":
        assert _detail(point, "synthetic_weight") is not None
        return post_stratified_mean_se(
            x.x_scores,
            y.x_scores,
            x.probabilities,
            y.probabilities,
            x.n,
            y.n,
            _detail(point, "synthetic_weight"),
            gradient,
        )
    assert source in (
        "nominal_weights",
        "tucker",
        "levine_observed",
        "chained_mean",
        "chained_linear",
    )
    d_x, d_y = middle_point_gradients(
        cast(MiddlePoint, source),
        GroupMoments.of(x, ddof),
        GroupMoments.of(y, ddof),
        _detail(point, "synthetic_weight"),
        _detail(point, "anchor"),
        _detail(point, "gamma") if source == "nominal_weights" else None,
    )
    omega = _block_diagonal(
        moment_covariance(x.x_scores, x.y_scores, x.probabilities, x.n, ddof=ddof, normal=normal),
        moment_covariance(y.x_scores, y.y_scores, y.probabilities, y.n, ddof=ddof, normal=normal),
    )
    return gradient_se(gradient[:, :1] * d_x[None, :] + gradient[:, 1:] * d_y[None, :], omega)


def _analytic_see_base(
    x: ScoreDistribution | BivariateScoreDistribution,
    y: ScoreDistribution | BivariateScoreDistribution | None,
    point: EquatingResult,
    method: EquatingMethod,
    ddof: int,
    anchor: Anchor | None,
    *,
    normal: bool,
) -> FloatArray:
    """Return the standard errors of the equating function before averaging with the identity."""
    scores = point.scores
    name = "analytic_normal" if normal else "analytic"

    def unavailable(reason: str) -> SpecificationError:
        return SpecificationError(
            f'standard_error="{name}" is not available for method={method!r} with '
            f"{point.design.replace('_', ' ')}: {reason} Use the bootstrap, "
            "standard_error=Bootstrap(rng=...)."
        )

    if method == "identity":
        return np.zeros_like(scores)
    if method in ("nominal_weights", "circle_arc"):
        if (
            normal
            and isinstance(point.details, CircleArcDetails)
            and point.details.midpoint_method == "braun_holland"
        ):
            raise unavailable(
                "the Braun-Holland middle point depends on the whole joint distributions, not "
                "on their moments."
            )
        small_sample = _small_sample_see(x, y, point, ddof, normal=normal)
        if small_sample is None:
            raise unavailable("an anchor score was observed in one population only.")
        return small_sample
    if point.design == "nonequivalent_groups":
        assert isinstance(x, BivariateScoreDistribution)
        assert isinstance(y, BivariateScoreDistribution)
        if method in ("frequency_estimation", "chained_equipercentile"):
            raise unavailable("no formula is implemented for the equipercentile anchor methods.")
        if method == "braun_holland":
            if normal:
                raise unavailable(
                    "the method depends on the whole joint distributions, not on their moments."
                )
            assert _detail(point, "synthetic_weight") is not None
            see = braun_holland_se(
                x.x_scores,
                y.x_scores,
                x.probabilities,
                y.probabilities,
                x.n,
                y.n,
                _detail(point, "synthetic_weight"),
            )
            if see is None:
                raise unavailable("an anchor score was observed in one population only.")
            return see
        assert method in ("tucker", "levine_observed", "levine_true", "chained_linear")
        slope_gradient, intercept_gradient = anchor_linear_gradients(
            method,
            GroupMoments.of(x, ddof),
            GroupMoments.of(y, ddof),
            _detail(point, "synthetic_weight"),
            anchor,
        )
        omega = _block_diagonal(
            moment_covariance(
                x.x_scores, x.y_scores, x.probabilities, x.n, ddof=ddof, normal=normal
            ),
            moment_covariance(
                y.x_scores, y.y_scores, y.probabilities, y.n, ddof=ddof, normal=normal
            ),
        )
        return quadratic_form_se(scores, slope_gradient, intercept_gradient, omega)

    single_group = point.design == "single_group"
    if method == "equipercentile":
        if single_group:
            raise unavailable("Lord's (1982) formula assumes two independent samples.")
        if normal:
            raise unavailable("the formula does not depend on a distributional assumption.")
        return lord_equipercentile_se(
            point.x.scores,
            point.x.cumulative,
            point.x.n,
            point.y.scores,
            point.y.cumulative,
            point.y.n,
        )
    assert method in ("mean", "linear")
    slope_gradient, intercept_gradient = mean_linear_gradients(
        method,
        point.x.mean,
        point.x.variance(ddof=ddof),
        point.y.variance(ddof=ddof),
        single_group=single_group,
    )
    if single_group:
        assert isinstance(x, BivariateScoreDistribution)
        omega = moment_covariance(
            x.x_scores, x.y_scores, x.probabilities, x.n, ddof=ddof, normal=normal
        )
    else:
        omega = _block_diagonal(
            univariate_moment_covariance(
                point.x.scores, point.x.probabilities, point.x.n, ddof=ddof, normal=normal
            ),
            univariate_moment_covariance(
                point.y.scores, point.y.probabilities, point.y.n, ddof=ddof, normal=normal
            ),
        )
    return quadratic_form_se(scores, slope_gradient, intercept_gradient, omega)


def _equate_point(
    x: ScoreDistribution | BivariateScoreDistribution,
    y: ScoreDistribution | BivariateScoreDistribution | None,
    method: EquatingMethod,
    options: _Options,
) -> EquatingResult:
    """Validate the inputs and compute the equating function (no standard errors)."""
    weight = options.identity_weight
    if weight is not None and not (
        isinstance(weight, (int, float, np.integer, np.floating))
        and not isinstance(weight, bool)
        and 0.0 <= weight <= 1.0
    ):
        raise SpecificationError(f"identity_weight must lie in [0, 1], got {weight!r}.")
    result = _equate_base(x, y, method, options)
    if weight is None:
        return result
    weight = float(weight)
    slope, intercept = result.slope, result.intercept
    if slope is not None and intercept is not None:
        slope, intercept = (1.0 - weight) * slope + weight, (1.0 - weight) * intercept
    return replace(
        result,
        equated=_freeze(_with_identity(result.equated, result.scores, weight)),
        slope=slope,
        intercept=intercept,
        identity_weight=weight,
    )


def _equate_base(
    x: ScoreDistribution | BivariateScoreDistribution,
    y: ScoreDistribution | BivariateScoreDistribution | None,
    method: EquatingMethod,
    options: _Options,
) -> EquatingResult:
    """Compute the equating function of ``method`` before any averaging with the identity."""
    ddof = options.ddof
    if method not in get_args(EquatingMethod):
        raise SpecificationError(
            f"Unknown method {method!r}; choose one of {', '.join(get_args(EquatingMethod))}."
        )
    if ddof not in (0, 1):
        raise SpecificationError(f"ddof must be 0 or 1, got {ddof}.")
    design: Design
    if isinstance(x, BivariateScoreDistribution) and isinstance(y, BivariateScoreDistribution):
        if method not in _ANCHOR_METHODS and method != "circle_arc":
            raise SpecificationError(
                f"method={method!r} is not available for non-equivalent groups with an anchor "
                f"test; choose one of {', '.join(_ANCHOR_METHODS)}, circle_arc."
            )
        return _equate_with_anchor(x, y, method, options)
    if method in _ANCHOR_METHODS:
        raise SpecificationError(
            f"method={method!r} needs two BivariateScoreDistribution objects: form X with the "
            "anchor, and form Y with the anchor."
        )
    if isinstance(x, BivariateScoreDistribution):
        if y is not None:
            raise SpecificationError(
                "Pass one BivariateScoreDistribution (single group) or two (non-equivalent "
                "groups with an anchor test), not a bivariate and a univariate distribution."
            )
        design = "single_group"
        x_margin, y_margin = x.x, x.y
    elif isinstance(x, ScoreDistribution) and isinstance(y, ScoreDistribution):
        design = "equivalent_groups"
        x_margin, y_margin = x, y
    else:
        raise SpecificationError(
            "Pass two ScoreDistribution objects (equivalent groups), one "
            "BivariateScoreDistribution (single group) or two (non-equivalent groups)."
        )

    if method == "circle_arc":
        return _circle_arc_result(
            x_margin, y_margin, (x_margin.mean, y_margin.mean), design, options
        )
    slope: float | None = None
    intercept: float | None = None
    if method == "equipercentile":
        equated = _equipercentile(x_margin, y_margin, x_margin.scores)
    else:
        if method == "identity":
            slope, intercept = 1.0, 0.0
        elif method == "mean":
            slope, intercept = 1.0, y_margin.mean - x_margin.mean
        else:
            x_sd = x_margin.sd(ddof=ddof)
            if not x_sd > 0:
                raise SpecificationError(
                    "Linear equating needs a form-X distribution with positive variance."
                )
            slope = y_margin.sd(ddof=ddof) / x_sd
            intercept = y_margin.mean - slope * x_margin.mean
        equated = intercept + slope * x_margin.scores
    return EquatingResult(
        method=method,
        design=design,
        x=x_margin,
        y=y_margin,
        scores=x_margin.scores,
        equated=_freeze(equated),
        slope=slope,
        intercept=intercept,
        ddof=ddof,
    )
