"""flexpyequate: equating of test score distributions, checked against R."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from flexpyequate import errors
from flexpyequate.beta_binomial import BetaBinomialResult, presmooth_beta_binomial
from flexpyequate.dirichlet_process import (
    DirichletProcessEquatingResult,
    NormalBase,
    UniformMixtureBase,
    dirichlet_process_equate,
)
from flexpyequate.distributions import BivariateScoreDistribution, ScoreDistribution
from flexpyequate.equating import EquatingResult, equate, standard_error_of_difference
from flexpyequate.evaluation import (
    CompositeEquatingResult,
    PopulationInvariance,
    average_equatings,
    compose_equatings,
    population_invariance,
)
from flexpyequate.kernel import KernelEquatingResult, kernel_equate, penalty_bandwidth
from flexpyequate.latent import LatentEquatingResult, LatentPrior, latent_equate
from flexpyequate.methods import (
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
    NominalWeights,
    NominalWeightsDetails,
    TuckerDetails,
)
from flexpyequate.presmoothing import (
    LoglinearResult,
    PresmoothingSelection,
    compare_presmoothing,
    presmooth,
    select_presmoothing,
)

try:
    __version__ = version("flexpyequate")
except PackageNotFoundError:  # pragma: no cover - source tree without installation
    __version__ = "0.0.0"

__all__ = [
    "BetaBinomialResult",
    "BivariateScoreDistribution",
    "Bootstrap",
    "BraunHollandDetails",
    "ChainedEquipercentileDetails",
    "CircleArc",
    "CircleArcDetails",
    "CompositeEquatingResult",
    "DirichletProcessEquatingResult",
    "EquatingResult",
    "FrequencyEstimationDetails",
    "KernelEquatingResult",
    "LatentEquatingResult",
    "LatentPrior",
    "LevineObserved",
    "LevineObservedDetails",
    "LevineTrue",
    "LevineTrueDetails",
    "LoglinearResult",
    "NominalWeights",
    "NominalWeightsDetails",
    "NormalBase",
    "PopulationInvariance",
    "PresmoothingSelection",
    "ScoreDistribution",
    "TuckerDetails",
    "UniformMixtureBase",
    "__version__",
    "average_equatings",
    "compare_presmoothing",
    "compose_equatings",
    "dirichlet_process_equate",
    "equate",
    "errors",
    "kernel_equate",
    "latent_equate",
    "penalty_bandwidth",
    "population_invariance",
    "presmooth",
    "presmooth_beta_binomial",
    "select_presmoothing",
    "standard_error_of_difference",
]
