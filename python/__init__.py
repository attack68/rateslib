# SPDX-License-Identifier: LicenseRef-Rateslib-Dual
#
# Copyright (c) 2026 Siffrorna Technology Limited
#
# Dual-licensed: Free Educational Licence or Paid Commercial Licence (commercial/professional use)
# Source-available, not open source.
#
# See LICENSE and https://rateslib.com/py/en/latest/i_licence.html for details,
# and/or contact info (at) rateslib (dot) com
####################################################################################################

__docformat__ = "restructuredtext"
__version__ = "3.0.0"

# Let users know if they're missing any of our hard dependencies
_hard_dependencies = ("pandas", "matplotlib", "numpy")
_missing_dependencies: list[str] = []

for _dependency in _hard_dependencies:
    try:
        __import__(_dependency)
    except ImportError as _e:  # pragma: no cover
        raise ImportError(f"`rateslib` requires installation of {_dependency}: {_e}")

## User warnings convert from Rust::log
import logging
import warnings
import rateslib.rs


class RustLogToUserWarningHandler(logging.Handler):
    def emit(self, record):
        if record.levelno >= logging.WARNING:
            warnings.warn(
                f"[{record.levelname}] {record.getMessage()}",
                category=UserWarning,
                stacklevel=3,  # Adjusts the stack trace so it points to the Python user's line
            )


logger = logging.getLogger("rateslib")
logger.addHandler(RustLogToUserWarningHandler())
logger.setLevel(logging.WARNING)
logger.propagate = False
##

from datetime import datetime as dt

from rateslib.default import *

defaults = DefaultManager()
calendars = CalendarManager()
specs = SpecManager()
indexes = IndexManager()

from rateslib.licence import *

licence = LicenceManager()

from rateslib.fixings import *

fixings = FixingsManager()

from rateslib.ad import *
from rateslib.enums import *
from rateslib.display import *
from rateslib.curves import *
from rateslib.scheduling import *
from rateslib.periods import *
from rateslib.periods.parameters import *
from rateslib.fx import *
from rateslib.solver import *
from rateslib.splines import *
from rateslib.legs import *
from rateslib.serialization import *
from rateslib.instruments import *
from rateslib.trait_protocols import *

# fixings.set_data_directory(os.path.dirname(os.path.abspath(__file__)) + "/historical")

from contextlib import ContextDecorator


class default_context(ContextDecorator):
    """
    Context manager to temporarily set options in the `with` statement context.

    You need to invoke as ``option_context(key, val, key2, val2, ...)``.

    Examples
    --------
    >>> with default_context('convention', "act360", 'frequency', 'S'):
    ...     pass
    """

    def __init__(self, *args) -> None:  # type: ignore[no-untyped-def]
        if len(args) % 2 != 0 or len(args) < 2:
            raise ValueError("Need to invoke as default_context(key, val, key2, val2, ...).")

        self.ops = list(zip(args[::2], args[1::2], strict=False))

    def __enter__(self) -> None:
        self.undo = [(key, defaults.get(key)) for key, _ in self.ops]

        for key, val in self.ops:
            defaults.set(key, val)

    def __exit__(self, *args) -> None:  # type: ignore[no-untyped-def]
        if self.undo:
            for key, val in self.undo:
                defaults.set(key, val)


__all__ = [
    # globals
    "dt",
    "defaults",
    "calendars",
    "specs",
    "indexes",
    "fixings",
    "licence",
    # fixings
    "FixingsManager",
    "FXFixingMajor",
    "FXFixing",
    "IndexFixing",
    "RateTenorFixing",
    # ad
    "Dual",
    "Dual2",
    "Variable",
    "ADOrder",
    "gradient",
    # default
    "FXIndex",
    "FloatRateSeries",
    "IRSSeries",
    # curves
    "CurveMetricsTrait",
    "Curve",
    "CurvesContext",
    "CompositeCurve",
    "CreditImpliedCurve",
    "ProxyCurve",
    "MultiCsaCurve",
    "RolledCurve",
    "TranslatedCurve",
    "TenorsCurve",
    "CurveMeta",
    "CurvesContext",
    "index_left",
    "SmithWilsonCurve",
    "NelsonSiegelCurve",
    "NelsonSiegelSvenssonCurve",
    "UserCurve",
    # display
    "frame",
    "plot",
    "from_json",
    # scheduling
    "Schedule",
    "Tenor",
    "Frequency",
    "RollDay",
    "Adjuster",
    "Cal",
    "UnionCal",
    "NamedCal",
    "Imm",
    "Convention",
    "StubInference",
    "next_imm",
    "get_imm",
    "add_tenor",
    "dcf",
    # fx
    "Ccy",
    "FXPair",
    "FXRate",
    "FXRates",
    "FXForwards",
    "FXAggregator",
    # solver
    "Solver",
    # periods
    "Cashflow",
    "MtmCashflow",
    "FixedPeriod",
    "FloatPeriod",
    "ZeroFixedPeriod",
    "ZeroFloatPeriod",
    "CreditPremiumPeriod",
    "CreditProtectionPeriod",
    # periods.parameters
    "SettlementParams",
    "ScheduleParams",
    "IndexParams",
    "NonDeliverableParams",
    "FixedRateParams",
    "CreditParams",
    "FloatRateParams",
    "FixedRateParams",
    "MtmParams",
    # legs
    "FixedLeg",
    "FloatLeg",
    "ZeroFloatLeg",
    "ZeroFixedLeg",
    "CreditPremiumLeg",
    "CreditProtectionLeg",
    "CustomLeg",
    # instruments
    "MetricsTrait",
    "Bill",
    "BondFuture",
    "FixedRateLoan",
    "FixedRateBond",
    "FloatRateLoan",
    "FloatRateNote",
    "Fee",
    "FXForward",
    "FXSwap",
    "NDF",
    "FRA",
    "IRS",
    "SBS",
    "STIRFuture",
    "IIRS",
    "YoYIS",
    "XCS",
    "XCSFixed",
    "XCSFixedFixed",
    "ZCIS",
    "ZCS",
    "CDS",
    "Value",
    "Portfolio",
    "Spread",
    "Fly",
    # user defined object traits
    "CurveMetrics",
    "CurveMetricsMut",
    "Metrics",
    # enums
    "AccrualMethod",
    "Amortization",
    "BillConvention",
    "ConversionFactorConvention",
    "CurveType",
    "FloatFixingMethod",
    "FXDeltaMethod",
    "IndexMethod",
    "IROptionMetric",
    "LegIndexBase",
    "LegMtm",
    "LocalInterpolation",
    "PPSplineEndpoint",
    "RateMetric",
    "RiskMetric",
    "SolverAlgo",
    "SolverStatus",
    "SpreadCompoundMethod",
    "SwaptionSettlementMethod",
    "Transform",
    "YtmConvention",
    "YtmC",
    "YtmV1",
    "YtmV2",
    "YtmV3",
    #
    "PPSplineF64",
    "PPSplineDual",
    "PPSplineDual2",
]
