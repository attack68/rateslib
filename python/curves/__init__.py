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

from rateslib.curves.curve_metrics_trait import CurveMetricsTrait
from rateslib.rs import (
    Curve,
    CurvesContext,
    CompositeCurve,
    MultiCsaCurve,
    ProxyCurve,
    RolledCurve,
    CreditImpliedCurve,
    TranslatedCurve,
    TenorsCurve,
    CurveMeta,
    CurvesContext,
    SmithWilsonCurve,
    NelsonSiegelCurve,
    NelsonSiegelSvenssonCurve,
    UserCurve,
)
from rateslib.rs import index_left_f64 as index_left

for cls in [
    Curve,
    CompositeCurve,
    MultiCsaCurve,
    ProxyCurve,
    RolledCurve,
    CreditImpliedCurve,
    TranslatedCurve,
    TenorsCurve,
    SmithWilsonCurve,
    NelsonSiegelCurve,
    NelsonSiegelSvenssonCurve,
    UserCurve,
]:
    CurveMetricsTrait.register(cls)

__all__ = [
    "CurveMetricsTrait",
    "Curve",
    "CompositeCurve",
    "TenorsCurve",
    "CreditImpliedCurve",
    "ProxyCurve",
    "MultiCsaCurve",
    "RolledCurve",
    "TranslatedCurve",
    "SmithWilsonCurve",
    "NelsonSiegelCurve",
    "NelsonSiegelSvenssonCurve",
    "UserCurve",
    "CurveMeta",
    "CurvesContext",
    "index_left",
]
