from datetime import datetime

from .ad import Number
from .fx import CcyValue

class Accrual:
    def accrued(
        self,
        settlement: datetime,
        *,
        rate_curve: CurveMetrics,
        disc_curve: CurveMetrics,
        index_curve: CurveMetrics,
        fx: FXRateMetrics,
    ) -> Number: ...
    def accrued_value(
        self,
        settlement: datetime,
        *,
        rate_curve: CurveMetrics,
        disc_curve: CurveMetrics,
        index_curve: CurveMetrics,
        fx: FXRateMetrics,
    ) -> CcyValue: ...
    def accrued_days(self, settlement: datetime) -> int: ...
    def ex_div(self, settlement: datetime) -> bool: ...
