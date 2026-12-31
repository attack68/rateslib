from rateslib.rs import CurveType
from rateslib.rs import Adjuster, Convention

class UserCurve(CurveMetrics):
    def __init__(self, python_curve: Any): ...

class Curve(State, CurveMetrics):
    modifier: Adjuster = ...
    convention: Convention = ...
    interpolation: str = ...
    id: str = ...
    nodes: dict[datetime, Number] = ...
    def __init__(
        self,
        nodes: dict[datetime, Number],
        interpolation: str | None = None,
        *,
        t: list[datetime] | None = None,
        id: str | None = None,  # noqa: A002
        convention: Convention | str | None = None,
        modifier: Adjuster | str | None = None,
        calendar: CalTypes | str | None = None,
        index_base: Number | None = None,
        index_lag: int | None = None,
        credit_recovery_rate: Number | None = None,
        credit_discretization: int | None = None,
        curve_type: CurveType | str | None = None,
    ) -> None: ...
    def to_json(self) -> str: ...
    def __eq__(self, other: Curve) -> bool: ...  # type: ignore[override]
    def __copy__(self) -> Curve: ...
    def set_ad_order(self, ad: ADOrder) -> None: ...
    def index_value(self, date: datetime) -> Number: ...
    def ptr_eq(self, other: Curve) -> bool: ...

class CompositeCurve:
    curves: list[CurveMetrics]
    meta: _CurveMeta
    def __init__(
        self, curves: list[CurveMetrics], scalars: list[Number], id: str | None
    ) -> None: ...

class ProxyCurve(State, CurveMetrics):
    def __init__(
        self, fx_forwards: FXForwards, cash: Ccy | str, collateral: Ccy | str, id: str | None = None
    ) -> Self: ...
    def ptr_eq(self, other: ProxyCurve) -> bool: ...

class TenorsCurve(State, CurveMetrics):
    def curves(self) -> dict[Tenor, CurveMetrics]: ...
    def __init__(self, curves: dict[Tenor | str, CurveMetrics], id: str | None): ...

class OrderedLocalInterpolator: ...
class MixedInterpolator: ...
class SplineInterpolator: ...

class NelsonSiegelCurve(State, CurveMetrics):
    def __init__(
        self,
        parameters: tuple[float, float, float, float],
        dates: tuple[datetime, datetime],
        *,
        id: str = None,
        convention: str | Convention = None,
        modifier: Adjuster | str | None = None,
        calendar: CalTypes | str | None = None,
        index_base: Number | None = None,
        index_lag: int | None = None,
        credit_recovery_rate: Number | None = None,
        credit_discretization: int | None = None,
    ) -> None: ...

class CurveMeta:
    def __init__(
        self,
        curve_type: CurveType,
        calendar: Calendar | str | None = None,
        convention: Convention | str | None = None,
        modifier: Adjuster | str | None = None,
        index_base: Number | None = None,
        index_lag: int | None = None,
        collateral: str | None = None,
        credit_recovery_rate: Number | None = None,
        credit_discretization: int | None = None,
    ) -> None: ...
