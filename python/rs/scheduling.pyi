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

from datetime import datetime
from typing import TypeAlias, Union

Calendar: TypeAlias = Union[Cal, UnionCal, NamedCal]
CalendarStr: TypeAlias = Union[Calendar, str]
FrequencyStr: TypeAlias = Union[Frequency, str]
ConventionStr: TypeAlias = Union[Convention, str]
TenorStr: TypeAlias = Union[Tenor, str]
StubInferenceStr: TypeAlias = Union[StubInference, str]
ImmStr: TypeAlias = Union[Imm, str]
AdjusterStr: TypeAlias = Union[Adjuster, str]

class Imm:
    Wed3_HMUZ: Imm
    Wed3: Imm
    Day20_HMUZ: Imm
    Day20_HU: Imm
    Day20_MZ: Imm
    Day20: Imm
    Fri2_HMUZ: Imm
    Fri2: Imm
    Wed1_Post9: Imm
    Wed1_Post9_HMUZ: Imm
    Eom: Imm
    Leap: Imm
    Som: Imm

    def next(self, date: datetime) -> datetime: ...
    def validate(self, date: datetime) -> bool: ...
    def get(self, year: int, month: int) -> datetime: ...
    def to_json(self) -> str: ...

class _Scheduling:
    def unext(self, udate: datetime) -> datetime: ...
    def next(self, date: datetime) -> datetime: ...
    def uprevious(self, udate: datetime) -> datetime: ...
    def previous(self, date: datetime) -> datetime: ...
    def uregular(self, ueffective: datetime, utermination: datetime) -> list[datetime]: ...
    def infer_ustub(
        self, ueffective: datetime, utermination: datetime, short: bool, front: bool
    ) -> datetime: ...
    def periods_per_annum(self) -> float: ...

class _FrequencyMixins:
    def string(self) -> str: ...
    def is_stub(self, ustart: datetime, uend: datetime, front: bool) -> bool: ...
    def is_uregular(self, ueffective: datetime, utermination: datetime) -> bool: ...

class Frequency(_Scheduling, _FrequencyMixins):
    class CalDays(Frequency):
        number: int
        def __init__(self, number: int) -> None: ...

    class BusDays(Frequency):
        number: int
        calendar: Calendar | None
        def __init__(self, number: int, calendar: Calendar | None) -> None: ...

    class Months(Frequency):
        number: int
        roll: RollDay | None
        def __init__(self, number: int, roll: RollDay | None) -> None: ...

    class Zero(Frequency): ...

    def to_json(self) -> str: ...
    @property
    def variant(self) -> _FreqType: ...
    @property
    def roll(self) -> RollDay | None: ...
    @property
    def number(self) -> int: ...
    @property
    def calendar(self) -> Cal | UnionCal | NamedCal | None: ...

class _FreqType:
    Months: _FreqType
    CalDays: _FreqType
    BusDays: _FreqType
    Zero: _FreqType

class StubInference:
    ShortFront: StubInference
    LongFront: StubInference
    ShortBack: StubInference
    LongBack: StubInference
    NeitherSide: StubInference

    def to_json(self) -> str: ...

class Schedule:
    ueffective: datetime
    utermination: datetime
    ufront_stub: datetime | None
    uback_stub: datetime | None
    frequency: Frequency
    calendar: Calendar
    accrual_adjuster: Adjuster
    payment_adjuster: Adjuster
    payment_adjuster2: Adjuster
    payment_adjuster3: Adjuster
    uschedule: list[datetime]
    aschedule: list[datetime]
    pschedule: list[datetime]
    pschedule2: list[datetime]
    pschedule3: list[datetime]

    stubs: list[bool]

    def __init__(
        self,
        effective: datetime,
        termination: datetime,
        frequency: Frequency,
        calendar: Calendar,
        accrual_adjuster: Adjuster,
        payment_adjuster: Adjuster,
        payment_adjuster2: Adjuster,
        payment_adjuster3: Adjuster | None,
        front_stub: datetime | None,
        back_stub: datetime | None,
        eom: bool,
        stub_inference: StubInference | None,
    ) -> None: ...
    def is_regular(self) -> bool: ...
    def to_json(self) -> str: ...

class Convention:
    Act365F: Convention
    Act360: Convention
    Act364: Convention
    Act365_25: Convention
    Thirty360: Convention
    ThirtyU360: Convention
    ThirtyE360: Convention
    ThirtyE360ISDA: Convention
    YearsAct365F: Convention
    YearsAct360: Convention
    YearsMonths: Convention
    One: Convention
    ActActISDA: Convention
    ActActICMA: Convention
    Bus252: Convention
    ActActICMAStubAct365F: Convention

    def dcf(
        self,
        start: datetime,
        end: datetime,
        termination: datetime | None,
        frequency: Frequency | None,
        stub: bool | None,
        calendar: Calendar | None,
        adjuster: Adjuster | None,
    ) -> float: ...
    def to_json(self) -> str: ...

class RollDay:
    class Day(RollDay):
        _0: int
        def __init__(self, val: int) -> None: ...

    class Imm_Wed3(RollDay): ...
    class Imm_Fri2(RollDay): ...
    class Imm_Wed1_Post9(RollDay): ...

    def to_json(self) -> str: ...

class _Adjustment:
    def adjust(self, date: datetime, calendar: Calendar) -> datetime: ...
    def reverse(self, date: datetime, calendar: Calendar) -> list[datetime]: ...
    def adjusts(self, udates: list[datetime], calendars: Calendar) -> list[datetime]: ...

class Adjuster(_Adjustment):
    class Actual(Adjuster): ...
    class Following(Adjuster): ...
    class ModifiedFollowing(Adjuster): ...
    class FollowingSettle(Adjuster): ...
    class ModifiedFollowingSettle(Adjuster): ...
    class Previous(Adjuster): ...
    class ModifiedPrevious(Adjuster): ...
    class PreviousSettle(Adjuster): ...
    class ModifiedPreviousSettle(Adjuster): ...
    class FollowingExLast(Adjuster): ...
    class FollowingExLastSettle(Adjuster): ...

    class BusDaysLagSettleInAdvance(Adjuster):
        number: int

        def __init__(self, number: int) -> None: ...

    class BusDaysLagSettle(Adjuster):
        number: int
        def __init__(self, number: int) -> None: ...

    class CalDaysLagSettle(Adjuster):
        number: int
        def __init__(self, number: int) -> None: ...

    def to_json(self) -> str: ...
    @classmethod
    def from_str(cls, value: str) -> Adjuster: ...

class _DateRoll:
    def add_bus_days(self, date: datetime, days: int, settlement: bool) -> datetime: ...
    def add_cal_days(self, date: datetime, days: int, adjuster: Adjuster) -> datetime: ...
    def add_months(
        self,
        date: datetime,
        months: int,
        adjuster: Adjuster,
        roll: RollDay | None,
    ) -> datetime: ...
    def bus_date_range(self, start: datetime, end: datetime) -> list[datetime]: ...
    def cal_date_range(self, start: datetime, end: datetime) -> list[datetime]: ...
    def is_bus_day(self, date: datetime) -> bool: ...
    def is_non_bus_day(self, date: datetime) -> bool: ...
    def is_settlement(self, date: datetime) -> bool: ...
    def lag_bus_days(self, date: datetime, days: int, settlement: bool) -> datetime: ...
    def to_json(self) -> str: ...
    def print(self, year: int, month: int | None = None) -> str: ...
    def print_compare(self, comparator: Cal | UnionCal | NamedCal, year: int) -> str: ...

class _CalendarAdjustment:
    def adjust(self, date: datetime, adjuster: Adjuster) -> datetime: ...
    def adjusts(self, dates: list[datetime], adjuster: Adjuster) -> list[datetime]: ...

class Cal(_DateRoll, _CalendarAdjustment):
    def __init__(self, holidays: list[datetime], week_mask: list[int]) -> None: ...
    @classmethod
    def from_name(cls, name: str) -> Cal: ...

class UnionCal(_DateRoll, _CalendarAdjustment):
    calendars: list[Cal] = ...
    settlement_calendars: list[Cal] = ...
    @classmethod
    def from_name(cls, name: str) -> UnionCal: ...
    def __init__(
        self,
        calendars: list[Cal],
        settlement_calendars: list[Cal] | None,
    ) -> None: ...

class NamedCal(_DateRoll, _CalendarAdjustment):
    inner: UnionCal | Cal = ...
    name: str = ...
    def __init__(self, name: str) -> None: ...
    def inner_ptr_eq(self, other: NamedCal) -> bool: ...

class Tenor:
    frequency: Frequency
    adjuster: Adjuster
    calendar: Calendar
    eom: bool

    def __init__(
        self,
        frequency: Frequency | str,
        adjuster: Adjuster | str | None,
        calendar: Calendar | str | None,
        eom: bool | None,
    ) -> None: ...
    def add(self, start: datetime) -> datetime: ...
    def subtract(self, end: datetime) -> datetime: ...

def add_tenor(
    start: datetime,
    frequency: Frequency | str,
    adjuster: Adjuster | str | None = None,
    calendar: Calendar | str | None = None,
    eom: bool | None = None,
) -> datetime: ...
def dcf(
    start: datetime,
    end: datetime,
    convention: Convention | str,
    termination: datetime | None,
    frequency: Frequency | str | None,
    stub: bool | None,
    calendar: Calendar | str | None,
    adjuster: Adjuster | str | None,
) -> float: ...
