from dataclasses import dataclass
from enum import Enum


class Reason(str, Enum):
    NOT_ENOUGH_DAYS = "NOT_ENOUGH_DAYS"
    NO_VARIATION = "NO_VARIATION"
    BAD_INPUT = "BAD_INPUT"


@dataclass(frozen=True)
class Withheld:
    reason: Reason


@dataclass(frozen=True)
class FeatureForecast:
    value: float            # mean of the next 7 days, in the units of the input
    low: float              # 80% range
    high: float
    usual: float            # mean of all present days up to today
    direction: "str | None"  # "more", "less" or None (say nothing)


@dataclass(frozen=True)
class Forecast:
    today: int              # index of the last day used
    features: tuple         # one FeatureForecast or Withheld per column
