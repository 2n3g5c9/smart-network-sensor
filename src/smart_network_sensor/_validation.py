"""Shared validation and utility helpers for smart_network_sensor."""

import math
from collections.abc import Sequence
from typing import Final, Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray

type Frequency = Literal["D", "h"]

VALID_FREQUENCIES: Final[tuple[Frequency, ...]] = ("D", "h")
POLARS_FREQ: Final[dict[Frequency, str]] = {"D": "1d", "h": "1h"}


def validate_positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        msg = f"{name} must be an integer >= 1, got {value!r}"
        raise ValueError(msg)


def validate_non_negative_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        msg = f"{name} must be an integer >= 0, got {value!r}"
        raise ValueError(msg)


def validate_positive_float(value: float, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value <= 0.0
    ):
        msg = f"{name} must be a finite number > 0, got {value!r}"
        raise ValueError(msg)


def validate_non_negative_float(value: float, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value < 0.0
    ):
        msg = f"{name} must be a finite non-negative number, got {value!r}"
        raise ValueError(msg)


def validate_probability(value: float, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or not 0.0 < float(value) < 1.0
    ):
        msg = f"{name} must be a finite probability strictly in (0, 1), got {value!r}"
        raise ValueError(msg)


def validate_frequency(freq: Frequency) -> None:
    if freq not in VALID_FREQUENCIES:
        msg = f"freq must be one of {VALID_FREQUENCIES}, got {freq!r}"
        raise ValueError(msg)


def validate_alerts_frame(
    alerts: pl.DataFrame,
    required: Sequence[str],
    *,
    require_non_empty: bool = False,
) -> None:
    if require_non_empty and alerts.is_empty():
        msg = "alerts must not be empty"
        raise ValueError(msg)
    missing = [col for col in required if col not in alerts.columns]
    if missing:
        msg = f"alerts is missing required columns: {', '.join(missing)}"
        raise ValueError(msg)
    if (require_non_empty or not alerts.is_empty()) and not isinstance(
        alerts.schema["Date"], pl.Datetime
    ):
        msg = f"alerts['Date'] must have a datetime dtype, got {alerts.schema['Date']}"
        raise ValueError(msg)


def validate_datetime_column(
    frame: pl.DataFrame,
    name: str,
    *,
    strict_monotonic: bool = True,
) -> pl.Series:
    if "Date" not in frame.columns or not isinstance(frame.schema["Date"], pl.Datetime):
        actual_dtype = frame.schema.get("Date", "missing")
        msg = f"{name} must contain a Datetime 'Date' column, got {actual_dtype}"
        raise TypeError(msg)
    dates = frame["Date"]
    if strict_monotonic and (
        dates.null_count() > 0 or not dates.is_sorted() or dates.n_unique() != len(dates)
    ):
        msg = (
            f"{name} 'Date' column must be strictly increasing without duplicate or null timestamps"
        )
        raise ValueError(msg)
    return dates


def is_missing(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, float | np.floating):
        return math.isnan(float(value))
    if isinstance(value, np.datetime64 | np.timedelta64):
        return bool(np.isnat(value))
    return False


def truncate_text(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    if max_len <= 1:
        return text[:max_len]
    trimmed = text[: max_len - 1].rstrip(" .,:;-")
    if not trimmed:
        trimmed = text[: max_len - 1].rstrip()
    return f"{trimmed}…"


def with_date_column(
    dates: pl.Series,
    values: NDArray[np.float64],
    columns: Sequence[str],
) -> pl.DataFrame:
    return pl.concat(
        [dates.alias("Date").to_frame(), pl.from_numpy(values, schema=list(columns))],
        how="horizontal",
    )
