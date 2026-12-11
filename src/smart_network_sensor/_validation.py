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
    if "Date" in required and not isinstance(alerts.schema["Date"], pl.Datetime):
        msg = f"alerts['Date'] must have a datetime dtype, got {alerts.schema['Date']}"
        raise ValueError(msg)


def _normalize_string_series(series: pl.Series, name: str) -> pl.Series:
    if series.dtype == pl.Object:
        return pl.Series(
            name,
            [None if is_missing(v) else str(v) for v in series.to_list()],
            dtype=pl.String,
        )
    if series.dtype.is_float():
        return series.fill_nan(None).cast(pl.String).alias(name)
    return series.cast(pl.String).alias(name)


def normalize_signature_keys(alerts: pl.DataFrame) -> pl.Series:
    """Return collision-free canonical signature keys (``SID`` for GID 1, ``GID:SID`` otherwise).

    Standard Snort/Suricata rules use ``GID == "1"`` and keep compact bare ``SID`` keys
    (e.g., ``"2003"``). Preprocessor and decoder alerts (``GID != "1"``) are prefixed as
    ``"<GID>:<SID>"`` (e.g., ``"124:4"`` vs. ``"129:4"``) so distinct generators sharing
    a numeric SID never collide.
    """
    sids = _normalize_string_series(alerts["SID"], "SID")
    if "GID" not in alerts.columns:
        return sids
    gids = _normalize_string_series(alerts["GID"], "GID")
    return pl.DataFrame({"GID": gids, "SID": sids}).select(
        pl.when(
            pl.col("SID").is_not_null()
            & pl.col("GID").is_not_null()
            & (pl.col("GID") != "")
            & (pl.col("GID") != "1")
            & ~pl.col("SID").str.contains(":", literal=True)
        )
        .then(pl.col("GID") + pl.lit(":") + pl.col("SID"))
        .otherwise(pl.col("SID"))
        .alias("SID")
    )["SID"]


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
