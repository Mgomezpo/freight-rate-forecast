"""Feature engineering. City names are not used directly: 12% of validation loads touch a city never seen
in training, so the model has to learn from geography (coordinates, distance, region) instead of names."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import haversine_mi

EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]

# US freight-relevant holidays covering the full train + forecast window (2025).
HOLIDAYS = pd.to_datetime([
    "2025-01-01", "2025-01-20", "2025-02-17", "2025-05-26", "2025-06-19", "2025-07-04",
    "2025-09-01", "2025-10-13", "2025-11-11", "2025-11-27", "2025-11-28", "2025-12-24",
    "2025-12-25", "2025-12-31",
])

FEATURES = [
    "distance", "log_distance", "crow_miles", "circuity",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "d_lat", "d_lon", "bearing_sin", "bearing_cos",
    "equipment_code", "weight", "weight_missing", "weight_was_negative",
    "market_index", "market_index_missing", "mi_day", "mi_day_dev", "mi_7d",
    "quote_signal",
    "dow", "is_weekend", "days_to_holiday",
]
CATEGORICAL = ["equipment_code"]

# Market features are built (for the report and diagnostics) but NOT used by the model: forward-in-time CV
# showed they bias predictions by about -3.5% once the market index drifts (see experiments/LOG.md, finding 4).
MARKET = {"market_index", "mi_day", "mi_day_dev", "mi_7d", "market_index_missing"}
MODEL_FEATURES = [f for f in FEATURES if f not in MARKET]


def market_calendar(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Daily market level = mean market_index of every load on that date, across all files.

    Uses features only (never the target), so it is safe to include validation rows: it is information
    that would be known on the day of the load. It also fills the market level for the December chart rows,
    which ship without market_index.
    """
    allrows = pd.concat([f[["date", "market_index"]] for f in frames if "market_index" in f])
    cal = allrows.groupby("date")["market_index"].mean().rename("mi_day").to_frame()
    full = pd.date_range(cal.index.min(), cal.index.max(), freq="D")
    cal = cal.reindex(full).interpolate(limit_direction="both")
    cal["mi_7d"] = cal["mi_day"].rolling(7, min_periods=1).mean()  # trailing week: no look-ahead
    cal.index.name = "date"
    return cal


def build(df: pd.DataFrame, calendar: pd.DataFrame, quote_fill: float | None = None) -> pd.DataFrame:
    out = df.copy()
    if "market_index" not in out:
        out["market_index"] = np.nan
        out["market_index_missing"] = 1
    if "quote_signal" not in out:
        out["quote_signal"] = np.nan
    if "weight_missing" not in out:
        out["weight_missing"] = out["weight"].isna().astype(int)
        out["weight_was_negative"] = 0

    out["log_distance"] = np.log(out["distance"])
    out["crow_miles"] = haversine_mi(out.pickup_lat, out.pickup_lon, out.delivery_lat, out.delivery_lon)
    out["circuity"] = out["distance"] / out["crow_miles"].clip(lower=1)
    out["d_lat"] = out.delivery_lat - out.pickup_lat
    out["d_lon"] = out.delivery_lon - out.pickup_lon
    bearing = np.arctan2(out["d_lat"], out["d_lon"])
    out["bearing_sin"], out["bearing_cos"] = np.sin(bearing), np.cos(bearing)
    out["equipment_code"] = pd.Categorical(out["equipment"], categories=EQUIPMENT).codes

    out = out.join(calendar, on="date")
    out["market_index"] = out["market_index"].fillna(out["mi_day"])
    out["mi_day_dev"] = out["market_index"] - out["mi_day"]
    if quote_fill is not None:
        out["quote_signal"] = out["quote_signal"].fillna(quote_fill)

    out["dow"] = out["date"].dt.dayofweek
    out["is_weekend"] = (out["dow"] >= 5).astype(int)
    d = out["date"].values[:, None]
    gaps = (HOLIDAYS.values[None, :] - d).astype("timedelta64[D]").astype(int)
    out["days_to_holiday"] = np.abs(gaps).min(axis=1).clip(max=14)
    return out


def matrix(df: pd.DataFrame) -> pd.DataFrame:
    return df[FEATURES].astype(float)
