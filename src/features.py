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
# quote_signal is kept out too. Its meaning switches by month: in some months it rises with the price, in others
# it falls, and in August, November and December it carries no price information at all (see src/diagnose_quote.py
# and experiments/LOG.md, finding 8). Nov-Dec, the months we forecast, are in that dead regime.
QUOTE = {"quote_signal"}
MODEL_FEATURES = [f for f in FEATURES if f not in MARKET | QUOTE]


def quote_regime_by_day(df: pd.DataFrame) -> pd.DataFrame:
    """Per day, the slope of quote_signal on log(distance) across that day's loads (equipment as intercepts),
    and its correlation with nothing but inputs. Uses features only, never the target, so it can be computed on
    validation days too. Slope near -0.29 or +0.29: the signal is live (with opposite signs); near 0: dead."""
    rows = []
    for d, g in df.dropna(subset=["quote_signal"]).groupby("date"):
        X = np.c_[np.ones(len(g)), np.log(g.distance), g.equipment.eq("Flatbed"), g.equipment.eq("Reefer")].astype(float)
        b, *_ = np.linalg.lstsq(X, g.quote_signal.values, rcond=None)
        resid = g.quote_signal.values - X @ b
        rows.append({"date": d, "slope": float(b[1]), "resid_sd": float(resid.std()), "n": len(g)})
    out = pd.DataFrame(rows)
    out["regime"] = np.where(out.slope > 0.15, "rising", np.where(out.slope < -0.15, "falling", "dead"))
    return out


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


def build(df: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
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

    out["dow"] = out["date"].dt.dayofweek
    out["is_weekend"] = (out["dow"] >= 5).astype(int)
    d = out["date"].values[:, None]
    gaps = (HOLIDAYS.values[None, :] - d).astype("timedelta64[D]").astype(int)
    out["days_to_holiday"] = np.abs(gaps).min(axis=1).clip(max=14)
    return out


def matrix(df: pd.DataFrame) -> pd.DataFrame:
    return df[FEATURES].astype(float)
