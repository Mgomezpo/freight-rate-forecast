"""Loading and cleaning. Every rule here is a data-quality finding from EDA (see experiments/LOG.md)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EARTH_RADIUS_MI = 3958.8

# Rate-per-mile ratio to a robust per-segment reference outside this band is treated as a corrupted label.
# EDA shows two clean clusters of bad labels: x0.2-0.45 and x2.5-4.5 of the expected rate; real rates sit within ~x0.7-1.4.
LABEL_RATIO_BAND = (0.55, 1.8)


def haversine_mi(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_MI * np.arcsin(np.sqrt(h))


def load(name: str) -> pd.DataFrame:
    df = pd.read_csv(DATA / name)
    df["date"] = pd.to_datetime(df["date"])
    return df


def clean_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Fixes that apply to any row, labeled or not. Never looks at the target."""
    out = df.copy()
    # 1. Negative weights are sign errors: the absolute values match the normal weight distribution (5k-47.5k lb).
    out["weight_was_negative"] = (out["weight"] < 0).astype(int)
    out["weight"] = out["weight"].abs()
    # 2. Missing weight stays NaN (the boosters route it); the flag keeps the signal.
    out["weight_missing"] = out["weight"].isna().astype(int)
    # 3. Missing market_index: flagged here, imputed with the same-day market level in features.py.
    out["market_index_missing"] = out["market_index"].isna().astype(int) if "market_index" in out else 1
    return out


def flag_bad_labels(df: pd.DataFrame) -> pd.Series:
    """True where posted_rate looks corrupted (unit/entry errors), judged against a robust segment reference.

    Reference = median rate-per-mile of the same equipment and distance decile. Only used to drop rows
    from training; validation rows are never filtered.
    """
    rpm = df["posted_rate"] / df["distance"]
    band = pd.qcut(df["distance"], 10, labels=False, duplicates="drop")
    ref = rpm.groupby([df["equipment"], band]).transform("median")
    ratio = rpm / ref
    lo, hi = LABEL_RATIO_BAND
    return (ratio < lo) | (ratio > hi)
