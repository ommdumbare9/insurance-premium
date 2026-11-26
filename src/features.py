"""Feature engineering shared by training and the API (single source of truth)."""
import pandas as pd

from .config import RAW_FEATURES, TIER_1_CITIES, TIER_2_CITIES


def _age_group(age: int) -> str:
    if age < 25:
        return "young"
    if age < 45:
        return "adult"
    if age < 60:
        return "middle_aged"
    return "senior"


def _lifestyle_risk(smoker: bool, bmi: float) -> str:
    if smoker and bmi > 30:
        return "high"
    if smoker or bmi > 27:
        return "medium"
    return "low"


def _city_tier(city: str) -> int:
    if city in TIER_1_CITIES:
        return 1
    if city in TIER_2_CITIES:
        return 2
    return 3


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with engineered features appended."""
    out = df[RAW_FEATURES].copy()
    out["city"] = out["city"].astype(str).str.strip().str.title()
    out["bmi"] = out["weight"] / (out["height"] ** 2)
    out["age_group"] = out["age"].apply(_age_group)
    out["lifestyle_risk"] = [
        _lifestyle_risk(s, b) for s, b in zip(out["smoker"], out["bmi"])
    ]
    out["city_tier"] = out["city"].apply(_city_tier).astype(str)
    return out
