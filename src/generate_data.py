"""Generate a reproducible synthetic insurance dataset.

No real customer data is committed to the repo. The label is produced from a
noisy risk score so that the ML models have realistic (not perfect) signal.

    python -m src.generate_data --rows 5000
"""
import argparse

import numpy as np
import pandas as pd

from .config import DATA_PATH, OCCUPATIONS, RANDOM_STATE, TIER_1_CITIES, TIER_2_CITIES

TIER_3_CITIES = ["Guwahati", "Dehradun", "Raipur", "Mysore", "Agra", "Jodhpur", "Shimla"]


def generate(n: int = 5000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cities = TIER_1_CITIES + TIER_2_CITIES + TIER_3_CITIES
    city_p = np.array([4] * len(TIER_1_CITIES) + [2] * len(TIER_2_CITIES) + [1] * len(TIER_3_CITIES), float)
    city_p /= city_p.sum()

    age = rng.integers(18, 80, n)
    height = np.clip(rng.normal(1.68, 0.09, n), 1.45, 2.0).round(2)
    bmi_target = np.clip(rng.normal(25.5, 4.5, n), 16, 42)
    weight = (bmi_target * height**2).round(1)
    income = np.clip(rng.lognormal(2.3, 0.8, n), 1, 80).round(1)
    smoker = rng.random(n) < 0.22
    city = rng.choice(cities, n, p=city_p)
    occupation = rng.choice(OCCUPATIONS, n, p=[.08, .12, .07, .15, .13, .05, .40])

    bmi = weight / height**2
    score = (
        0.045 * (age - 18)
        + 1.6 * smoker
        + 0.12 * np.clip(bmi - 25, 0, None)
        + 0.5 * np.isin(city, TIER_1_CITIES)
        + 0.35 * np.isin(occupation, ["retired", "unemployed"])
        + 0.20 * (income > 25)
        + rng.normal(0, 0.55, n)
    )
    q1, q2 = np.quantile(score, [0.40, 0.75])
    label = np.where(score < q1, "Low", np.where(score < q2, "Medium", "High"))

    return pd.DataFrame({
        "age": age, "weight": weight, "height": height, "income_lpa": income,
        "smoker": smoker, "city": city, "occupation": occupation,
        "insurance_premium_category": label,
    })


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=5000)
    args = ap.parse_args()
    df = generate(args.rows)
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    print(f"Wrote {len(df)} rows -> {DATA_PATH}")
