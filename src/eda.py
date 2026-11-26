"""Exploratory data analysis. Saves figures to reports/figures/.

    python -m src.eda
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .config import CLASSES, DATA_PATH, FIGURES_DIR, TARGET
from .features import add_features


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(DATA_PATH)
    df = add_features(raw)
    df[TARGET] = raw[TARGET]
    sns.set_theme(style="whitegrid")

    print("Shape:", raw.shape)
    print("\nMissing values:\n", raw.isna().sum())
    print("\nDescribe:\n", raw.describe().round(2))
    print("\nClass balance:\n", raw[TARGET].value_counts(normalize=True).round(3))

    # 1. Target distribution
    plt.figure(figsize=(5, 4))
    sns.countplot(data=df, x=TARGET, order=CLASSES)
    plt.title("Premium category distribution")
    plt.tight_layout(); plt.savefig(FIGURES_DIR / "target_distribution.png", dpi=120); plt.close()

    # 2. Numeric features by class
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col in zip(axes, ["age", "bmi", "income_lpa"]):
        sns.boxplot(data=df, x=TARGET, y=col, order=CLASSES, ax=ax)
        ax.set_title(f"{col} by category")
    plt.tight_layout(); plt.savefig(FIGURES_DIR / "numeric_by_class.png", dpi=120); plt.close()

    # 3. Categorical features vs class
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for ax, col in zip(axes, ["smoker", "lifestyle_risk", "city_tier"]):
        (pd.crosstab(df[col], df[TARGET], normalize="index")[CLASSES]
           .plot(kind="bar", stacked=True, ax=ax, rot=0))
        ax.set_title(f"{col} vs category"); ax.set_ylabel("share")
    plt.tight_layout(); plt.savefig(FIGURES_DIR / "categorical_vs_class.png", dpi=120); plt.close()

    # 4. Correlation heatmap (numeric)
    plt.figure(figsize=(5, 4))
    sns.heatmap(df[["age", "bmi", "income_lpa", "weight", "height"]].corr(),
                annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Correlation"); plt.tight_layout()
    plt.savefig(FIGURES_DIR / "correlation.png", dpi=120); plt.close()
    print(f"\nSaved figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
