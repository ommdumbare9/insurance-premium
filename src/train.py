"""Train and compare baseline models.

    python -m src.train

TODO: hyperparameter tuning, save metadata, handle class imbalance.
"""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .config import (CATEGORICAL_FEATURES, DATA_PATH, MODEL_PATH, NUMERIC_FEATURES,
                     RANDOM_STATE, RAW_FEATURES, TARGET)
from .features import add_features


def build_pipeline(estimator) -> Pipeline:
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("features", FunctionTransformer(add_features)),
        ("preprocess", pre),
        ("model", estimator),
    ])


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    X, y = df[RAW_FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
    }
    scores = {}
    for name, est in candidates.items():
        scores[name] = cross_val_score(build_pipeline(est), X_train, y_train,
                                       cv=5, scoring="f1_macro").mean()
        print(f"{name:22s} CV macro-F1: {scores[name]:.4f}")

    best = max(scores, key=scores.get)
    model = build_pipeline(candidates[best]).fit(X_train, y_train)
    print(f"\nBest: {best}\n")
    print(classification_report(y_test, model.predict(X_test)))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Saved model -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
