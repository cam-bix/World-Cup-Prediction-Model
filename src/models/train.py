from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import MODELS_DIR, PROCESSED_DIR, RANDOM_SEED, REPORTS_DIR

NON_FEATURE_COLUMNS = {"date", "home_team", "away_team", "tournament", "target", "goal_diff"}


def _optional_models() -> list[tuple[str, object]]:
    models = []
    try:
        from xgboost import XGBClassifier

        models.append(
            (
                "xgboost",
                XGBClassifier(
                    objective="multi:softprob",
                    eval_metric="mlogloss",
                    n_estimators=250,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    random_state=RANDOM_SEED,
                ),
            )
        )
    except Exception:
        pass
    try:
        from lightgbm import LGBMClassifier

        models.append(
            (
                "lightgbm",
                LGBMClassifier(
                    objective="multiclass",
                    n_estimators=300,
                    learning_rate=0.04,
                    random_state=RANDOM_SEED,
                    verbose=-1,
                ),
            )
        )
    except Exception:
        pass
    return models


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NON_FEATURE_COLUMNS and pd.api.types.is_numeric_dtype(df[c])]


def _pipeline(model: object, scale: bool = False) -> Pipeline:
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


def candidate_models() -> dict[str, Pipeline]:
    models = {
        "logistic_regression": _pipeline(
            LogisticRegression(max_iter=1500, class_weight="balanced", random_state=RANDOM_SEED),
            scale=True,
        ),
        "random_forest": _pipeline(
            RandomForestClassifier(
                n_estimators=350,
                min_samples_leaf=3,
                class_weight="balanced",
                n_jobs=-1,
                random_state=RANDOM_SEED,
            )
        ),
        "gradient_boosting": _pipeline(GradientBoostingClassifier(random_state=RANDOM_SEED)),
    }
    for name, model in _optional_models():
        models[name] = _pipeline(model)
    estimators = [(name, model) for name, model in models.items() if name in {"logistic_regression", "random_forest", "gradient_boosting", "xgboost", "lightgbm"}]
    models["ensemble"] = VotingClassifier(estimators=estimators, voting="soft", n_jobs=-1)
    return models


def evaluate_model(name: str, model: object, x_train: pd.DataFrame, y_train: pd.Series, x_test: pd.DataFrame, y_test: pd.Series) -> dict:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    scoring = {"accuracy": "accuracy", "neg_log_loss": "neg_log_loss", "roc_auc_ovr": "roc_auc_ovr"}
    cv_result = cross_validate(model, x_train, y_train, cv=cv, scoring=scoring, n_jobs=-1, error_score="raise")
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)
    predictions = np.argmax(probabilities, axis=1)
    return {
        "model": name,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "log_loss": float(log_loss(y_test, probabilities, labels=[0, 1, 2])),
        "roc_auc_ovr": float(roc_auc_score(y_test, probabilities, multi_class="ovr")),
        "cv_accuracy_mean": float(np.mean(cv_result["test_accuracy"])),
        "cv_log_loss_mean": float(-np.mean(cv_result["test_neg_log_loss"])),
        "cv_roc_auc_ovr_mean": float(np.mean(cv_result["test_roc_auc_ovr"])),
    }


def train_all(features_path: Path = PROCESSED_DIR / "match_features.csv") -> tuple[Path, Path]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(features_path, parse_dates=["date"])
    df = df[df["date"] >= "1993-01-01"].copy()
    cols = feature_columns(df)
    x = df[cols]
    y = df["target"].astype(int)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, stratify=y, random_state=RANDOM_SEED)

    reports = []
    fitted = {}
    for name, model in candidate_models().items():
        try:
            reports.append(evaluate_model(name, model, x_train, y_train, x_test, y_test))
            fitted[name] = model
        except Exception as exc:
            reports.append({"model": name, "error": str(exc)})

    report_df = pd.DataFrame(reports)
    report_path = REPORTS_DIR / "model_evaluation.csv"
    report_df.to_csv(report_path, index=False)
    valid = report_df.dropna(subset=["log_loss"])
    best_name = str(valid.sort_values("log_loss").iloc[0]["model"])
    best_model = fitted[best_name]
    best_model.fit(x, y)
    bundle = {"model": best_model, "feature_columns": cols, "label_order": ["home_win", "draw", "away_win"], "best_model": best_name}
    model_path = MODELS_DIR / "match_outcome_model.joblib"
    joblib.dump(bundle, model_path)
    (REPORTS_DIR / "best_model.json").write_text(json.dumps({"best_model": best_name}, indent=2), encoding="utf-8")
    return model_path, report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train match outcome models.")
    parser.add_argument("--features", type=Path, default=PROCESSED_DIR / "match_features.csv")
    args = parser.parse_args()
    model_path, report_path = train_all(args.features)
    print(model_path)
    print(report_path)


if __name__ == "__main__":
    main()
