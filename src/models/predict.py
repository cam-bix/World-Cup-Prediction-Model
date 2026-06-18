from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.config import MODELS_DIR, PROCESSED_DIR


def build_fixture_features(home_team: str, away_team: str, neutral: bool, snapshot: pd.DataFrame) -> pd.DataFrame:
    home_row = snapshot[snapshot["team"] == home_team]
    away_row = snapshot[snapshot["team"] == away_team]
    if home_row.empty or away_row.empty:
        missing = home_team if home_row.empty else away_team
        raise ValueError(f"No team snapshot found for {missing}. Rebuild features after downloading data.")
    home = home_row.iloc[0].to_dict()
    away = away_row.iloc[0].to_dict()
    row = {"neutral": int(neutral)}
    for key, value in home.items():
        if key != "team" and isinstance(value, (int, float)):
            row[f"home_{key}"] = value
    for key, value in away.items():
        if key != "team" and isinstance(value, (int, float)):
            row[f"away_{key}"] = value
    for key, value in list(row.items()):
        if key.startswith("home_"):
            away_key = "away_" + key[len("home_"):]
            if away_key in row:
                row[f"diff_{key[len('home_'):]}"] = value - row[away_key]
    return pd.DataFrame([row])


def predict_match(home_team: str, away_team: str, neutral: bool = True, model_path: Path = MODELS_DIR / "match_outcome_model.joblib") -> dict[str, float]:
    bundle = joblib.load(model_path)
    snapshot = pd.read_csv(PROCESSED_DIR / "team_snapshot.csv")
    features = build_fixture_features(home_team, away_team, neutral, snapshot)
    features = features.reindex(columns=bundle["feature_columns"], fill_value=0.0)
    proba = bundle["model"].predict_proba(features)[0]
    return dict(zip(bundle["label_order"], map(float, proba)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict one international match.")
    parser.add_argument("home_team")
    parser.add_argument("away_team")
    parser.add_argument("--neutral", action="store_true", default=False)
    args = parser.parse_args()
    print(predict_match(args.home_team, args.away_team, neutral=args.neutral))


if __name__ == "__main__":
    main()
