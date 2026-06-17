from __future__ import annotations

import pandas as pd


def load_results(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    required = {"date", "home_team", "away_team", "home_score", "away_score", "tournament", "country", "neutral"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"results.csv missing columns: {sorted(missing)}")
    df = df.dropna(subset=["date", "home_team", "away_team", "home_score", "away_score"]).copy()
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    df["neutral"] = df["neutral"].astype(bool)
    return df.sort_values("date").reset_index(drop=True)


def match_result(home_score: int, away_score: int) -> int:
    if home_score > away_score:
        return 0
    if home_score == away_score:
        return 1
    return 2
