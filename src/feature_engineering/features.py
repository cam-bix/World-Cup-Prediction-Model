from __future__ import annotations

import argparse
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, RAW_DIR
from src.preprocessing.clean import load_results, match_result

CONFEDERATION = {
    "Argentina": "CONMEBOL", "Brazil": "CONMEBOL", "Uruguay": "CONMEBOL", "Colombia": "CONMEBOL",
    "Chile": "CONMEBOL", "Ecuador": "CONMEBOL", "Paraguay": "CONMEBOL", "Peru": "CONMEBOL",
    "Bolivia": "CONMEBOL", "Venezuela": "CONMEBOL",
    "England": "UEFA", "France": "UEFA", "Germany": "UEFA", "Spain": "UEFA", "Portugal": "UEFA",
    "Netherlands": "UEFA", "Belgium": "UEFA", "Croatia": "UEFA", "Italy": "UEFA", "Switzerland": "UEFA",
    "Denmark": "UEFA", "Poland": "UEFA", "Serbia": "UEFA", "Wales": "UEFA", "Scotland": "UEFA",
    "United States": "CONCACAF", "Mexico": "CONCACAF", "Canada": "CONCACAF", "Costa Rica": "CONCACAF",
    "Panama": "CONCACAF", "Jamaica": "CONCACAF", "Honduras": "CONCACAF",
    "Morocco": "CAF", "Senegal": "CAF", "Ghana": "CAF", "Cameroon": "CAF", "Tunisia": "CAF",
    "Nigeria": "CAF", "Egypt": "CAF", "Algeria": "CAF", "South Africa": "CAF", "Ivory Coast": "CAF",
    "Japan": "AFC", "South Korea": "AFC", "Iran": "AFC", "Saudi Arabia": "AFC", "Australia": "AFC",
    "Qatar": "AFC", "Iraq": "AFC", "United Arab Emirates": "AFC", "China PR": "AFC",
    "New Zealand": "OFC",
}


def _team_state() -> dict:
    return {
        "elo": 1500.0,
        "matches": 0,
        "wins": 0,
        "draws": 0,
        "losses": 0,
        "gf": 0,
        "ga": 0,
        "world_cup_matches": 0,
        "world_cup_wins": 0,
        "recent": deque(maxlen=20),
        "home": deque(maxlen=50),
        "away": deque(maxlen=50),
        "neutral": deque(maxlen=50),
    }


def _result_points(gf: int, ga: int) -> float:
    if gf > ga:
        return 1.0
    if gf == ga:
        return 0.5
    return 0.0


def _elo_expected(elo_a: float, elo_b: float, home_advantage: float = 0.0) -> float:
    return 1.0 / (1.0 + 10.0 ** (-((elo_a + home_advantage) - elo_b) / 400.0))


def _goal_multiplier(goal_diff: int) -> float:
    margin = abs(goal_diff)
    if margin <= 1:
        return 1.0
    if margin == 2:
        return 1.5
    return (11.0 + margin) / 8.0


def _match_k(tournament: str) -> float:
    tournament = tournament.lower()
    if "fifa world cup" == tournament:
        return 60.0
    if "qualification" in tournament:
        return 35.0
    if any(token in tournament for token in ["uefa euro", "copa america", "african cup", "asian cup", "gold cup"]):
        return 45.0
    if "friendly" in tournament:
        return 20.0
    return 30.0


def _rolling_stats(state: dict, prefix: str) -> dict[str, float]:
    matches = max(state["matches"], 1)
    features = {
        f"{prefix}_elo": state["elo"],
        f"{prefix}_estimated_fifa_rank": 1.0 / max(state["elo"], 1.0),
        f"{prefix}_matches": state["matches"],
        f"{prefix}_win_pct": state["wins"] / matches,
        f"{prefix}_draw_pct": state["draws"] / matches,
        f"{prefix}_goals_for_avg": state["gf"] / matches,
        f"{prefix}_goals_against_avg": state["ga"] / matches,
        f"{prefix}_world_cup_win_pct": state["world_cup_wins"] / max(state["world_cup_matches"], 1),
    }
    recent = list(state["recent"])
    for window in (5, 10, 20):
        sample = recent[-window:]
        denom = max(len(sample), 1)
        features[f"{prefix}_form_{window}"] = sum(item["points"] for item in sample) / (3.0 * denom)
        features[f"{prefix}_gf_last_{window}"] = sum(item["gf"] for item in sample) / denom
        features[f"{prefix}_ga_last_{window}"] = sum(item["ga"] for item in sample) / denom
    for venue in ("home", "away", "neutral"):
        sample = list(state[venue])
        denom = max(len(sample), 1)
        features[f"{prefix}_{venue}_points_pct"] = sum(item["points"] for item in sample) / (3.0 * denom)
    return features


def _confed_strength(team: str, confed_points: dict[str, list[float]]) -> float:
    confed = CONFEDERATION.get(team, "OTHER")
    values = confed_points.get(confed, [])
    return float(np.mean(values)) if values else 0.45


def _head_to_head(h2h: dict[tuple[str, str], list[float]], home: str, away: str) -> tuple[float, float, float]:
    key = tuple(sorted((home, away)))
    values = h2h.get(key, [])
    if not values:
        return 0.5, 0.5, 0.0
    signed = []
    for team_a, score in values:
        signed.append(score if team_a == home else 1.0 - score)
    return float(np.mean(signed)), float(np.mean([1.0 - v for v in signed])), float(len(values))


def build_match_features(results: pd.DataFrame) -> pd.DataFrame:
    states = defaultdict(_team_state)
    h2h: dict[tuple[str, str], list[tuple[str, float]]] = defaultdict(list)
    confed_points: dict[str, list[float]] = defaultdict(list)
    rows = []

    for _, match in results.iterrows():
        home = match["home_team"]
        away = match["away_team"]
        home_state = states[home]
        away_state = states[away]
        home_h2h, away_h2h, h2h_count = _head_to_head(h2h, home, away)
        row = {
            "date": match["date"],
            "home_team": home,
            "away_team": away,
            "tournament": match["tournament"],
            "neutral": int(match["neutral"]),
            "target": match_result(match["home_score"], match["away_score"]),
            "goal_diff": match["home_score"] - match["away_score"],
            "home_confed_strength": _confed_strength(home, confed_points),
            "away_confed_strength": _confed_strength(away, confed_points),
            "home_h2h_score": home_h2h,
            "away_h2h_score": away_h2h,
            "h2h_matches": h2h_count,
        }
        row.update(_rolling_stats(home_state, "home"))
        row.update(_rolling_stats(away_state, "away"))
        for name in list(row):
            if name.startswith("home_"):
                away_name = "away_" + name[len("home_"):]
                if away_name in row and isinstance(row[name], (int, float, np.number)):
                    row[f"diff_{name[len('home_'):]}"] = row[name] - row[away_name]
        rows.append(row)

        home_points = _result_points(match["home_score"], match["away_score"])
        away_points = _result_points(match["away_score"], match["home_score"])
        expected_home = _elo_expected(home_state["elo"], away_state["elo"], 0 if match["neutral"] else 75)
        change = _match_k(match["tournament"]) * _goal_multiplier(row["goal_diff"]) * (home_points - expected_home)
        home_state["elo"] += change
        away_state["elo"] -= change

        for team, state, gf, ga, points, venue in (
            (home, home_state, match["home_score"], match["away_score"], home_points, "neutral" if match["neutral"] else "home"),
            (away, away_state, match["away_score"], match["home_score"], away_points, "neutral" if match["neutral"] else "away"),
        ):
            state["matches"] += 1
            state["wins"] += int(points == 1.0)
            state["draws"] += int(points == 0.5)
            state["losses"] += int(points == 0.0)
            state["gf"] += int(gf)
            state["ga"] += int(ga)
            if match["tournament"] == "FIFA World Cup":
                state["world_cup_matches"] += 1
                state["world_cup_wins"] += int(points == 1.0)
            item = {"gf": int(gf), "ga": int(ga), "points": 3.0 if points == 1.0 else 1.0 if points == 0.5 else 0.0}
            state["recent"].append(item)
            state[venue].append(item)
            confed_points[CONFEDERATION.get(team, "OTHER")].append(item["points"] / 3.0)

        key = tuple(sorted((home, away)))
        h2h[key].append((home, home_points))

    features = pd.DataFrame(rows)
    return features.replace([np.inf, -np.inf], np.nan)


def latest_team_snapshot(features: pd.DataFrame) -> pd.DataFrame:
    home_cols = [c for c in features.columns if c.startswith("home_")]
    away_cols = [c for c in features.columns if c.startswith("away_")]
    records = []
    for _, row in features.sort_values("date").iterrows():
        records.append({"team": row["home_team"], **{c[len("home_"):]: row[c] for c in home_cols if c not in {"home_team"}}})
        records.append({"team": row["away_team"], **{c[len("away_"):]: row[c] for c in away_cols if c not in {"away_team"}}})
    snapshot = pd.DataFrame(records).drop_duplicates("team", keep="last")
    return snapshot.reset_index(drop=True)


def build_and_save(raw_dir: Path = RAW_DIR, processed_dir: Path = PROCESSED_DIR) -> tuple[Path, Path]:
    processed_dir.mkdir(parents=True, exist_ok=True)
    results = load_results(str(raw_dir / "results.csv"))
    features = build_match_features(results)
    match_path = processed_dir / "match_features.csv"
    snapshot_path = processed_dir / "team_snapshot.csv"
    features.to_csv(match_path, index=False)
    latest_team_snapshot(features).to_csv(snapshot_path, index=False)
    return match_path, snapshot_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build match-level football features.")
    parser.parse_args()
    match_path, snapshot_path = build_and_save()
    print(match_path)
    print(snapshot_path)


if __name__ == "__main__":
    main()
