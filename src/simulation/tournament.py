from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import RANDOM_SEED, REPORTS_DIR
from src.models.predict import predict_match

DEFAULT_GROUPS_2022 = {
    "A": ["Qatar", "Ecuador", "Senegal", "Netherlands"],
    "B": ["England", "Iran", "United States", "Wales"],
    "C": ["Argentina", "Saudi Arabia", "Mexico", "Poland"],
    "D": ["France", "Australia", "Denmark", "Tunisia"],
    "E": ["Spain", "Costa Rica", "Germany", "Japan"],
    "F": ["Belgium", "Canada", "Morocco", "Croatia"],
    "G": ["Brazil", "Serbia", "Switzerland", "Cameroon"],
    "H": ["Portugal", "Ghana", "Uruguay", "South Korea"],
}

ROUND_OF_16 = [("A", 0, "B", 1), ("C", 0, "D", 1), ("E", 0, "F", 1), ("G", 0, "H", 1),
               ("B", 0, "A", 1), ("D", 0, "C", 1), ("F", 0, "E", 1), ("H", 0, "G", 1)]


def _probability_cache(groups: dict[str, list[str]]) -> dict[tuple[str, str], dict[str, float]]:
    teams = [team for members in groups.values() for team in members]
    cache = {}
    for home, away in combinations(teams, 2):
        cache[(home, away)] = predict_match(home, away, neutral=True)
        reverse = predict_match(away, home, neutral=True)
        cache[(away, home)] = reverse
    return cache


def _sample_match(home: str, away: str, rng: np.random.Generator, cache: dict[tuple[str, str], dict[str, float]], knockout: bool = False) -> tuple[int, int]:
    probabilities = cache[(home, away)]
    p = np.array([probabilities["home_win"], probabilities["draw"], probabilities["away_win"]], dtype=float)
    p = p / p.sum()
    result = int(rng.choice([0, 1, 2], p=p))
    if knockout and result == 1:
        win_probs = np.array([p[0], p[2]], dtype=float)
        win_probs = win_probs / win_probs.sum()
        result = 0 if rng.random() < win_probs[0] else 2
    if result == 0:
        return 3, 0
    if result == 1:
        return 1, 1
    return 0, 3


def _rank_group(table: dict[str, dict], rng: np.random.Generator) -> list[str]:
    rows = []
    for team, stats in table.items():
        rows.append((team, stats["pts"], stats["gf"] - stats["ga"], stats["gf"], rng.random()))
    rows.sort(key=lambda item: (item[1], item[2], item[3], item[4]), reverse=True)
    return [item[0] for item in rows]


def _simulate_group(teams: list[str], rng: np.random.Generator, cache: dict[tuple[str, str], dict[str, float]]) -> list[str]:
    table = {team: {"pts": 0, "gf": 0, "ga": 0} for team in teams}
    for home, away in combinations(teams, 2):
        hp, ap = _sample_match(home, away, rng, cache)
        if hp == 3:
            hg, ag = 1, 0
        elif ap == 3:
            hg, ag = 0, 1
        else:
            hg, ag = 0, 0
        table[home]["pts"] += hp
        table[away]["pts"] += ap
        table[home]["gf"] += hg
        table[home]["ga"] += ag
        table[away]["gf"] += ag
        table[away]["ga"] += hg
    return _rank_group(table, rng)


def _knockout_winner(team_a: str, team_b: str, rng: np.random.Generator, cache: dict[tuple[str, str], dict[str, float]]) -> str:
    hp, ap = _sample_match(team_a, team_b, rng, cache, knockout=True)
    return team_a if hp > ap else team_b


def simulate_once(groups: dict[str, list[str]], rng: np.random.Generator, cache: dict[tuple[str, str], dict[str, float]]) -> dict[str, str | list[str]]:
    standings = {group: _simulate_group(teams, rng, cache) for group, teams in groups.items()}
    advanced = [team for ranking in standings.values() for team in ranking[:2]]
    r16 = [_knockout_winner(standings[g1][i1], standings[g2][i2], rng, cache) for g1, i1, g2, i2 in ROUND_OF_16]
    qf = [_knockout_winner(r16[i], r16[i + 1], rng, cache) for i in range(0, 8, 2)]
    sf = [_knockout_winner(qf[i], qf[i + 1], rng, cache) for i in range(0, 4, 2)]
    final = _knockout_winner(sf[0], sf[1], rng, cache)
    return {"advanced": advanced, "quarter_finalists": r16, "semi_finalists": qf, "finalists": sf, "winner": final}


def run_simulations(n_simulations: int = 100_000, groups: dict[str, list[str]] | None = None, seed: int = RANDOM_SEED) -> pd.DataFrame:
    groups = groups or DEFAULT_GROUPS_2022
    teams = [team for members in groups.values() for team in members]
    counts = {team: defaultdict(int) for team in teams}
    rng = np.random.default_rng(seed)
    cache = _probability_cache(groups)
    for _ in range(n_simulations):
        result = simulate_once(groups, rng, cache)
        for team in result["advanced"]:
            counts[team]["advancing_from_groups"] += 1
        for team in result["quarter_finalists"]:
            counts[team]["reaching_quarter_finals"] += 1
        for team in result["semi_finalists"]:
            counts[team]["reaching_semi_finals"] += 1
        for team in result["finalists"]:
            counts[team]["reaching_final"] += 1
        counts[result["winner"]]["winning_world_cup"] += 1
    rows = []
    for team in teams:
        row = {"team": team}
        for key in ("advancing_from_groups", "reaching_quarter_finals", "reaching_semi_finals", "reaching_final", "winning_world_cup"):
            row[key] = counts[team][key] / n_simulations
        rows.append(row)
    return pd.DataFrame(rows).sort_values("winning_world_cup", ascending=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run World Cup Monte Carlo simulations.")
    parser.add_argument("--n-simulations", type=int, default=100_000)
    parser.add_argument("--output", type=Path, default=REPORTS_DIR / "tournament_probabilities.csv")
    args = parser.parse_args()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report = run_simulations(args.n_simulations)
    report.to_csv(args.output, index=False)
    print(args.output)
    print(report.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
