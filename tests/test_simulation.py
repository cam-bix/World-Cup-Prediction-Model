import numpy as np

from src.simulation.tournament import _rank_group


def test_rank_group_uses_points_goal_difference_and_goals_for() -> None:
    table = {
        "A": {"pts": 6, "gf": 4, "ga": 1},
        "B": {"pts": 6, "gf": 3, "ga": 1},
        "C": {"pts": 1, "gf": 1, "ga": 4},
    }
    ranking = _rank_group(table, np.random.default_rng(42))
    assert ranking[:2] == ["A", "B"]
