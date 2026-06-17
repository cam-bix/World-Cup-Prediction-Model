from src.preprocessing.clean import match_result


def test_match_result_labels() -> None:
    assert match_result(2, 1) == 0
    assert match_result(1, 1) == 1
    assert match_result(0, 1) == 2
