"""Check representative example selection without downloading the dataset."""
from src.evaluation.transfer import select_examples


def test_selection_keeps_outcomes_and_distinct_species_in_test_order():
    labels = [0, 0, 1, 1, 2, 2, 3, 3]
    predicted = [0, 1, 1, 2, 2, 3, 3, 0]
    assert select_examples(labels, predicted, 2) == [(0, "correct"), (2, "correct"),
                                                   (1, "wrong"), (3, "wrong")]


def test_selection_does_not_invent_missing_outcomes():
    assert select_examples([0, 1], [0, 1], 5) == [(0, "correct"), (1, "correct")]
