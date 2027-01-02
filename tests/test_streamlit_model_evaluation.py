import sys
from pathlib import Path

import pytest

APP_DIRECTORY = str(Path(__file__).resolve().parents[1] / "apps" / "streamlit_demo")
sys.path.insert(0, APP_DIRECTORY)
try:
    from model_evaluation import calculate_classification_metrics
finally:
    sys.path.remove(APP_DIRECTORY)


def test_binary_metrics_and_auc_use_the_selected_positive_class():
    metrics = calculate_classification_metrics(
        [0, 1, 1, 0],
        [0, 1, 0, 0],
        average="binary",
        positive_label=1,
        positive_scores=[0.1, 0.9, 0.8, 0.3],
    )

    assert metrics.sample_count == 4
    assert metrics.class_count == 2
    assert metrics.accuracy == pytest.approx(0.75)
    assert metrics.precision == pytest.approx(1.0)
    assert metrics.recall == pytest.approx(0.5)
    assert metrics.f1 == pytest.approx(2 / 3)
    assert metrics.roc_auc == pytest.approx(1.0)


def test_multiclass_metrics_and_auc_use_probability_columns_by_class():
    metrics = calculate_classification_metrics(
        [0, 1, 2, 0, 1, 2],
        [0, 1, 2, 0, 1, 2],
        average="macro",
        class_scores={
            0: [0.9, 0.05, 0.05, 0.8, 0.1, 0.1],
            1: [0.05, 0.9, 0.05, 0.1, 0.8, 0.1],
            2: [0.05, 0.05, 0.9, 0.1, 0.1, 0.8],
        },
    )

    assert metrics.accuracy == pytest.approx(1.0)
    assert metrics.precision == pytest.approx(1.0)
    assert metrics.recall == pytest.approx(1.0)
    assert metrics.f1 == pytest.approx(1.0)
    assert metrics.roc_auc == pytest.approx(1.0)


def test_binary_metrics_are_available_without_auc_scores():
    metrics = calculate_classification_metrics(
        ["no", "yes", "yes"],
        ["no", "no", "yes"],
        average="binary",
        positive_label="yes",
    )

    assert metrics.f1 == pytest.approx(2 / 3)
    assert metrics.roc_auc is None
    assert "score/probability column" in metrics.roc_auc_note


def test_roc_auc_is_unavailable_when_actual_labels_have_one_class():
    metrics = calculate_classification_metrics(
        [1, 1],
        [1, 0],
        average="macro",
    )

    assert metrics.accuracy == pytest.approx(0.5)
    assert metrics.roc_auc is None
    assert "only one class" in metrics.roc_auc_note


def test_binary_auc_rejects_misaligned_score_rows():
    with pytest.raises(ValueError, match="one value per evaluation row"):
        calculate_classification_metrics(
            [0, 1],
            [0, 1],
            average="binary",
            positive_label=1,
            positive_scores=[0.8],
        )


def test_multiclass_auc_rejects_probability_rows_that_do_not_sum_to_one():
    with pytest.raises(ValueError, match="sum to 1"):
        calculate_classification_metrics(
            [0, 1, 2],
            [0, 1, 2],
            average="macro",
            class_scores={
                0: [0.8, 0.1, 0.1],
                1: [0.1, 0.8, 0.1],
                2: [0.1, 0.1, 0.6],
            },
        )
