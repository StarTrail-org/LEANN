from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


@dataclass(frozen=True)
class ClassificationMetrics:
    sample_count: int
    class_count: int
    average: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float | None
    roc_auc_note: str | None


def _validated_scores(values: Sequence[Any], expected_length: int) -> list[float]:
    if len(values) != expected_length:
        raise ValueError("Score columns must have one value per evaluation row.")
    try:
        scores = [float(value) for value in values]
    except (TypeError, ValueError) as exc:
        raise ValueError("Score columns must contain only numeric values.") from exc
    if not all(math.isfinite(value) for value in scores):
        raise ValueError("Score columns cannot contain missing or infinite values.")
    return scores


def calculate_classification_metrics(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    *,
    average: str,
    positive_label: Any | None = None,
    positive_scores: Sequence[Any] | None = None,
    class_scores: Mapping[Any, Sequence[Any]] | None = None,
    auc_average: str = "macro",
    auc_multi_class: str = "ovr",
) -> ClassificationMetrics:
    """Calculate classification metrics from labels and optional prediction scores."""
    if len(y_true) != len(y_pred):
        raise ValueError("Actual and predicted label columns must have the same number of rows.")
    if len(y_true) == 0:
        raise ValueError("The evaluation file has no labeled rows.")
    if any(
        value is None or (isinstance(value, float) and math.isnan(value))
        for value in (*y_true, *y_pred)
    ):
        raise ValueError("Actual and predicted labels cannot contain missing values.")

    classes = list(dict.fromkeys(y_true))
    if average not in {"binary", "macro", "weighted", "micro"}:
        raise ValueError(f"Unsupported averaging method: {average}")
    if average == "binary":
        if len(classes) != 2:
            raise ValueError("Positive-class averaging requires exactly two actual classes.")
        if positive_label not in classes:
            raise ValueError("Choose a positive class that appears in the actual-label column.")
        if any(label not in classes for label in y_pred):
            raise ValueError("Binary predictions contain a label not present in the actual data.")

    metric_options: dict[str, Any] = {"average": average, "zero_division": 0}
    if average == "binary":
        metric_options["pos_label"] = positive_label

    precision = precision_score(y_true, y_pred, **metric_options)
    recall = recall_score(y_true, y_pred, **metric_options)
    f1 = f1_score(y_true, y_pred, **metric_options)
    accuracy = accuracy_score(y_true, y_pred)

    roc_auc = None
    roc_auc_note = None
    if positive_scores is not None and class_scores is not None:
        raise ValueError(
            "Provide binary positive-class scores or multiclass class scores, not both."
        )
    if positive_scores is not None:
        if len(classes) != 2:
            raise ValueError("A single score column can compute ROC-AUC only for binary labels.")
        if positive_label not in classes:
            raise ValueError("Choose a positive class that appears in the actual-label column.")
        scores = _validated_scores(positive_scores, len(y_true))
        binary_truth = [label == positive_label for label in y_true]
        if len(set(binary_truth)) < 2:
            roc_auc_note = "ROC-AUC is undefined because the actual labels contain only one class."
        else:
            roc_auc = float(roc_auc_score(binary_truth, scores))
    elif class_scores is not None:
        if len(classes) < 3:
            raise ValueError("Per-class score columns are for multiclass ROC-AUC.")
        if set(class_scores) != set(classes):
            raise ValueError("Select exactly one probability column for each actual class.")
        if auc_average not in {"macro", "weighted"}:
            raise ValueError("Multiclass ROC-AUC averaging must be macro or weighted.")
        if auc_multi_class not in {"ovr", "ovo"}:
            raise ValueError("Multiclass ROC-AUC must use one-vs-rest or one-vs-one.")

        validated_columns = {
            label: _validated_scores(values, len(y_true)) for label, values in class_scores.items()
        }
        score_matrix = [
            [validated_columns[label][row] for label in classes] for row in range(len(y_true))
        ]
        for row in score_matrix:
            if any(score < 0 or score > 1 for score in row) or not math.isclose(
                sum(row), 1.0, rel_tol=1e-3, abs_tol=1e-3
            ):
                raise ValueError(
                    "Multiclass ROC-AUC requires probability columns between 0 and 1 "
                    "that sum to 1 for each row."
                )
        roc_auc = float(
            roc_auc_score(
                y_true,
                score_matrix,
                labels=classes,
                average=auc_average,
                multi_class=auc_multi_class,
            )
        )
    elif len(classes) < 2:
        roc_auc_note = "ROC-AUC is undefined because the actual labels contain only one class."
    elif len(classes) == 2:
        roc_auc_note = "Select a score/probability column for the chosen positive class."
    else:
        roc_auc_note = "Select one probability column for each class to calculate ROC-AUC."

    return ClassificationMetrics(
        sample_count=len(y_true),
        class_count=len(classes),
        average=average,
        accuracy=float(accuracy),
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        roc_auc=roc_auc,
        roc_auc_note=roc_auc_note,
    )
