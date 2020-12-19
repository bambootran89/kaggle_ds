from typing import Collection, Dict, Tuple, Union

import numpy as np
from sklearn import metrics as sk_metrics


class BaseMetric:
    """Base class for metrics.

    Attributes:
        name:
            A string of class attribute, unique for each metric.
        is_higer_better:
            A bool value to tell if the higher the metric, the better the performance.
            Note that, for some metrics like RMSE, lower numbers are better.
    """

    name: str = ""
    is_higher_better: Union[bool, None] = None

    def compute_score(self, labels: Collection, preds: Collection) -> float:
        assert (
            self.is_higher_better is not None
        ), "Subclasses must define is_higher_better"
        assert len(labels) == len(
            preds
        ), "labels (len = {}) and preds (len = {}) must have the same length".format(
            len(labels), len(preds)
        )
        return self._compute_score(labels, preds)

    def _compute_score(self, labels: Collection, preds: Collection) -> float:
        raise NotImplementedError


class MAE(BaseMetric):
    """Mean Absolute Error."""

    name = "mae"
    is_higher_better = False

    def _compute_score(self, labels: Collection, preds: Collection) -> float:
        return sk_metrics.mean_absolute_error(labels, preds)


class RMSE(BaseMetric):
    """Root Mean Square Error."""

    name = "rmse"
    is_higher_better = False

    def _compute_score(self, labels: Collection, preds: Collection) -> float:
        return sk_metrics.mean_squared_error(labels, preds) ** 0.5


class AccuracyScore(BaseMetric):
    """Accuracy for classification."""

    name = "accuracy_score"
    is_higher_better = True

    def _compute_score(self, labels: Collection, preds: Collection) -> float:
        return sk_metrics.accuracy_score(labels, preds)


class RocAreaUnderTheCurve(BaseMetric):
    """Area ROC under the curve for binary classification."""

    name = "roc_auc"
    is_higher_better = True

    def _compute_score(self, labels: Collection, preds: Collection) -> float:
        return sk_metrics.roc_auc_score(labels, preds)


class MaxF1(BaseMetric):
    """Maximum F1 score accross multiple thresholds."""

    name = "max_f1"
    is_higher_better = True

    def _compute_score(self, labels: Collection, preds: Collection) -> float:
        max_f1, _ = compute_maxf1_and_threshold(labels, preds)
        return max_f1


def compute_maxf1_and_threshold(
    labels: Collection, preds: Collection
) -> Tuple[float, float]:
    """Computes max f1 and the corresponding threshold for binary classification.

    Args:
        labels: An iterable variable of binary labels
        preds: An iterable variable of probability predictions. preds are clipped into
            range [0, 1] before computing f1 score

    Returns:
        A tuple of max f1 and the threshold at max f1.

    Raises:
        ValueError if labels contains non-binary values.
    """
    num_thresholds = 1000
    labels = np.array(labels).reshape((-1, 1))  # shape (N, 1)
    preds = np.clip(np.array(preds), 0, 1).reshape((-1, 1))  # shape (N, 1)
    # TODO: vectorize
    unique_labels = np.unique(labels)
    for label in unique_labels:
        if label not in [0, 1]:
            raise ValueError(f"Input labels must be binary, got values {unique_labels}")
    thresholds = np.arange(start=0, stop=1, step=1.0 / num_thresholds)  # shape (T,)
    binary_preds = preds >= thresholds  # shape (N, T) with T = num_thresholds
    tps = np.sum(np.logical_and(binary_preds == 1, labels == 1), axis=0)
    fps = np.sum(np.logical_and(binary_preds == 1, labels == 0), axis=0)
    fns = np.sum(np.logical_and(binary_preds == 0, labels == 1), axis=0)
    eps = 1e-8
    precisions = tps / np.maximum(tps + fps, eps)
    recalls = tps / np.maximum(tps + fns, eps)
    f1s = 2 * precisions * recalls / np.maximum(precisions + recalls, eps)
    max_f1 = np.max(f1s)
    thredhols_max_f1 = thresholds[np.argmax(f1s)]
    return max_f1, thredhols_max_f1


def get_instantiated_metric_dict() -> Dict[str, BaseMetric]:
    res = {}
    for sub_class in BaseMetric.__subclasses__():
        metric = sub_class()
        res[metric.name] = metric
    return res
