from typing import Collection, Dict

from sklearn import metrics as sk_metrics


class BaseMetric:
    name = ""

    def __init__(self):
        pass

    def compute_score(self, labels: Collection, preds: Collection) -> float:
        assert len(labels) == len(
            preds
        ), "labels (len = {}) and preds (len = {}) must have the same length".format(
            len(labels), len(preds)
        )
        return self._compute_score(labels, preds)

    def _compute_score(self, labels: Collection, preds: Collection) -> float:
        raise NotImplementedError


class MAE(BaseMetric):
    """Mean Absolute Error. """

    name = "mae"

    def _compute_score(self, labels: Collection, preds: Collection) -> float:
        return sk_metrics.mean_absolute_error(labels, preds)


class RMSE(BaseMetric):
    """Root Mean Square Error. """

    name = "rmse"

    def _compute_score(self, labels: Collection, preds: Collection) -> float:
        return sk_metrics.mean_squared_error(labels, preds) ** 0.5


class AccuracyScore(BaseMetric):
    """Accuracy for classification. """

    name = "accuracy_score"

    def _compute_score(self, labels: Collection, preds: Collection) -> float:
        return sk_metrics.accuracy_score(labels, preds)


def get_instantiated_metric_dict() -> Dict[str, BaseMetric]:
    res = {}
    for sub_class in BaseMetric.__subclasses__():
        metric = sub_class()
        res[metric.name] = metric
    return res
