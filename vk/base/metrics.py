from typing import Collection, Dict, Union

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
        # TODO: implement me
        return 0


def get_instantiated_metric_dict() -> Dict[str, BaseMetric]:
    res = {}
    for sub_class in BaseMetric.__subclasses__():
        metric = sub_class()
        res[metric.name] = metric
    return res
