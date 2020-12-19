import os
from typing import Any, Collection, Dict, Iterable, List, Union

import pandas as pd

from vk.base.data_loaders import BaseDataLoader
from vk.base.metrics import BaseMetric, get_instantiated_metric_dict
from vk.base.model_wrappers import BaseModelWrapper
from vk.utils.logger import logger


class ModelAnalysis:
    """A class performing model analysis on validation dataset on different dimensions.

    For each dimension in features_to_analyze (must be a categorical feature),
    group samples by each possible value then compute the metric scores for the groups.
    Results are then saved in to a csv file with header:
    feature_name, sample_count, metric_0, metric_1, ....
    Rows in each dataframe are sorted by metric_0 column from worst to best (since we
    often want to know how the model performance on the hard groups).
    Repeat for all dimensions.

    Attributes:
        data_loader: A data loader object.
        model_wrapper: A model wrapper object.
        features_to_analyze: A list of feature names to do the analysis.
        metric_names: A list of metric names to be computed.
        output_dir: A string of output directory.
        pred_col: A string of prediction column (default to "prediction").
        pred_prob_col: A string of prediction probability column.
        need_predict:
            A bool value to tell if method self.model_wrapper.predict is needed.
        need_predict_proba:
            A bool value to tell if method self.model_wrapper.predict_proba is needed.
    """

    def __init__(
        self,
        data_loader: BaseDataLoader,
        model_wrapper: BaseModelWrapper,
        features_to_analyze: List[str],
        metric_names: List[str],
        output_dir: str,
        pred_col: str = "prediction",
        pred_proba_col: str = "prediction_probability",
    ):

        self.data_loader = data_loader
        self.model_wrapper = model_wrapper
        self.features_to_analyze = features_to_analyze
        self.metrics = _get_metrics(metric_names)
        self.output_dir = output_dir
        self.label_col = self.data_loader.label_col
        self.pred_col = pred_col
        self.pred_proba_col = pred_proba_col
        need_pred_proba_list = [metric.need_pred_proba for metric in self.metrics]
        self.need_predict_proba = any(need_pred_proba_list)
        self.need_predict = not all(need_pred_proba_list)

    def analyze(self):
        preds = self._get_predictions()
        df_with_pred = self._get_df_with_pred(preds)
        for feature_name in self.features_to_analyze:
            self._analyze_on_feature(df_with_pred, feature_name)

    def _get_predictions(self) -> Dict[str, Iterable]:
        dataset = self.data_loader.get_val_ds()
        dataset.pop(self.label_col)
        res = {}
        if self.need_predict:
            res[self.pred_proba_col] = self.model_wrapper.predict(dataset)
        if self.need_predict_proba:
            res[self.pred_proba_col] = self.model_wrapper.predict_proba(dataset)
        return res

    def _get_df_with_pred(self, preds) -> str:
        """Appends prediction column to the dataframe."""
        df = self.data_loader.get_val_ds()
        assert (
            self.pred_col not in df.columns
        ), f"{self.pred_col} column already exists in dataset."
        if self.need_predict:
            df[self.pred_col] = preds[self.pred_col]
        if self.need_predict_proba:
            df[self.pred_col] = preds[self.pred_proba_col]
        df.to_csv(self._get_df_pred_csv_path(), index=False)
        return df

    def _analyze_on_feature(self, df_with_pred: pd.DataFrame, feature_name: str):
        """Analyzes the predictions based on one feature."""
        # get list of metric score dict for each value in feature_name
        list_of_group_dicts = [
            self._get_metric_dict(
                feature_name, feature_value, group[self.label_col], group[self.pred_col]
            )
            for feature_value, group in df_with_pred.groupby(feature_name)
        ]
        # add overall score
        list_of_group_dicts.append(
            self._get_metric_dict(
                feature_name,
                "OVERALL",
                df_with_pred[self.label_col],
                df_with_pred[self.pred_col],
            )
        )

        df_group = pd.DataFrame(list_of_group_dicts).sort_values(
            by=self.metrics[0].score_names[0],
            ascending=self.metrics[0].is_higher_better,
        )
        saved_path = self._get_df_feature_metric_csv_path(feature_name)
        df_group.to_csv(saved_path, index=False)
        logger.info(
            f"Saved model analysis slicing against {feature_name} to {saved_path}"
        )

    def _get_metric_dict(
        self,
        feature_name: str,
        feature_value: Any,
        labels: Collection,
        preds: Collection,
    ) -> Dict[str, Union[str, float]]:
        assert len(labels) == len(
            preds
        ), f"len(labels) ({len(labels)}) != len(preds) ({len(preds)}"
        res = {feature_name: feature_value, "sample_count": len(labels)}
        for metric in self.metrics:
            res.update(metric.compute_scores(labels, preds))
        return res

    def _get_df_pred_csv_path(self):
        return os.path.join(self.output_dir, "prediction.csv")

    def _get_df_feature_metric_csv_path(self, col):
        return os.path.join(self.output_dir, col + ".csv")


def _get_metrics(metric_names: List[str]) -> List[BaseMetric]:
    metric_by_name = get_instantiated_metric_dict()
    return [metric_by_name[metric_name] for metric_name in metric_names]
