import os
from typing import Dict, List

import pandas as pd

from vk.base.data_loaders import BaseDataLoader
from vk.base.metrics import BaseMetric, get_instantiated_metric_dict
from vk.base.model_wrappers import BaseModelWrapper
from vk.utils.logger import logger


class ModelAnalysis:
    """
    Analyze model on validation dataset on different dimensions.

    For each dimension in features_to_analyze (must be a categorical feature in the dataset),
    group samples by each possible value then compute the metric scores for the groups.
    Result is then saved in to a csv file with header:
    feature_name, sample_count, metric_1, metric_2, ....
    Rows in each dataframe is sorted by metric_1 column from worst to best (since we
    soften want to know the model performance on the hard groups).
    Repeat for all dimensions.
    """

    def __init__(
        self,
        data_loader: BaseDataLoader,
        model_wrapper: BaseModelWrapper,
        features_to_analyze: List[str],
        metric_names: List[str],
        output_dir: str,
        pred_col: str = "prediction",
    ):

        self.data_loader = data_loader
        self.model_wrapper = model_wrapper
        self.features_to_analyze = features_to_analyze
        self.metrics = _get_metrics(metric_names)
        self.output_dir = output_dir
        self.label_col = self.data_loader.label_col
        self.pred_col = pred_col

    def analyze(self):
        """
        1. Load dataset
        2. predict
        """
        preds = self._get_predictions()
        df_with_pred = self._get_df_with_pred(preds)
        self._analyze(df_with_pred)

    def _get_predictions(self):
        dataset = self.data_loader.get_val_ds()
        dataset.pop(self.label_col)
        preds = self.model_wrapper.predict(dataset)
        return preds

    def _get_df_with_pred(self, preds) -> str:
        data_csv_path = self.data_loader.processed_val_path
        df = pd.read_csv(data_csv_path)
        assert (
            self.pred_col not in df.columns
        ), f"{self.pred_col} column already exists in {data_csv_path}"
        df[self.pred_col] = preds
        df.to_csv(self._get_df_pred_csv_path(), index=False)
        return df

    def _analyze(self, df_with_pred):
        for col in self.features_to_analyze:
            grouped = df_with_pred.groupby(col)
            res_dict = self._init_empty_dict_res(col)
            for name, group in grouped:
                res_dict[col].append(name)
                res_dict["sample_count"].append(len(group))
                labels = group[self.label_col]
                preds = group[self.pred_col]
                for metric in self.metrics:
                    metric_score = metric.compute_score(labels, preds)
                    res_dict[metric.name].append(metric_score)

            df = pd.DataFrame(data=res_dict).sort_values(
                by=self.metrics[0].name, ascending=self.metrics[0].is_higher_better
            )
            saved_path = self._get_df_col_metric_csv_path(col)
            df.to_csv(saved_path, index=False)
            logger.info(f"Saved model analysis slicing against {col} to {saved_path}")

    def _get_df_pred_csv_path(self):
        return os.path.join(self.output_dir, "prediction.csv")

    def _get_df_col_metric_csv_path(self, col):
        return os.path.join(self.output_dir, col + ".csv")

    def _init_empty_dict_res(self, col_name: str) -> Dict[str, List]:
        res_dict: Dict[str, List] = {col_name: [], "sample_count": []}
        for metric in self.metrics:
            res_dict[metric.name] = []
        return res_dict


def _get_metrics(metric_names: List[str]) -> List[BaseMetric]:
    metric_by_name = get_instantiated_metric_dict()
    return [metric_by_name[metric_name] for metric_name in metric_names]
