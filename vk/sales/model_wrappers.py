from typing import Dict, Tuple

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from vk.base.model_wrappers import BaseModelWrapper
from vk.utils import term_visualize
from vk.utils import factory
from vk.utils.utils import is_gpu_available, load_pickle


class XGBModelWrapper(BaseModelWrapper):
    def __init__(self, config):
        super(XGBModelWrapper, self).__init__(config)
        self.name = 'xgboost'
        self.params = self.config.model_wrapper.params.toDict()
        tree_method = "gpu_hist" if is_gpu_available() else "auto"
        self.model = XGBRegressor(
            max_depth=self.params.get("max_depth", 18),
            n_estimators=self.params.get("n_estimators", 1000),
            min_child_weight=self.params.get("min_child_weight", 0.75),
            colsample_bytree=self.params.get("colsample_bytree", 0.8),
            subsample=self.params.get("subsample", 0.6),
            eta=self.params.get("eta", 0.005),
            tree_method=tree_method,
            seed=self.params.get("seed", 42),
        )
        self.metrics = self.config.metrics

    def evaluate_ds(self, dataset: Tuple[pd.DataFrame, pd.Series]) -> Dict[str, float]:
        eval_metrics = {}
        inputs, labels = dataset
        pred_labels = self.post_predict(self.model.predict(inputs))
        for metric in self.metrics:
            metric_func = factory.create(f"vk.utils.metrics.{metric}")
            result = metric_func(labels, pred_labels)
            eval_metrics[metric] = result
        return eval_metrics

    def load_model(self, model_path: str):
        self.model = load_pickle(model_path)

    def predict_ds(self, dataset):
        return np.clip(self.model.predict(dataset), 0, 20)

    def show_feature_importance(self, importance_type: str = "gain"):
        # TODO: create a BaseXGBModelWrapper
        term_visualize.show_feature_importance(
            self.model.get_booster().get_score(importance_type=importance_type)
        )

    def post_predict(self, predictions):
        return np.clip(predictions, 0, 20)
