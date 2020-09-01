from abc import abstractmethod
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

from vk.base.model_wrappers import BaseModelWrapper
from vk.utils import factory, term_visualize
from vk.utils.utils import is_gpu_available, load_pickle


class ModelWrapper(BaseModelWrapper):
    def __init__(self, config):
        super(ModelWrapper, self).__init__(config)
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

    @abstractmethod
    def show_feature_importance(self, importance_type: str = "gain"):
        pass

    def post_predict(self, predictions):
        return np.clip(predictions, 0, 20)


class XGBModelWrapper(ModelWrapper):
    def __init__(self, config):
        super(XGBModelWrapper, self).__init__(config)
        self.params = self.config.model_wrapper.xgb_params.toDict()
        tree_method = "gpu_hist" if is_gpu_available() else "auto"
        self.model = XGBRegressor(
            objective=self.params.get("objective"),
            max_depth=self.params.get("max_depth", 18),
            n_estimators=self.params.get("n_estimators", 1000),
            min_child_weight=self.params.get("min_child_weight", 0.75),
            colsample_bytree=self.params.get("colsample_bytree", 0.8),
            subsample=self.params.get("subsample", 0.6),
            gamma=self.params.get("gamma", 0.0),
            reg_alpha=self.params.get("reg_alpha", 0.0),
            reg_lambda=self.params.get("reg_lambda", 1.0),
            learning_rate=self.params.get("learning_rate", 0.1),
            tree_method=tree_method,
            seed=self.params.get("seed", 42),
        )
        self.name = "xgboost"

    def show_feature_importance(self, importance_type: str = "gain"):
        # TODO: create a BaseXGBModelWrapper
        term_visualize.show_feature_importance(
            self.model.get_booster().get_score(importance_type=importance_type)
        )


class LGBMModelWrapper(ModelWrapper):
    def __init__(self, config):
        super(LGBMModelWrapper, self).__init__(config)
        self.params = self.config.model_wrapper.lgbm_params.toDict()
        self.model = LGBMRegressor(
            objective=self.params.get("objective"),
            boosting_type=self.params.get("boosting_type", "gbdt"),
            num_leaves=self.params.get("num_leaves", 13),
            colsample_bytree=self.params.get("colsample_bytree", 0.8234),
            min_child_samples=self.params.get("min_child_samples", 299),
            min_child_weight=self.params.get("min_child_weight", 0.1),
            min_split_gain=self.params.get("min_split_gain", 0.0),
            max_depth=self.params.get("max_depth", -1),
            reg_alpha=self.params.get("reg_alpha", 2),
            reg_lambda=self.params.get("reg_lambda", 5),
            subsample_freq=self.params.get("subsample_freq", 1),
            subsample=self.params.get("subsample", 0.855),
            subsample_for_bin=self.params.get("subsample_for_bin", 200000),
            learning_rate=self.params.get("learning_rate", 0.1),
            n_estimators=self.params.get("n_estimators", 5000),
            random_state=self.params.get("random_state", 42),
        )
        self.name = "lgbm"

    def show_feature_importance(self, importance_type: str = "gain"):
        data = {
            feature: importance
            for (feature, importance) in zip(
                self.feature_names,
                self.model.booster_.feature_importance(importance_type=importance_type),
            )
        }
        term_visualize.show_feature_importance(data)
