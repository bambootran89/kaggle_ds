from typing import Dict, Tuple

import numpy as np
import pandas as pd

from vk.base import model_wrappers
from vk.utils import factory
from vk.utils.utils import load_pickle


class ModelWrapper(model_wrappers.BaseModelWrapper):
    # TODO: move generic methods in this class to base/model_wrappers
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

    def post_predict(self, predictions):
        return np.clip(predictions, 0, 20)


class XGBModelWrapper(ModelWrapper, model_wrappers.XGBRegressorModelWrapper):
    pass


class LGBMModelWrapper(ModelWrapper, model_wrappers.LGBMRegressorModelWrapper):
    pass
