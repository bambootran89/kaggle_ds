import numpy as np
from xgboost import XGBRegressor

from vk.base.model_wrappers import BaseModelWrapper
from vk.utils import term_visualize


class XGBModelWrapper(BaseModelWrapper):
    def __init__(self, config):
        super(XGBModelWrapper, self).__init__(config)
        tree_method = "gpu_hist" if self.config.model_wrapper.params.use_gpu else "auto"
        self.model = XGBRegressor(
            max_depth=18,
            n_estimators=1000,
            min_child_weight=0.75,
            colsample_bytree=0.8,
            subsample=0.6,
            eta=0.005,
            tree_method=tree_method,
            seed=42,
        )

    def evaluate_ds(self, dataset):
        pass

    def load_model(self, model_path: str):
        pass

    def predict_ds(self, dataset):
        return np.clip(self.model.predict(dataset), 0, 20)

    def show_feature_importance(self, importance_type: str = "gain"):
        # TODO: create a BaseXGBModelWrapper
        term_visualize.show_feature_importance(
            self.model.get_booster().get_score(importance_type=importance_type)
        )
