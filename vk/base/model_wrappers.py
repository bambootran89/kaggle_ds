from abc import ABC, abstractmethod
from typing import Iterable, List, Optional

import numpy as np
import tensorflow as tf
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from xgboost import XGBClassifier, XGBRegressor

from vk.utils import term_visualize
from vk.utils.config import pb_to_dict
from vk.utils.logger import logger
from vk.utils.utils import is_gpu_available, load_pickle


class BaseModelWrapper(ABC):
    def __init__(self, config, data_loader):
        self.config = config
        self.model = None
        self._feature_names = None

    @abstractmethod
    def predict(self, data) -> Iterable:
        """Predicts data inputs.

        data should be the remaining part of dataset without the label column.
        """
        pass

    def predict_proba(self, data) -> Iterable:
        """Predicts probability of data inputs.

        Only appropriate with binary classification problems, the second value in
        probability (prob of positive) is chosen.
        """
        raise NotImplementedError

    @abstractmethod
    def evaluate_ds(self, dataset):
        """Evaluates the whole dataset based on some predefined metrics.

        TODO: considers removing this method in favor of model analysis.
        """
        pass

    @abstractmethod
    def load_model(self, model_path: str):
        pass

    @abstractmethod
    def show_feature_importance(self, importance_type: str = "gain") -> None:
        """Displays feature importance after training."""
        pass

    @property
    def feature_names(self):
        assert (
            self._feature_names is not None
        ), "self._feature_names has not been set. Please set it first."
        return self._feature_names

    @feature_names.setter
    def feature_names(self, names):
        """Sets feature names during training. This should be set only once."""
        assert (
            self._feature_names is None
        ), f"feature_names has been set before, feature_names = {self.feature_names}"
        self._feature_names = names


class BaseLgbmModelWrapper(BaseModelWrapper):
    def __init__(self, config, data_loader):
        super(BaseLgbmModelWrapper, self).__init__(config, data_loader)
        self.params = pb_to_dict(self.config.model_wrapper.lgbm_params)
        self.model = self.build_model()

    @abstractmethod
    def build_model(self):
        pass

    def predict(self, data):
        return self.model.predict(data)

    def evaluate_ds(self, dataset):
        pass

    def load_model(self, model_path: str):
        self.model = load_pickle(model_path)

    def show_feature_importance(self, importance_type: str = "gain") -> None:
        data = {
            feature: importance
            for (feature, importance) in zip(
                self.feature_names,
                self.model.booster_.feature_importance(importance_type=importance_type),
            )
        }
        term_visualize.show_feature_importance(data)


class BaseCatboostModelWrapper(BaseModelWrapper):
    def __init__(self, config, data_loader):
        super(BaseCatboostModelWrapper, self).__init__(config, data_loader)
        self.params = pb_to_dict(self.config.model_wrapper.catboost_params)
        self.task_type = "GPU" if is_gpu_available() else "CPU"
        self.eval_metric = self.config.metrics[0]
        self.model = self.build_model()

    @abstractmethod
    def build_model(self):
        pass

    def predict(self, data):
        return self.model.predict(data)

    def evaluate_ds(self, dataset):
        pass

    def load_model(self, model_path: str):
        self.model = load_pickle(model_path)

    def show_feature_importance(self, importance_type: str = "gain") -> None:
        data = {
            feature: importance
            for (feature, importance) in zip(
                self.feature_names, self.model.get_feature_importance()
            )
        }
        term_visualize.show_feature_importance(data)


class BaseXgbModelWrapper(BaseModelWrapper):
    def __init__(self, config, data_loader):
        super(BaseXgbModelWrapper, self).__init__(config, data_loader)
        self.params = pb_to_dict(self.config.model_wrapper.xgb_params)
        self.tree_method = "gpu_hist" if is_gpu_available() else "auto"
        self.model = self.build_model()

    @abstractmethod
    def build_model(self):
        pass

    def predict(self, data):
        return self.model.predict(data)

    def evaluate_ds(self, dataset):
        pass

    def load_model(self, model_path: str):
        self.model = load_pickle(model_path)

    def show_feature_importance(self, importance_type: str = "gain"):
        term_visualize.show_feature_importance(
            self.model.get_booster().get_score(importance_type=importance_type)
        )


class BaseSklearnModelWrapper(BaseModelWrapper):
    def __init__(self, config, data_loader):
        super(BaseSklearnModelWrapper, self).__init__(config, data_loader)
        self.params = self.get_params()
        self.model = self.build_model()

    @abstractmethod
    def build_model(self):
        pass

    @abstractmethod
    def get_params(self):
        pass

    def predict(self, data):
        return self.model.predict(data)

    def predict_proba(self, data):
        raise NotImplementedError

    def evaluate_ds(self, dataset):
        pass

    def load_model(self, model_path: str):
        self.model = load_pickle(model_path)

    def show_feature_importance(self, importance_type: str = "gain"):
        pass


class LgbmClassifierModelWrapper(BaseLgbmModelWrapper):
    def build_model(self):
        return LGBMClassifier(**self.params)

    def predict_proba(self, data) -> Iterable:
        return self.model.predict_proba(data)[:, 1]


class LGBMRegressorModelWrapper(BaseLgbmModelWrapper):
    def build_model(self):
        return LGBMRegressor(**self.params)


class CatboostClassifierModelWrapper(BaseCatboostModelWrapper):
    def build_model(self):
        return CatBoostClassifier(**self.params)

    def predict_proba(self, data) -> Iterable:
        return self.model.predict_proba(data)[:, 1]


class XGBRegressorModelWrapper(BaseXgbModelWrapper):
    def build_model(self):
        return XGBRegressor(tree_method=self.tree_method, **self.params)


class XGBClassifierModelWrapper(BaseXgbModelWrapper):
    def build_model(self):
        return XGBClassifier(tree_method=self.tree_method, **self.params)

    def predict_proba(self, data) -> Iterable:
        return self.model.predict_proba(data)[:, 1]


class CatboostRegressorModelWrapper(BaseCatboostModelWrapper):
    def build_model(self):
        return CatBoostRegressor(
            task_type=self.task_type, eval_metric=self.eval_metric, **self.params
        )


class RidgeModelWrapper(BaseSklearnModelWrapper):
    def get_params(self):
        return pb_to_dict(self.config.model_wrapper.ridge_params)

    def build_model(self):
        return Ridge(**self.params)


class LassoModelWrapper(BaseSklearnModelWrapper):
    def get_params(self):
        return pb_to_dict(self.config.model_wrapper.lasso_params)

    def build_model(self):
        return Lasso(**self.params)


class ElasticNetModelWrapper(BaseSklearnModelWrapper):
    def get_params(self):
        return pb_to_dict(self.config.model_wrapper.elastic_params)

    def build_model(self):
        return ElasticNet(**self.params)


class BaseKerasModelWrapper(BaseModelWrapper):
    def __init__(self, config, data_loader):
        super().__init__(config, data_loader)
        self.model: Optional[tf.keras.Model] = None
        self.params = self.config.model_wrapper.keras_params

    @property
    @abstractmethod
    def loss_object(self) -> tf.keras.losses.Loss:
        pass

    @abstractmethod
    def metrics(self, name_prefix: str) -> List[tf.keras.metrics.Metric]:
        pass

    def _post_predict(self, preds):
        """Convert raw prediction to desired output.

        For metrics computation and creating submission.
        """
        return preds

    def show_feature_importance(self, importance_type: str = "gain") -> None:
        """
        There is currently no easy way to compute feature importance for deep
        learning models. This empty method is defined here to respect the superclass
        """
        pass

    def load_model(self, model_path: str):
        """Loads model from a model path.

        Args:
            model_path: A string of full model path.

        Raises:
            NotImplementedError if model is not defined.
        """
        if self.model is None:
            raise NotImplementedError("self.model must be defined first.")
        self.model.load_weights(model_path)

    def _predict_batch(self, inputs):
        if self.model is None:
            raise NotImplementedError("self.model must be defined first.")
        return self._post_predict(self.model(inputs))

    def predict(self, data):
        """Predict whole dataset."""
        preds = []
        for batch in data:
            preds.append(self._predict_batch(batch).numpy())

        return np.concatenate(preds, axis=0)

    def predict_proba(self, data):
        # TODO: implement me
        raise NotImplementedError

    def evaluate_ds(self, dataset) -> List[float]:
        if self.model is None:
            raise NotImplementedError("self.model must be defined first.")
        eval_loss = tf.keras.metrics.Mean(name="eval_loss")
        eval_metrics = self.metrics(name_prefix="eval")

        eval_loss.reset_states()
        for i in range(len(eval_metrics)):
            eval_metrics[i].reset_states()

        for inputs, labels in dataset:
            predictions = self.model(inputs)
            loss = self.loss_object(labels, predictions)
            eval_loss(loss)
            for i in range(len(eval_metrics)):
                eval_metrics[i].update_state(labels, self._post_predict(predictions))
        template = "Eval loss: {:0.4f}"
        for metric in eval_metrics:
            template += ", {}: {:0.4f}"  # name, value

        format_list = [eval_loss.result()]
        for metric in eval_metrics:
            format_list += [metric.name, metric.result()]

        logger.info(template.format(*format_list))
        return [metric.result().numpy() for metric in eval_metrics]
