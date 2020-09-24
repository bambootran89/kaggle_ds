import datetime
import os
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple

import pandas as pd
from sklearn.model_selection import PredefinedSplit
from tensorflow.keras.callbacks import Callback

from vk.base import data_loaders, model_wrappers
from vk.utils import factory
from vk.utils.config import pb_to_dict, process_config_pb
from vk.utils.dataset import extract_feature_label
from vk.utils.logger import boosting_logger_eval, logger
from vk.utils.utils import save_as_pickle


class BaseTrainer(ABC):
    def __init__(
        self,
        model_wrapper: model_wrappers.BaseModelWrapper,
        data_loader: data_loaders.BaseDataLoader,
        config,
    ):
        self.model_wrapper = model_wrapper
        self.data_loader = data_loader
        self.config = config
        self.train_full: bool = self.config.trainer.train_full

    @abstractmethod
    def train(self, model_dir: str):
        pass

    def tune_hyperparam(self, path_to_tuning_config: str, model_dir: str):
        pass


class _KerasSaveModelCallback(Callback):
    def __init__(self, model_dir):
        self.model_dir = model_dir

    def on_epoch_end(self, epoch, logs):
        save_path = os.path.join(self.model_dir, f"model_{epoch}")
        logger.info(f"Saving model to {save_path}")
        self.model.save_weights(save_path)


class _KerasSaveModelSummaryCallback(Callback):
    def __init__(self):
        self.called = False

    def on_batch_end(self, batch, logs):
        if not self.called:
            self.model.summary(print_fn=logger.info)
        self.called = True


class _LoggingCallback(Callback):
    """
    Callback that logs message at end of epoch.
    """

    def on_epoch_end(self, epoch, logs):
        msg = "Epoch: %i, %s" % (
            epoch,
            ", ".join("%s: %f" % (k, v) for k, v in logs.items()),
        )
        logger.info(msg)


class KerasTrainer(BaseTrainer):
    def __init__(
        self,
        model_wrapper: model_wrappers.BaseModelWrapper,
        data_loader: data_loaders.BaseDataLoader,
        config,
    ):
        super(KerasTrainer, self).__init__(model_wrapper, data_loader, config)
        self.callbacks: List = []
        self.loss: List[float] = []
        self.acc: List[float] = []
        self.val_loss: List[float] = []
        self.val_acc: List[float] = []

    def train(self, model_dir: str):
        callbacks = [
            _KerasSaveModelCallback(model_dir),
            _LoggingCallback(),
            _KerasSaveModelSummaryCallback(),
        ]
        train_data = self.data_loader.get_train_ds(self.train_full)
        steps_per_epoch = None
        self.model_wrapper.model.fit(
            train_data,
            epochs=self.config.trainer.keras_params.num_epochs,
            steps_per_epoch=steps_per_epoch,
            verbose=False,
            validation_data=self.data_loader.get_val_ds(),
            callbacks=callbacks,
        )


class BaseBoostingTrainer(BaseTrainer):
    def __init__(
        self,
        model_wrapper: model_wrappers.BaseModelWrapper,
        data_loader: data_loaders.BaseDataLoader,
        config,
    ):
        super(BaseBoostingTrainer, self).__init__(model_wrapper, data_loader, config)
        # save as model_0 to make it similar to keras saved models
        self.save_model_name = "model_0"

    @abstractmethod
    def _get_fit_params(
        self,
        train_data: Tuple[pd.DataFrame, pd.Series],
        val_data: Tuple[pd.DataFrame, pd.Series],
    ) -> Dict:
        pass

    def _get_tuning_params(self, tuning_config):
        pass

    def train(self, model_dir: str) -> None:
        assert (
            self.data_loader.label_col is not None
        ), "self.data_loader.label_col must be declared in BaseDataLoader subclasses."
        train_data = extract_feature_label(
            self.data_loader.get_train_ds(self.train_full), self.data_loader.label_col
        )
        val_data = extract_feature_label(
            self.data_loader.get_val_ds(), self.data_loader.label_col
        )
        train_feature, train_label = train_data
        self.model_wrapper.feature_names = train_feature.columns

        fit_params = self._get_fit_params(train_data, val_data)
        del train_data, val_data

        self.model_wrapper.model.fit(X=train_feature, y=train_label, **fit_params)
        self.model_wrapper.show_feature_importance()
        save_as_pickle(self.model_wrapper.model, model_dir, self.save_model_name)

    def tune_hyperparam(self, path_to_tuning_config: str, model_dir: str) -> None:
        assert (
            self.data_loader.label_col is not None
        ), "self.data_loader.label_col must be declared in BaseDataLoader subclasses."
        train_data = extract_feature_label(
            self.data_loader.get_train_ds(self.train_full), self.data_loader.label_col
        )
        val_data = extract_feature_label(
            self.data_loader.get_val_ds(), self.data_loader.label_col
        )
        fit_params = self._get_fit_params(train_data, val_data)

        tuning_config = process_config_pb(path_to_tuning_config, is_tuning_config=True)
        tuning_params = self._get_tuning_params(tuning_config)

        assert (
            tuning_params is not None
        ), "_get_tuning_params must be declared in BaseBoostingTrainer subclasses"

        train_feature, train_label = train_data
        val_feature, val_label = val_data
        del train_data, val_data

        cv_feature = pd.concat([train_feature, val_feature], ignore_index=True)
        cv_label = pd.concat([train_label, val_label], ignore_index=True)

        # TODO: add more split strategies
        val_fold = [-1] * len(train_label) + [0] * len(val_label)

        ps = PredefinedSplit(val_fold)

        searcher_cls = factory.create(tuning_config.searcher.name)
        searcher = searcher_cls(
            self.model_wrapper.model,
            tuning_params,
            cv=ps,
            tuning_config=tuning_config,
            fit_params=fit_params,
        )

        assert (
            searcher.search is not None
        ), "Search class must be declared in BaseSearcher subclasses"

        searcher.fit(cv_feature, cv_label)
        searcher.create_report()
        searcher.save_model(model_dir, self.save_model_name)


class CatboostTrainer(BaseBoostingTrainer):
    def _get_fit_params(self, train_data, val_data):
        fit_params = {
            "eval_set": [val_data],
            **pb_to_dict(self.config.trainer.catboost_params),
        }
        return fit_params

    def _get_tuning_params(self, tuning_config):
        return pb_to_dict(tuning_config.catboost_tuning_params)


class LgbmTrainer(BaseBoostingTrainer):
    def _get_fit_params(self, train_data, val_data):
        fit_params = {
            "eval_set": [train_data, val_data],
            "eval_names": ["train", "val"],
            "eval_metric": self.config.metrics,
            "callbacks": [boosting_logger_eval(model="lgbm")],
            **pb_to_dict(self.config.trainer.lgbm_params),
        }
        return fit_params

    def _get_tuning_params(self, tuning_config):
        return pb_to_dict(tuning_config.lgbm_tuning_params)


class XGBTrainer(BaseBoostingTrainer):
    def _get_fit_params(self, train_data, val_data):
        fit_params = {
            "eval_set": [train_data, val_data],
            "eval_metric": list(self.config.metrics),
            "callbacks": [boosting_logger_eval(model="xgb")],
            **pb_to_dict(self.config.trainer.xgb_params),
        }
        return fit_params

    def _get_tuning_params(self, tuning_config):
        return pb_to_dict(tuning_config.xgb_tuning_params)


class SklearnTrainer(BaseTrainer):
    def __init__(
        self,
        model_wrapper: model_wrappers.BaseModelWrapper,
        data_loader: data_loaders.BaseDataLoader,
        config,
    ):
        super(SklearnTrainer, self).__init__(model_wrapper, data_loader, config)
        # save as model_0 to make it similar to keras saved models
        self.save_model_name = "model_0"
        self.fit_params = pb_to_dict(self.config.trainer.sklearn_params)

    def train(self, model_dir: str) -> None:
        assert (
            self.data_loader.label_col is not None
        ), "self.data_loader.label_col must be declared in BaseDataLoader subclasses."
        train_feature, train_label = extract_feature_label(
            self.data_loader.get_train_ds(self.train_full), self.data_loader.label_col
        )
        val_data = extract_feature_label(
            self.data_loader.get_val_ds(), self.data_loader.label_col
        )

        self.model_wrapper.model.fit(X=train_feature, y=train_label, **self.fit_params)
        eval_val_result = self.model_wrapper.evaluate_ds(val_data)
        if eval_val_result is not None:
            logger.info(f"Validation result: {eval_val_result}")
        save_as_pickle(self.model_wrapper.model, model_dir, self.save_model_name)


def _convert_second(seconds):
    return str(datetime.timedelta(seconds=int(seconds)))
