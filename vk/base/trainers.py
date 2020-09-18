import datetime
import os
from abc import ABC, abstractmethod
from typing import List, Tuple

import pandas as pd
import tensorflow as tf
from sklearn.model_selection import PredefinedSplit

from vk.base import data_loaders, model_wrappers
from vk.utils import factory
from vk.utils.config import pb_to_dict, process_config_pb
from vk.utils.dataset import extract_feature_label
from vk.utils.logger import logger
from vk.utils.utils import is_gpu_available, save_as_pickle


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


class _KerasSaveModelCallback(tf.keras.callbacks.Callback):
    def __init__(self, model_dir):
        self.model_dir = model_dir

    def on_epoch_end(self, epoch, logs):
        logger.info("\nval/train: {:2f}".format(logs["val_loss"] / logs["loss"]))
        save_path = os.path.join(self.model_dir, f"model_{epoch}")
        logger.info(f"Saving model to {save_path}")
        self.model.save_weights(save_path)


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
        callbacks = [_KerasSaveModelCallback(model_dir)]
        train_data = self.data_loader.get_train_ds(self.train_full)
        self.model_wrapper.model.get_summary(train_data)
        steps_per_epoch = None
        self.model_wrapper.model.fit(
            train_data,
            epochs=self.config.trainer.keras_params.num_epochs,
            steps_per_epoch=steps_per_epoch,
            verbose=self.config.trainer.keras_params.verbose_training,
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
        self.train_params = None
        # save as model_0 to make it similar to keras saved models
        self.save_model_name = "model_0"

    @abstractmethod
    def _fit(
        self,
        train_data: Tuple[pd.DataFrame, pd.Series],
        val_data: Tuple[pd.DataFrame, pd.Series],
    ):
        pass

    def _get_tuning_params(self, tuning_config):
        pass

    def train(self, model_dir: str) -> None:
        assert (
            self.train_params is not None
        ), "train_params must be declared in BaseBoostingTrainer subclasses"
        assert (
            self.data_loader.label_col is not None
        ), "self.data_loader.label_col must be declared in BaseDataLoader subclasses."
        train_data = extract_feature_label(
            self.data_loader.get_train_ds(self.train_full), self.data_loader.label_col
        )
        val_data = extract_feature_label(
            self.data_loader.get_val_ds(), self.data_loader.label_col
        )
        self._fit(train_data, val_data)
        self.model_wrapper.show_feature_importance()
        save_as_pickle(self.model_wrapper.model, model_dir, self.save_model_name)

    def tune_hyperparam(self, path_to_tuning_config: str, model_dir: str) -> None:
        assert (
            self.train_params is not None
        ), "train_params must be declared in BaseBoostingTrainer subclasses"
        assert (
            self.data_loader.label_col is not None
        ), "self.data_loader.label_col must be declared in BaseDataLoader subclasses."
        train_feature, train_label = extract_feature_label(
            self.data_loader.get_train_ds(self.train_full), self.data_loader.label_col
        )
        val_feature, val_label = extract_feature_label(
            self.data_loader.get_val_ds(), self.data_loader.label_col
        )

        tuning_config = process_config_pb(path_to_tuning_config, is_tuning_config=True)
        tuning_params = self._get_tuning_params(tuning_config)

        assert (
            tuning_params is not None
        ), "_get_tuning_params must be declared in BaseBoostingTrainer subclasses"

        cv_feature = pd.concat([train_feature, val_feature], ignore_index=True)
        cv_label = pd.concat([train_label, val_label], ignore_index=True)

        val_fold = [-1] * len(train_label) + [0] * len(val_label)

        ps = PredefinedSplit(val_fold)
        fit_params = self._get_fit_params(val_feature, val_label)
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

    def _get_fit_params(self, val_feature, val_label):
        fit_params = {
            "eval_set": [(val_feature, val_label)],
            "eval_metric": list(self.config.metrics),
            **self.train_params,
        }
        return fit_params


class CatboostTrainer(BaseBoostingTrainer):
    def __init__(
        self,
        model_wrapper: model_wrappers.BaseModelWrapper,
        data_loader: data_loaders.BaseDataLoader,
        config,
    ):
        super(CatboostTrainer, self).__init__(model_wrapper, data_loader, config)
        self.train_params = pb_to_dict(self.config.trainer.catboost_params)

    def _fit(
        self,
        train_data: Tuple[pd.DataFrame, pd.Series],
        val_data: Tuple[pd.DataFrame, pd.Series],
    ):
        train_feature, train_label = train_data
        val_feature, val_label = val_data
        # Multiple eval sets are not supported on GPU for CatBoost
        if not is_gpu_available:
            eval_set = [(train_feature, train_label), (val_feature, val_label)]
        else:
            eval_set = [(val_feature, val_label)]
        self.model_wrapper.model.fit(
            X=train_feature, y=train_label, eval_set=eval_set, **self.train_params
        )

    def _get_fit_params(self, val_feature, val_label):
        fit_params = super()._get_fit_params(val_feature, val_label)
        # remove eval_metric in order to work with fit_params in searcher
        fit_params.pop("eval_metric", None)
        return fit_params

    def _get_tuning_params(self, tuning_config):
        return pb_to_dict(tuning_config.catboost_tuning_params)


class LgbmTrainer(BaseBoostingTrainer):
    def __init__(
        self,
        model_wrapper: model_wrappers.BaseModelWrapper,
        data_loader: data_loaders.BaseDataLoader,
        config,
    ):
        super(LgbmTrainer, self).__init__(model_wrapper, data_loader, config)
        self.train_features: List[str] = []
        self.train_params = pb_to_dict(self.config.trainer.lgbm_params)

    def _fit(
        self,
        train_data: Tuple[pd.DataFrame, pd.Series],
        val_data: Tuple[pd.DataFrame, pd.Series],
    ):
        train_feature, train_label = train_data
        val_feature, val_label = val_data
        self.model_wrapper.feature_names = train_feature.columns

        self.model_wrapper.model.fit(
            X=train_feature,
            y=train_label,
            eval_set=[(train_feature, train_label), (val_feature, val_label)],
            eval_names=["train", "val"],
            eval_metric=self.config.metrics,
            **self.train_params,
        )

    def _get_tuning_params(self, tuning_config):
        return pb_to_dict(tuning_config.lgbm_tuning_params)


class XGBTrainer(BaseBoostingTrainer):
    def __init__(
        self,
        model_wrapper: model_wrappers.BaseModelWrapper,
        data_loader: data_loaders.BaseDataLoader,
        config,
    ):
        super(XGBTrainer, self).__init__(model_wrapper, data_loader, config)
        self.train_params = pb_to_dict(self.config.trainer.xgb_params)

    def _fit(
        self,
        train_data: Tuple[pd.DataFrame, pd.Series],
        val_data: Tuple[pd.DataFrame, pd.Series],
    ):
        train_feature, train_label = train_data
        val_feature, val_label = val_data
        self.model_wrapper.model.fit(
            X=train_feature,
            y=train_label,
            eval_set=[(train_feature, train_label), (val_feature, val_label)],
            eval_metric=list(self.config.metrics),
            **self.train_params,
        )

    def _get_tuning_params(self, tuning_config):
        return pb_to_dict(tuning_config.xgb_tuning_params)


def _convert_second(seconds):
    return str(datetime.timedelta(seconds=int(seconds)))
