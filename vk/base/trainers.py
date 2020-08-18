import datetime
import os
from abc import ABC, abstractmethod
from typing import List

import pandas as pd
import tensorflow as tf
from sklearn.model_selection import KFold

from vk.base import data_loaders, model_wrappers
from vk.utils.utils import save_as_pickle
from vk.utils import factory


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

    @abstractmethod
    def train(self, model_dir: str):
        pass

    def hyperparam_tuning(self):
        pass


class _KerasSaveModelCallback(tf.keras.callbacks.Callback):
    def __init__(self, model_dir):
        self.model_dir = model_dir

    def on_epoch_end(self, epoch, logs):
        print("\nval/train: {:2f}".format(logs["val_loss"] / logs["loss"]))
        save_path = os.path.join(self.model_dir, f"epoch_{epoch + 1}")
        print(f"Saving model to {save_path}")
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
        self.train_x = self.data_loader.get_train_ds()
        self.val_x = self.data_loader.get_val_ds()

        steps_per_epoch = None
        if isinstance(self.config.trainer.steps_per_epoch, int):
            steps_per_epoch = self.config.trainer.steps_per_epoch
        self.model_wrapper.model.fit(
            self.data_loader.get_train_ds(),
            epochs=self.config.trainer.num_epochs,
            steps_per_epoch=steps_per_epoch,
            verbose=self.config.trainer.verbose_training,
            validation_data=self.data_loader.get_val_ds(),
            callbacks=callbacks,
        )


class LgbmTrainer(BaseTrainer):
    def __init__(
        self,
        model_wrapper: model_wrappers.BaseModelWrapper,
        data_loader: data_loaders.BaseDataLoader,
        config,
    ):
        super(LgbmTrainer, self).__init__(model_wrapper, data_loader, config)
        self.train_features: List[str] = []

    def train(self, model_dir: str):
        assert (
            self.data_loader.label_col is not None
        ), "self.data_loader.label_col must be declared in BaseDataLoader subclasses."
        train_data = self.data_loader.get_train_ds().copy()
        val_data = self.data_loader.get_val_ds().copy()
        train_label = train_data.pop(self.data_loader.label_col)
        val_label = val_data.pop(self.data_loader.label_col)

        self.model_wrapper.feature_names = train_data.columns

        self.model_wrapper.model.fit(
            X=train_data,
            y=train_label,
            eval_set=[(train_data, train_label), (val_data, val_label)],
            eval_names=["train", "val"],
            eval_metric=self.config.metrics,
            verbose=True,
        )

        self.model_wrapper.show_feature_importance()
        save_as_pickle(self.model_wrapper.model, model_dir, 'final')

    def get_feature_names(self):
        assert len(self.feature_names) > 0
        return self.feature_names


class XGBTrainer(BaseTrainer):
    def __init__(
        self,
        model_wrapper: model_wrappers.BaseModelWrapper,
        data_loader: data_loaders.BaseDataLoader,
        config,
    ):
        super(XGBTrainer, self).__init__(model_wrapper, data_loader, config)

    def train(self, model_dir: str):
        assert (
            self.data_loader.label_col is not None
        ), "self.data_loader.label_col must be declared in BaseDataLoader subclasses."
        train_data = self.data_loader.get_train_ds().copy()
        val_data = self.data_loader.get_val_ds().copy()
        train_label = train_data.pop(self.data_loader.label_col)
        val_label = val_data.pop(self.data_loader.label_col)

        self.model_wrapper.model.fit(
            X=train_data,
            y=train_label,
            eval_set=[(train_data, train_label), (val_data, val_label)],
            eval_metric=self.config.metrics,
            verbose=True,
            early_stopping_rounds=self.config.trainer.params.get(
                "early_stopping_rounds", 20
            ),
        )

        self.model_wrapper.show_feature_importance()
        save_as_pickle(self.model_wrapper.model, model_dir, 'final')

    def hyperparam_tuning(self):
        # split data and label
        train_data = self.data_loader.get_train_ds().copy()
        train_label = train_data.pop(self.data_loader.label_col)

        k_fold = KFold(n_splits=self.config.tuning.num_folds)
        search_cls = factory.create(self.config.tuning.search)
        search = search_cls(
            self.model_wrapper.model,
            self.config.tuning.param,
            cv=k_fold,
            scoring=self.config.tuning.score,
            verbose=1,
            return_train_score=True,
        )
        search.fit(train_data, train_label)
        model = search.best_estimator_
        best_idx = search.best_index_

        # create report
        grid_results = pd.DataFrame(search.cv_results_)
        cv_mean = abs(grid_results.loc[best_idx, "mean_test_score"])
        cv_std = grid_results.loc[best_idx, "std_test_score"]
        print("----------------------")
        print(model)
        print("----------------------")
        print("best params: ", search.best_params_)
        print("----------------------")
        print("cross_val: mean=", cv_mean, ", std=", cv_std)


def _convert_second(seconds):
    return str(datetime.timedelta(seconds=int(seconds)))
