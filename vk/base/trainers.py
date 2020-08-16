import datetime
import os
import time
from abc import ABC, abstractmethod
from typing import List

import tensorflow as tf

from vk.base import data_loaders, models


class BaseTrainer(ABC):
    def __init__(
        self, model: models.BaseModel, data_loader: data_loaders.BaseDataLoader, config
    ):
        self.model = model
        self.data_loader = data_loader
        self.config = config

    @abstractmethod
    def train(self, model_dir: str):
        pass


class _KerasSaveModelCallback(tf.keras.callbacks.Callback):
    def __init__(self, model_dir):
        self.model_dir = model_dir

    def on_epoch_end(self, epoch, logs):
        print("\nval/train: {:2f}".format(logs["val_loss"] / logs["loss"]))
        save_path = os.path.join(self.model_dir, f"epoch_{epoch+1}")
        print(f"Saving model to {save_path}")
        self.model.save_weights(save_path)


class KerasTrainer(BaseTrainer):
    def __init__(
        self, model: models.BaseModel, data_loader: data_loaders.BaseDataLoader, config
    ):
        super(KerasTrainer, self).__init__(model, data_loader, config)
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
        self.model.model.fit(
            self.data_loader.get_train_ds(),
            epochs=self.config.trainer.num_epochs,
            steps_per_epoch=steps_per_epoch,
            verbose=self.config.trainer.verbose_training,
            validation_data=self.data_loader.get_val_ds(),
            callbacks=callbacks,
        )


class LgbmTrainer(BaseTrainer):
    def __init__(
        self, model: models.BaseModel, data_loader: data_loaders.BaseDataLoader, config
    ):
        super(LgbmTrainer, self).__init__(model, data_loader, config)

    def train(self, model_dir: str):
        assert (
            self.data_loader.label_col is not None
        ), "self.data_loader.label_col must be declared in BaseDataLoader subclasses."
        train_data = self.data_loader.get_train_ds().copy()
        val_data = self.data_loader.get_val_ds().copy()
        train_label = train_data.pop(self.data_loader.label_col)
        val_label = val_data.pop(self.data_loader.label_col)

        self.model.model.fit(
            X=train_data,
            y=train_label,
            eval_set=[(train_data, train_label), (val_data, val_label)],
            eval_names=["train", "val"],
            eval_metric=self.config.metrics,
            verbose=True,
        )
        # TODO: save models during trainining


class XGBTrainer(BaseTrainer):
    def __init__(
        self, model: models.BaseModel, data_loader: data_loaders.BaseDataLoader, config
    ):
        super(XGBTrainer, self).__init__(model, data_loader, config)

    def train(self, model_dir: str):
        assert (
            self.data_loader.label_col is not None
        ), "self.data_loader.label_col must be declared in BaseDataLoader subclasses."
        train_data = self.data_loader.get_train_ds().copy()
        val_data = self.data_loader.get_val_ds().copy()
        train_label = train_data.pop(self.data_loader.label_col)
        val_label = val_data.pop(self.data_loader.label_col)

        self.model.model.fit(
            X=train_data,
            y=train_label,
            eval_set=[(train_data, train_label), (val_data, val_label)],
            eval_metric="rmse",
            verbose=True,
        )
        # TODO: save models during trainining


# TODO: deprecate this
class BaseTfTrainer(BaseTrainer):
    def __init__(
        self,
        model: models.BaseTfModel,
        data_loader: data_loaders.BaseDataLoader,
        config,
    ):
        super().__init__(model, data_loader, config)
        self.optimizer = tf.keras.optimizers.Adam()
        self.loss_object = model.loss_object
        self.train_loss = tf.keras.metrics.Mean(name="train_loss")
        self.val_loss = tf.keras.metrics.Mean(name="val_loss")

        self.train_metrics = model.metrics(name_prefix="train")
        self.val_metrics = model.metrics(name_prefix="val")
        self.total_steps_per_epoch = -1
        self.num_steps_to_print = 10
        self.start_epoch_at = 0.0  # to keep track running time

    def train(self, model_dir: str):
        for epoch in range(self.config.trainer.num_epochs):
            self.start_epoch_at = time.time()
            self.train_loss.reset_states()
            self.val_loss.reset_states()
            for i in range(len(self.train_metrics)):
                self.train_metrics[i].reset_states()
                self.val_metrics[i].reset_states()
            for step, (inputs, labels) in enumerate(self.data_loader.get_train_ds()):
                self._train_step(inputs, labels)
                self._print_step(step, epoch)

            for inputs, labels in self.data_loader.get_val_ds():
                self._val_step(inputs, labels)

            self._print_epoch(epoch)
            if self.total_steps_per_epoch == -1:
                self.total_steps_per_epoch = step + 1
            self._save_model(model_dir, epoch + 1)

    def _save_model(self, model_dir: str, epoch: int) -> None:
        saved_model_dir = os.path.join(model_dir, f"epoch_{epoch}")
        print(f"Saving model to {saved_model_dir}")
        tf.saved_model.save(self.model.model, saved_model_dir)

    def _print_step(self, step, epoch):
        if (step + 1) % self.num_steps_to_print != 0:
            return
        template = "Epoch {:4d}, step: {:4d}/{:4d}, train loss: {:0.4f}"
        for metric in self.train_metrics:
            template += ", {}: {:0.4f}"  # name, value
        template += ", since start epoch: {}"

        format_tuple = (
            epoch + 1,
            step + 1,
            self.total_steps_per_epoch,
            self.train_loss.result(),
        )
        for metric in self.train_metrics:
            format_tuple += (metric.name, metric.result())
        format_tuple += (_convert_second(time.time() - self.start_epoch_at),)

        print(template.format(*format_tuple), end="\r", flush=True)

    def _print_epoch(self, epoch):
        template = "Epoch {:4d}, train loss: {:0.4f}"
        for metric in self.train_metrics:
            template += ", {}: {:0.4f}"  # name, value
        template += "; val loss: {:0.4f}"
        for metric in self.val_metrics:
            template += ", {}: {:0.4f}"
        template += ", total running time: {}"

        format_tuple = (epoch + 1, self.train_loss.result())
        for metric in self.train_metrics:
            format_tuple += (metric.name, metric.result())
        format_tuple += (self.val_loss.result(),)
        for metric in self.val_metrics:
            format_tuple += (metric.name, metric.result())
        format_tuple += (_convert_second(time.time() - self.start_epoch_at),)

        print(template.format(*format_tuple))

    @tf.function
    def _train_step(self, inputs, labels):
        with tf.GradientTape() as tape:
            # training=True is only needed if there are layers with different
            # behavior during training versus inference (e.g. Dropout).
            predictions = self.model.model(inputs, training=True)
            loss = self.loss_object(labels, predictions)
        gradients = tape.gradient(loss, self.model.model.trainable_variables)
        self.optimizer.apply_gradients(
            zip(gradients, self.model.model.trainable_variables)
        )

        self.train_loss(loss)
        for i in range(len(self.train_metrics)):
            self.train_metrics[i].update_state(
                labels, self.model.post_predict(predictions)
            )

    @tf.function
    def _val_step(self, inputs, labels):
        # training=False is only needed if there are layers with different
        # behavior during training versus inference (e.g. Dropout).
        predictions = self.model.model(inputs, training=False)
        t_loss = self.loss_object(labels, predictions)
        self.val_loss(t_loss)
        for i in range(len(self.val_metrics)):
            self.val_metrics[i].update_state(
                labels, self.model.post_predict(predictions)
            )


def _convert_second(seconds):
    return str(datetime.timedelta(seconds=int(seconds)))
