from typing import List

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import Dense

from vk.base import preprocessing_layers
from vk.base.model_wrappers import BaseKerasModelWrapper
from vk.utils.config import get_keras_optimizer
from vk.utils.logger import logger


class _Model(keras.Model):
    def __init__(self, config):
        super(_Model, self).__init__()
        self.batch_size = config.data_loader.batch_size
        self.embeddings = [
            preprocessing_layers.OnehotEncoding("Title", 6),
            preprocessing_layers.CategoryEmbedding("Embarked", 4, 2),
            preprocessing_layers.OnehotEncoding("Pclass", 4),
            preprocessing_layers.OnehotEncoding("Sex", 3),
            preprocessing_layers.DirectNumeric("Age"),
            preprocessing_layers.DirectNumeric("Fare"),
            preprocessing_layers.DirectNumeric("Parch"),
            preprocessing_layers.DirectNumeric("SibSp"),
            preprocessing_layers.DirectNumeric("Family_size"),
            preprocessing_layers.CrossHashEmbedding(["BucketizedAge", "Sex"], 6, 2),
        ]
        self.d1 = Dense(128, activation="relu")
        self.d2 = Dense(1)

    def call(self, x0):
        x = tf.concat([layer(x0) for layer in self.embeddings], axis=1)
        x = self.d1(x)
        return self.d2(x)

    def get_summary(self, x0):
        x0 = x0.element_spec[0]
        x0 = {
            k: keras.Input(shape=1, batch_size=self.batch_size, dtype=v.dtype, name=k)
            for k, v in x0.items()
        }
        summary_model = keras.Model(inputs=x0, outputs=self.call(x0))
        summary_model.summary(print_fn=logger.info)


class KerasModelWrapper(BaseKerasModelWrapper):
    def __init__(self, config):
        super().__init__(config)
        self.model = _Model(config)
        self.model.compile(
            loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
            metrics=self.metrics(name_prefix="train"),
            run_eagerly=True,
            optimizer=get_keras_optimizer(self.params),
        )
        self.name = "keras"

    @property
    def loss_object(self):
        return tf.keras.losses.BinaryCrossentropy(from_logits=True)

    def metrics(self, name_prefix: str) -> List[tf.keras.metrics.Metric]:
        return [tf.keras.metrics.BinaryAccuracy(name=f"{name_prefix}_acc")]

    def _post_predict(self, predictions):
        # prediction is logits, need to convert it to binary
        return tf.cast(tf.greater_equal(predictions, 0), tf.int8)
