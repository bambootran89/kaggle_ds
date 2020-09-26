from typing import List

import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import Dense

from vk.base import preprocessing_layers
from vk.base.model_wrappers import BaseKerasModelWrapper
from vk.utils.config import get_keras_optimizer


class _Model(Model):
    def __init__(self, config):
        super(_Model, self).__init__(config)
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


class KerasModelWrapper(BaseKerasModelWrapper):
    def __init__(self, config, data_loader):
        super().__init__(config, data_loader)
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
