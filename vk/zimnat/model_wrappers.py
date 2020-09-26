import typing

import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import Dense, Dot, Embedding

from vk.base import model_wrappers, preprocessing_layers


class _Model(Model):
    def __init__(self, config):
        super(_Model, self).__init__()
        self.user_embeddings = [
            preprocessing_layers.OnehotEncoding("sex", 2),
            preprocessing_layers.OnehotEncoding("branch_code", 9),
            preprocessing_layers.OnehotEncoding("occupation_code", 33),
            preprocessing_layers.OnehotEncoding("marital_status", 4),
        ]
        self.embedding_width = 16

        self.d1 = Dense(128, activation="relu")
        self.d2 = Dense(self.embedding_width)
        self.item_embedding = Embedding(21, self.embedding_width)
        self.dot_product = Dot(axes=1)

    def call(self, x0):
        x = tf.concat([layer(x0) for layer in self.user_embeddings], axis=1)
        x = self.d1(x)
        user = self.d2(x)
        item = tf.squeeze(self.item_embedding(x0["product_index"]))
        logit = self.dot_product([user, item])
        return logit


class KerasFactorizedModelWrapper(model_wrappers.BaseKerasModelWrapper):
    def __init__(self, config, data_loader):
        super().__init__(config, data_loader)
        self.model = _Model(config)
        self.model.compile(
            loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
            metrics=self.metrics(name_prefix="train"),
            run_eagerly=True,
            optimizer=tf.keras.optimizers.Adam(),
        )

    def loss_object(self):
        return tf.keras.losses.BinaryCrossentropy(from_logits=True)

    def metrics(self, name_prefix: str) -> typing.List[tf.keras.metrics.Metric]:
        return [tf.keras.metrics.BinaryCrossentropy(name=f"{name_prefix}_log_loss")]
