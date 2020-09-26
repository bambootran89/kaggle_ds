import os
from typing import List

import tensorflow as tf
import tqdm
from tensorflow.keras import Model, layers

from vk.base import model_wrappers, preprocessing_layers
from vk.base.model_wrappers import BaseKerasModelWrapper
from vk.utils.features import VocabHelper
from vk.utils.utils import reduce_df_mem_usage


class ModelWrapper(model_wrappers.BaseModelWrapper):
    def __init__(self, config, data_loader):
        super(ModelWrapper, self).__init__(config, data_loader)
        self.metrics = self.config.metrics

    def predict(self, dataset):
        """prod of label being 1."""
        preds = []
        for chunk in tqdm.tqdm(dataset):
            chunk = reduce_df_mem_usage(chunk)
            chunk_preds = self.model.predict_proba(chunk)[:, 1]
            preds += list(chunk_preds)
        return preds


class LGBMModelWrapper(ModelWrapper, model_wrappers.LgbmClassifierModelWrapper):
    def predict_ds(self, dataset):
        return self.model.predict_proba(dataset)[:, 1]


class _Model(Model):
    def __init__(self, config):
        super(_Model, self).__init__(config)
        data_dir = config.data_loader.data_dir
        # hour_list = ["{0:02}".format(i) for i in range(24)]
        vocab_helper = VocabHelper(base_dir=os.path.join(data_dir, "preprocessed"))
        self.embeddings = [
            preprocessing_layers.OnehotEncodingWithVocabList(
                "ip", vocab_helper.get_encoded_values_from_csv("ip"), 1
            ),
            preprocessing_layers.OnehotEncodingWithVocabList(
                "app", vocab_helper.get_encoded_values_from_csv("app"), 1
            ),
            preprocessing_layers.OnehotEncodingWithVocabList(
                "device", vocab_helper.get_encoded_values_from_csv("device"), 1
            ),
            preprocessing_layers.OnehotEncodingWithVocabList(
                "os", vocab_helper.get_encoded_values_from_csv("os"), 1
            ),
            preprocessing_layers.OnehotEncodingWithVocabList(
                "channel", vocab_helper.get_encoded_values_from_csv("channel"), 1
            ),
            # preprocessing_layers.OnehotEncodingWithVocabList("hr", hour_list, 1),
            # preprocessing_layers.HashOnehotEncoding("ip", 300000),  # 277396
            # preprocessing_layers.HashOnehotEncoding("app", 700), # 706
            # preprocessing_layers.HashOnehotEncoding("device", 3475),  #3475
            # preprocessing_layers.HashOnehotEncoding("os", 800),  # 800
            # preprocessing_layers.HashOnehotEncoding("channel", 202), # 202
            # preprocessing_layers.HashCategoryEmbedding("ip", 200000, 16),
            # preprocessing_layers.HashCategoryEmbedding("app", 300, 8),
            # preprocessing_layers.HashCategoryEmbedding("device", 1000, 8),
            # preprocessing_layers.HashCategoryEmbedding("os", 800, 8),
            # preprocessing_layers.HashCategoryEmbedding("channel", 200, 8),
            # preprocessing_layers.CrossHashEmbedding(["device", "os"], 1000000, 128)
            # preprocessing_layers.CrossHashEmbedding(["device", "os"], 10000, 8),
            # preprocessing_layers.CrossHashEmbedding(["app", "channel"], 10000, 8)
        ]
        self.d1 = layers.Dense(32, activation="relu")
        self.d2 = layers.Dense(1)

    def call(self, x0):
        x = tf.concat([layer(x0) for layer in self.embeddings], axis=-1)
        x = self.d1(x)
        return tf.sigmoid(self.d2(x))


class KerasModelWrapper(BaseKerasModelWrapper):
    def __init__(self, config, data_loader):
        super(KerasModelWrapper, self).__init__(config, data_loader)
        self.model = _Model(config)
        self.model.compile(
            loss=tf.keras.losses.BinaryCrossentropy(from_logits=False),
            metrics=self.metrics(name_prefix="train"),
            run_eagerly=True,
            optimizer=tf.keras.optimizers.Adam(),
        )

    @property
    def loss_object(self):
        return tf.keras.losses.BinaryCrossentropy(from_logits=False)

    def metrics(self, name_prefix: str) -> List[tf.keras.metrics.Metric]:
        return [
            tf.keras.metrics.BinaryAccuracy(name=f"{name_prefix}_acc"),
            tf.keras.metrics.AUC(name=f"{name_prefix}_AUC"),
        ]

    def post_predict(self, predictions):
        # prediction is logits, need to convert it to probability
        return tf.sigmoid(predictions)

    def predict_ds(self, dataset):
        return self.predict(dataset)
