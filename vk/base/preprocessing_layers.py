from typing import List

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers.experimental import preprocessing as keras_layers

from vk.utils import utils


class FeatureColumnLayer(keras.layers.Layer):
    def __init__(self, name: str):
        self._name = name
        self._is_embedding_layer = None
        super(FeatureColumnLayer, self).__init__(name=self._name)

    def get_name(self):
        return self._name

    @property
    def is_embedding_layer(self):
        assert (
            self._is_embedding_layer is not None
        ), "self._is_embedding_layer has not been set. Please set it first."
        return self._is_embedding_layer

    @is_embedding_layer.setter
    def is_embedding_layer(self, val):
        """Set feature names during training. This should be set only once."""
        assert (
            self._is_embedding_layer is None
        ), f"feature_names has been set before, feature_names = {self.feature_names}"
        self._is_embedding_layer = val


class OnehotEncoding(FeatureColumnLayer):
    """Convert encoded input to one-hot."""

    def __init__(self, col_name: str, depth: int):
        name = f"onehot_{col_name}"
        super(OnehotEncoding, self).__init__(name=name)
        self.col_name = col_name
        self.depth = depth
        self.is_embedding_layer = False

    def call(self, inputs):
        return tf.reshape(
            tf.one_hot(inputs[self.col_name], depth=self.depth), shape=[-1, self.depth]
        )


class OnehotEncodingWithVocabList(FeatureColumnLayer):
    """Convert a category feature to one hot using a vocab file, allow oov values."""

    def __init__(self, col_name: str, vocab_list: List, num_oov_buckets: int):
        name = f"onehot_vocab_list_{col_name}"
        super().__init__(name=name)
        self.col_name = col_name
        len_vocab = len(vocab_list)
        indices = tf.range(len_vocab, dtype=tf.int64)
        vocab_list = [str(val) for val in vocab_list]
        table_init = tf.lookup.KeyValueTensorInitializer(vocab_list, indices)
        self.table = tf.lookup.StaticVocabularyTable(table_init, num_oov_buckets)
        self.depth = len_vocab + num_oov_buckets
        self.is_embedding_layer = False

    def call(self, inputs):
        cat_indices = self.table.lookup(inputs[self.col_name])
        return tf.one_hot(cat_indices, depth=self.depth)


class OnehotEncodingWithVocabFile(FeatureColumnLayer):
    """Convert a category feature to one hot using a vocab file, allow oov values.

    In the vocab file, each line represent one category value.
    """

    def __init__(self, col_name: str, vocab_file: str, num_oov_buckets: int):
        name = f"onehot_vocab_file_{col_name}"
        super().__init__(name=name)
        self.col_name = col_name
        len_vocab = utils.get_file_lines(vocab_file)
        table_init = tf.lookup.TextFileInitializer(
            vocab_file,
            key_dtype=tf.string,
            key_index=tf.lookup.TextFileIndex.WHOLE_LINE,
            value_dtype=tf.int64,
            value_index=tf.lookup.TextFileIndex.LINE_NUMBER,
        )
        self.table = tf.lookup.StaticVocabularyTable(table_init, num_oov_buckets)
        self.depth = len_vocab + num_oov_buckets
        self.is_embedding_layer = False

    def call(self, inputs):
        cat_indices = self.table.lookup(inputs[self.col_name])
        return tf.one_hot(cat_indices, depth=self.depth)


class HashOnehotEncoding(FeatureColumnLayer):
    """Hash input followed by OnehotEncoding.

    Number of categories = Number of hash buckets
    """

    def __init__(self, col_name: str, num_hash_buckets: int):
        name = f"hash_onehot_{col_name}"
        super(HashOnehotEncoding, self).__init__(name=name)
        self.col_name = col_name
        self.num_hash_buckets = num_hash_buckets
        self.layer_hash = keras_layers.Hashing(num_bins=num_hash_buckets)
        self.is_embedding_layer = False

    def call(self, inputs):
        return tf.one_hot(
            self.layer_hash(inputs[self.col_name]), depth=self.num_hash_buckets
        )


class Bucketizing(FeatureColumnLayer):
    """Convert numeric input to buckets using bins."""

    def __init__(self, col_name: str, bins: List):
        name = f"bucketized_{col_name}"
        super(Bucketizing, self).__init__(name=name)
        self.col_name = col_name
        self.layer = keras_layers.Discretization(bins=bins)
        self.is_embedding_layer = False

    def call(self, inputs):
        return tf.reshape(self.layer(inputs[self.col_name]), shape=(-1, 1))


class BucketizeOnehotEncoding(FeatureColumnLayer):
    """Convert numeric input to buckets then apply one-hot encodding."""

    def __init__(self, col_name: str, bins: List):
        name = f"bucketized_onehot_{col_name}"
        super(BucketizeOnehotEncoding, self).__init__(name=name)
        self.col_name = col_name
        self.layer_bucket = keras_layers.Discretization(bins=bins)
        self.depth = len(bins) + 1
        self.is_embedding_layer = False

    def call(self, inputs):
        return tf.one_hot(self.layer_bucket(inputs[self.col_name]), self.depth)


class DirectNumeric(FeatureColumnLayer):
    def __init__(self, col_name: str):
        name = f"numeric_{col_name}"
        super(DirectNumeric, self).__init__(name=name)
        self.col_name = col_name
        self.is_embedding_layer = False

    def call(self, inputs):
        # need to reshape for concatenate with embddings
        return tf.reshape(inputs[self.col_name], shape=(-1, 1))


class CategoryEmbedding(FeatureColumnLayer):
    """input is a already encoded categorical feature"""

    def __init__(self, col_name: str, input_dim: int, output_dim: int):
        name = f"emb_{col_name}"
        super(CategoryEmbedding, self).__init__(name=name)
        self.col_name = col_name
        self.output_dim = output_dim
        self.layer_embedding = keras.layers.Embedding(input_dim, output_dim)
        self.is_embedding_layer = True

    def call(self, inputs):
        return tf.reshape(
            self.layer_embedding(inputs[self.col_name]), shape=[-1, self.output_dim]
        )


class HashCategoryEmbedding(FeatureColumnLayer):
    """Hash input then apply embedding."""

    def __init__(self, col_name: str, num_hash_buckets: int, embedding_width: int):
        name = f"hash_emb_{col_name}"
        super(HashCategoryEmbedding, self).__init__(name=name)
        self.col_name = col_name
        self.embedding_width = embedding_width
        self.layer_hash = keras_layers.Hashing(num_bins=num_hash_buckets)
        self.layer_embedding = keras.layers.Embedding(num_hash_buckets, embedding_width)
        self.is_embedding_layer = True

    def call(self, inputs):
        return tf.reshape(
            self.layer_embedding(self.layer_hash(inputs[self.col_name])),
            shape=[-1, self.embedding_width],
        )


class CrossHashEmbedding(FeatureColumnLayer):
    """Take Cross, then Hash, then do embedding."""

    def __init__(self, col_names: List[str], num_hash_buckets: int, output_dim: int):
        col_name = "_X_".join(col_names)
        super(CrossHashEmbedding, self).__init__(name=col_name)
        self.col_names = col_names
        self.layer_cross = keras_layers.CategoryCrossing()
        self.layer_hash = keras_layers.Hashing(num_bins=num_hash_buckets)
        self.layer_embedding = keras.layers.Embedding(num_hash_buckets, output_dim)
        self.is_embedding_layer = True

    def call(self, inputs):
        x = self.layer_cross(
            [tf.reshape(inputs[col_name], [-1, 1]) for col_name in self.col_names]
        )
        x = tf.reshape(x, shape=[-1])
        x = self.layer_hash(x)
        x = self.layer_embedding(x)
        return x
