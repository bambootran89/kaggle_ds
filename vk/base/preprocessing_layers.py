from typing import List

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers.experimental import preprocessing as keras_layers

from vk.utils import utils


class OnehotEncoding(keras.layers.Layer):
    """Convert encoded input to one-hot."""

    def __init__(self, col_name: str, depth: int):
        super(OnehotEncoding, self).__init__()
        self.col_name = col_name
        self.depth = depth

    def call(self, inputs):
        return tf.reshape(
            tf.one_hot(inputs[self.col_name], depth=self.depth), shape=[-1, self.depth]
        )


class OnehotEncodingWithVocabList(keras.layers.Layer):
    """Convert a category feature to one hot using a vocab file, allow oov values."""

    def __init__(self, col_name: str, vocab_list: List, num_oov_buckets: int):
        super().__init__()
        self.col_name = col_name
        len_vocab = len(vocab_list)
        indices = tf.range(len_vocab, dtype=tf.int64)
        vocab_list = [str(val) for val in vocab_list]
        table_init = tf.lookup.KeyValueTensorInitializer(vocab_list, indices)
        self.table = tf.lookup.StaticVocabularyTable(table_init, num_oov_buckets)
        self.depth = len_vocab + num_oov_buckets

    def call(self, inputs):
        cat_indices = self.table.lookup(inputs[self.col_name])
        return tf.one_hot(cat_indices, depth=self.depth)


class OnehotEncodingWithVocabFile(keras.layers.Layer):
    """Convert a category feature to one hot using a vocab file, allow oov values.

    In the vocab file, each line represent one category value.
    """

    def __init__(self, col_name: str, vocab_file: str, num_oov_buckets: int):
        super().__init__()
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

    def call(self, inputs):
        cat_indices = self.table.lookup(inputs[self.col_name])
        return tf.one_hot(cat_indices, depth=self.depth)


class HashOnehotEncoding(keras.layers.Layer):
    """Hash input followed by OnehotEncoding.

    Number of categories = Number of hash buckets
    """

    def __init__(self, col_name: str, num_hash_buckets: int):
        super(HashOnehotEncoding, self).__init__()
        self.col_name = col_name
        self.num_hash_buckets = num_hash_buckets
        self.layer_hash = keras_layers.Hashing(num_bins=num_hash_buckets)

    def call(self, inputs):
        return tf.one_hot(
            self.layer_hash(inputs[self.col_name]), depth=self.num_hash_buckets
        )


class Bucketizing(keras.layers.Layer):
    """Convert numeric input to buckets using bins."""

    def __init__(self, col_name: str, bins: List):
        super(Bucketizing, self).__init__()
        self.col_name = col_name
        self.layer = keras_layers.Discretization(bins=bins)

    def call(self, inputs):
        return tf.reshape(self.layer(inputs[self.col_name]), shape=(-1, 1))


class BucketizeOnehotEncoding(keras.layers.Layer):
    """Convert numeric input to buckets then apply one-hot encodding."""

    def __init__(self, col_name: str, bins: List):
        super(BucketizeOnehotEncoding, self).__init__()
        self.col_name = col_name
        self.layer_bucket = keras_layers.Discretization(bins=bins)
        self.depth = len(bins) + 1

    def call(self, inputs):
        return tf.one_hot(self.layer_bucket(inputs[self.col_name]), self.depth)


class DirectNumeric(keras.layers.Layer):
    def __init__(self, col_name: str):
        super(DirectNumeric, self).__init__()
        self.col_name = col_name

    def call(self, inputs):
        # need to reshape for concatenate with embddings
        return tf.reshape(inputs[self.col_name], shape=(-1, 1))


class CategoryEmbedding(keras.layers.Layer):
    """input is a already encoded categorical feature"""

    def __init__(self, col_name: str, input_dim: int, output_dim: int):
        super(CategoryEmbedding, self).__init__()
        self.col_name = col_name
        self.output_dim = output_dim
        self.layer_embedding = keras.layers.Embedding(input_dim, output_dim)

    def call(self, inputs):
        return tf.reshape(
            self.layer_embedding(inputs[self.col_name]), shape=[-1, self.output_dim]
        )


class HashCategoryEmbedding(keras.layers.Layer):
    """Hash input then apply embedding."""

    def __init__(self, col_name: str, num_hash_buckets: int, embedding_width: int):
        super(HashCategoryEmbedding, self).__init__()
        self.col_name = col_name
        self.embedding_width = embedding_width
        self.layer_hash = keras_layers.Hashing(num_bins=num_hash_buckets)
        self.layer_embedding = keras.layers.Embedding(num_hash_buckets, embedding_width)

    def call(self, inputs):
        return tf.reshape(
            self.layer_embedding(self.layer_hash(inputs[self.col_name])),
            shape=[-1, self.embedding_width],
        )


class CrossHashEmbedding(keras.layers.Layer):
    """Take Cross, then Hash, then do embedding."""

    def __init__(self, col_names: List[str], num_hash_buckets: int, output_dim: int):
        super(CrossHashEmbedding, self).__init__()
        self.col_names = col_names
        self.layer_cross = keras_layers.CategoryCrossing()
        self.layer_hash = keras_layers.Hashing(num_bins=num_hash_buckets)
        self.layer_embedding = keras.layers.Embedding(num_hash_buckets, output_dim)

    def call(self, inputs):
        x = self.layer_cross(
            [tf.reshape(inputs[col_name], [-1, 1]) for col_name in self.col_names]
        )
        x = tf.reshape(x, shape=[-1])
        x = self.layer_hash(x)
        x = self.layer_embedding(x)
        return x
