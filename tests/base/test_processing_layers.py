import tempfile

import pandas as pd
import tensorflow as tf
from qcore.asserts import assert_eq

from kfc.base import preprocessing_layers
from kfc.utils import dataset


class TestDirectNumeric:
    def test_1(self):
        df = pd.DataFrame({"a": [1, 2, 3]})
        inputs = dataset.df_to_tf_dataset(
            df, shuffle=False, label_col=None, batch_size=3
        )
        layer = preprocessing_layers.DirectNumeric("a")
        got = None
        for batch in inputs.take(1):
            got = layer(batch)
        expected = tf.constant([[1], [2], [3]], dtype=tf.int64)
        tf.debugging.assert_equal(expected, got)

    def test_2(self):
        df = pd.DataFrame({"a": [1, 2, 3]})
        inputs = dataset.df_to_tf_dataset(
            df, shuffle=False, label_col=None, batch_size=1
        )
        layer = preprocessing_layers.DirectNumeric("a")
        for batch in inputs.take(1):
            got = layer(batch)
        expected = tf.constant([[1]], dtype=tf.int64)
        tf.debugging.assert_equal(expected, got)


class TestOnehotEncoding:
    def test_shape(self):
        size = 2
        depth = 10
        df = pd.DataFrame({"a": [0, 2]})
        inputs = dataset.df_to_tf_dataset(
            df, shuffle=False, label_col=None, batch_size=size
        )
        layer = preprocessing_layers.OnehotEncoding("a", depth=depth)
        got = None
        for batch in inputs.take(1):
            got = layer(batch)
        assert_eq(got.shape, [size, depth])


class TestOnehotEncodingWithVocabList:
    def test_shape(self):
        vocab_list = ["a", "b", "c", "d"]
        layer = preprocessing_layers.OnehotEncodingWithVocabList(
            "col1", vocab_list, num_oov_buckets=1
        )
        inputs = dataset.df_to_tf_dataset(
            pd.DataFrame({"col1": ["a", "c", "e"]}),
            shuffle=False,
            label_col=None,
            batch_size=3,
        )
        got = None
        for batch in inputs.take(1):
            got = layer(batch)
        expected = tf.constant(
            [[1, 0, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 0, 1]], dtype=tf.float32
        )
        tf.debugging.assert_equal(expected, got)


class TestOnehotEncodingWithVocabFile:
    def test_shape(self):
        vocab_list = ["a", "b", "c", "d"]
        # creat vocab file
        with tempfile.NamedTemporaryFile(mode="w") as vocab_file_object:
            vocab_file = vocab_file_object.name
            for vocab in vocab_list:
                vocab_file_object.write(vocab + "\n")
                # need flush to get the writing done
                # https://stackoverflow.com/a/46004977/11871829
                vocab_file_object.flush()
            layer = preprocessing_layers.OnehotEncodingWithVocabFile(
                "col1", vocab_file, num_oov_buckets=1
            )
        inputs = dataset.df_to_tf_dataset(
            pd.DataFrame({"col1": ["a", "c", "e", "f"]}),
            shuffle=False,
            label_col=None,
            batch_size=4,
        )
        got = None
        for batch in inputs.take(1):
            got = layer(batch)
        expected = tf.constant(
            [[1, 0, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 0, 1], [0, 0, 0, 0, 1]],
            dtype=tf.float32,
        )
        tf.debugging.assert_equal(expected, got)


class TestBucketizing:
    def test_value(self):
        df = pd.DataFrame({"a": [0, 1.0, 3, 5, 7]})
        inputs = dataset.df_to_tf_dataset(
            df, shuffle=False, label_col=None, batch_size=5
        )
        layer = preprocessing_layers.Bucketizing("a", bins=[0.5, 2, 4])
        expected = tf.constant([[0], [1], [2], [3], [3]])
        got = None
        for batch in inputs.take(1):
            got = layer(batch)
        tf.debugging.assert_equal(expected, got)


class TestBucketizeOnehotEncoding:
    def test_shape(self):
        df = pd.DataFrame({"a": [0, 1.0, 3, 5, 7]})
        inputs = dataset.df_to_tf_dataset(
            df, shuffle=False, label_col=None, batch_size=5
        )
        layer = preprocessing_layers.BucketizeOnehotEncoding("a", bins=[0.5, 2, 4])
        got = None
        for batch in inputs.take(1):
            got = layer(batch)
        expected_shape = [5, 4]
        assert_eq(expected_shape, got.shape)


class TestHashingEncoding:
    def test_shape(self):
        num_hash_buckets = 3
        df = pd.DataFrame({"a": ["x", "y", "z", "t"]})
        inputs = dataset.df_to_tf_dataset(
            df, shuffle=False, label_col=None, batch_size=5
        )
        layer = preprocessing_layers.HashOnehotEncoding(
            "a", num_hash_buckets=num_hash_buckets
        )
        got = None
        for batch in inputs.take(1):
            got = layer(batch)
        assert_eq(got.shape, [4, num_hash_buckets])


class TestCategoryEmbedding:
    def test_shape(self):
        input_dim = 10
        output_dim = 2
        df = pd.DataFrame({"a": [1, 2, 3, 4, 5]})
        inputs = dataset.df_to_tf_dataset(
            df, shuffle=False, label_col=None, batch_size=5
        )
        layer = preprocessing_layers.CategoryEmbedding(
            "a", input_dim=input_dim, output_dim=output_dim
        )
        got = None
        for batch in inputs.take(1):
            got = layer(batch)
        assert_eq(got.shape, [5, output_dim])


class TestHashCategoryEmbedding:
    def test_shape(self):
        num_hash_buckets = 3
        embedding_width = 2
        df = pd.DataFrame({"a": ["x", "y", "z", "t"]})
        inputs = dataset.df_to_tf_dataset(
            df, shuffle=False, label_col=None, batch_size=5
        )
        layer = preprocessing_layers.HashCategoryEmbedding(
            "a", num_hash_buckets=num_hash_buckets, embedding_width=embedding_width
        )
        got = None
        for batch in inputs.take(1):
            got = layer(batch)
        assert_eq(got.shape, [4, embedding_width])


class TestCrossHashEmbdding:
    def test_shape(self):
        num_hash_buckets = 5
        output_dim = 2
        df = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": ["xx", "yy", "zz", "tt", "ww"]})
        inputs = dataset.df_to_tf_dataset(
            df, shuffle=False, label_col=None, batch_size=5
        )
        layer = preprocessing_layers.CrossHashEmbedding(
            ["a", "b"], num_hash_buckets=num_hash_buckets, output_dim=output_dim
        )
        got = None
        for batch in inputs.take(1):
            got = layer(batch)
        assert_eq(got.shape, [5, output_dim])
