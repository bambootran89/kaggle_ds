import os
import tempfile
import unittest

import pandas as pd
from qcore.asserts import AssertRaises, assert_eq

from vk.utils import features


class TestEncodeLabelSaveSummary(unittest.TestCase):
    def test_1(self):
        data_dict = {
            "col1": ["a", "b", "c", "a", "b", "a"],
            "col2": ["x", "y", "z", "z", "y", "x"],
        }
        data = pd.DataFrame(data_dict)
        with tempfile.TemporaryDirectory() as base_dir:
            _ = features.encode_label_save_summary(data, base_dir, "col1")
            filename = os.path.join(base_dir, "col1.csv")
            df = pd.read_csv(filename)
            expected_columns = ["original", "encoded", "count"]
            self.assertCountEqual(expected_columns, df.columns)

            expected_original = ["a", "b", "c"]
            self.assertCountEqual(expected_original, df["original"].tolist())

            expected_count = [1, 2, 3]
            self.assertCountEqual(expected_count, df["count"].tolist())

            expected_encoded = [0, 1, 2]
            self.assertCountEqual(expected_encoded, df["encoded"].tolist())


class TestVocabHelper(unittest.TestCase):
    def setUp(self):
        self.base_dir = tempfile.mkdtemp()
        self.vocab_helper = features.VocabHelper(self.base_dir)
        self.df = pd.DataFrame(
            {"col1": ["a", "b", "c", "a", "b", "a"], "col2": [1, 4, 2, 3, 6, 5]}
        )

    def test_from_df(self):
        self.vocab_helper.from_df(self.df, feature_name="col1")
        expected = pd.DataFrame(
            {"original": ["a", "b", "c"], "count": [3, 2, 1], "encoded": [0, 1, 2]}
        )
        pd.testing.assert_frame_equal(expected, self.vocab_helper.data)

    def test__check_if_valid(self):
        # assert that assrtion error raised when not initialized
        with AssertRaises(AssertionError) as assert_raises:
            self.vocab_helper._check_if_valid()

        assertion_error = assert_raises.expected_exception_found
        assert_eq(
            True,
            assertion_error.args[0].startswith(
                "CatFeature instance has not been initialized"
            ),
        )
        self.vocab_helper.from_df(self.df, "col1")
        # check that no assertion error
        self.vocab_helper._check_if_valid()

    def test_get_name_mapping(self):
        self.vocab_helper.from_df(self.df, "col1")
        expected = {"a": 0, "b": 1, "c": 2}
        got = self.vocab_helper.get_name_mapping()
        self.assertDictEqual(expected, got)

    def test_get_encoded_count_mapping(self):
        self.vocab_helper.from_df(self.df, "col1")
        expected = {0: 3, 1: 2, 2: 1}
        got = self.vocab_helper._get_encoded_count_mapping()
        self.assertDictEqual(expected, got)

    def test_save_to_csv(self):
        self.vocab_helper.from_df(self.df, "col1")
        self.vocab_helper.save_to_csv()
        # check that load ok
        self.vocab_helper.load_from_csv("col1")
        self.vocab_helper._check_if_valid()

    def test_get_encoded_values(self):
        self.vocab_helper.from_df(self.df, "col1")
        got = self.vocab_helper.get_encoded_values()
        expected = [0, 1, 2]
        self.assertCountEqual(expected, got)
        # num_val
        got = self.vocab_helper.get_encoded_values(num_val=2)
        expected = [0, 1]
        self.assertCountEqual(expected, got)
        # min_count
        got = self.vocab_helper.get_encoded_values(min_count=3)
        expected = [0]
        self.assertCountEqual(expected, got)

        # raise error if both num_val and min_count are positive
        with AssertRaises(AssertionError) as assert_raises:
            self.vocab_helper.get_encoded_values(num_val=1, min_count=2)

        assertion_error = assert_raises.expected_exception_found
        assert_eq(
            True,
            assertion_error.args[0].startswith(
                "num_val and min_count can not be both positive"
            ),
        )
