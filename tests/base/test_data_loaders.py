import os
import tempfile
import unittest
from collections import Counter

import pandas as pd

from vk.base import data_loaders


class TestEncodeLabelSaveSummary(unittest.TestCase):
    def test_1(self):
        data_dict = {
            "col1": ["a", "b", "c", "a", "b", "a"],
            "col2": ["x", "y", "z", "z", "y", "x"],
        }
        data = pd.DataFrame(data_dict)
        with tempfile.TemporaryDirectory() as base_dir:
            _ = data_loaders.encode_label_save_summary(data, base_dir, "col1")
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
