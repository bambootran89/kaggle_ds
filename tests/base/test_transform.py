import os
import tempfile

import numpy as np
import pandas as pd
from qcore.asserts import AssertRaises, assert_eq

from vk.base import transform


class TestDfCategoryTrimmer:
    @classmethod
    def setup_class(cls):
        cls.train1 = pd.DataFrame(
            {
                "col1": range(11),
                "col2": [
                    "a",
                    "a",
                    "a",
                    "b",
                    "b",
                    "b",
                    "c",
                    "c",
                    np.nan,
                    np.nan,
                    np.nan,
                ],
            }
        )
        cls.test1 = pd.DataFrame(
            {"col1": range(6), "col2": ["a", "b", "c", np.nan, "e", "e"]}
        )
        cls.train2 = pd.DataFrame(
            {
                "col1": range(10),
                "col2": ["a", "a", "a", "a", "b", "b", "c", "c", "d", "e"],
            }
        )

    def test_two_nones(self):
        with AssertRaises(AssertionError) as assert_raises:
            _ = transform.DfCategoryTrimmer(col_name="a", num_unique=3, min_count=1)

        assertion_error = assert_raises.expected_exception_found
        assert_eq(
            True, assertion_error.args[0].startswith("At most one not None among")
        )

    def test_all_nones(self):
        trimmer = transform.DfCategoryTrimmer(col_name="col2", other_category="z")
        trimmer.fit(self.train1)
        got = trimmer.transform(self.test1)
        expected = pd.DataFrame(
            {"col1": range(6), "col2": ["a", "b", "c", "z", "z", "z"]}
        )
        pd.testing.assert_frame_equal(expected, got)

    def test_num_unique(self):
        trimmer = transform.DfCategoryTrimmer(
            col_name="col2", num_unique=2, other_category="z"
        )
        trimmer.fit(self.train1)
        got = trimmer.transform(self.test1)
        expected = pd.DataFrame(
            {"col1": range(6), "col2": ["a", "b", "z", "z", "z", "z"]}
        )
        pd.testing.assert_frame_equal(expected, got)

    def test_min_count(self):
        trimmer = transform.DfCategoryTrimmer(
            col_name="col2", min_count=3, other_category="x"
        )
        trimmer.fit(self.train1)
        got = trimmer.transform(self.test1)
        expected = pd.DataFrame(
            {"col1": range(6), "col2": ["a", "b", "x", "x", "x", "x"]}
        )
        pd.testing.assert_frame_equal(expected, got)

    def test_min_ratio(self):
        trimmer = transform.DfCategoryTrimmer(
            col_name="col2", min_ratio=0.2, other_category="y"
        )
        trimmer.fit(self.train1)
        got = trimmer.transform(self.train2)
        expected = pd.DataFrame(
            {
                "col1": range(10),
                "col2": ["a", "a", "a", "a", "b", "b", "c", "c", "y", "y"],
            }
        )
        pd.testing.assert_frame_equal(expected, got)


class TestDfPipeline:
    @classmethod
    def setup_class(cls):
        cls.df = pd.DataFrame({"col1": ["a", "a", np.nan, "b"]})
        cls.pipeline = transform.DfPipeline(
            transformers=[
                transform.DfFillNanByConstant("col1", "b"),
                transform.DfCategoryTrimmer("col1", num_unique=2, other_category="x"),
            ]
        )

    def test_raise_if_not_fitted(self):
        with AssertRaises(AssertionError) as assert_raises:
            _ = self.pipeline.transform(self.df)

        assertion_error = assert_raises.expected_exception_found
        assert_eq(
            True,
            assertion_error.args[0].startswith("Transformers must be fitted first"),
        )

    def test_2(self):
        df = self.pipeline.fit_transform(self.df)
        expected_df = pd.DataFrame({"col1": ["a", "a", "b", "b"]})
        pd.testing.assert_frame_equal(expected_df, df)


class TestDfMinMaxScaler:
    def test_1(self):
        df1 = pd.DataFrame({"col1": [1, 2, 3], "col2": ["a", "b", "c"]})
        df2 = pd.DataFrame({"col1": [1.5, 2.5], "col2": ["a", "c"]})
        expected_df2 = pd.DataFrame({"col1": [0.25, 0.75], "col2": ["a", "c"]})
        transformer = transform.DfMinMaxScaler("col1", feature_range=(0, 1))
        transformer.fit(df1)
        got = transformer.transform(df2)
        pd.testing.assert_frame_equal(expected_df2, got)


class TestDfLabelEncoder:
    # TODO: use pytest setup
    @classmethod
    def setup_class(cls):
        cls.data = pd.DataFrame({"a": ["aa", "bb", "zz"]})
        cls.data_2 = pd.DataFrame({"a": ["aa", "zz", "zz", "yy"]})

    def test_transform(self):
        clf = transform.DfLabelEncoder(col_name="a")
        clf.fit(self.data)
        transformed_data = clf.transform(self.data_2)  # Unknown 0, aa 1, bb 2, zz 3
        expected_transformed_data = pd.DataFrame(data={"a": [1, 3, 3, 0]})
        pd.testing.assert_frame_equal(expected_transformed_data, transformed_data)

    def test_with_custom_unknown_name(self):
        clf = transform.DfLabelEncoder(col_name="a", unknown_name="uu")
        clf.fit(self.data)
        transformed_data = clf.transform(self.data_2)  # aa 0, bb 1, uu 2, zz 3
        expected_transformed_data = pd.DataFrame(data={"a": [0, 3, 3, 2]})
        pd.testing.assert_frame_equal(expected_transformed_data, transformed_data)

    def test_save_file(self):
        with tempfile.TemporaryDirectory() as mapping_dir:
            clf = transform.DfLabelEncoder(col_name="a", mapping_dir=mapping_dir)
            clf.fit(self.data)
            expected_df = pd.DataFrame(
                data={
                    "raw_value": ["Unknown", "aa", "bb", "zz"],
                    "encoding_value": [0, 1, 2, 3],
                }
            )
            got_df = pd.read_csv(os.path.join(mapping_dir, "a.csv"))
            pd.testing.assert_frame_equal(expected_df, got_df)
