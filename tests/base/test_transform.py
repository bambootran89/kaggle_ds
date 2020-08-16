import numpy as np
import pandas as pd
from qcore.asserts import AssertRaises, assert_eq

from kfc.base import transform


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
