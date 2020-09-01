import tempfile

import pandas as pd

from vk.sales import submission_utils


class TestOverrideSubmission:
    def test_1(self):
        sub_path_src = tempfile.NamedTemporaryFile().name
        sub_path_dst = tempfile.NamedTemporaryFile().name
        sub_path_res = tempfile.NamedTemporaryFile().name
        types = {"ID": "int32", "item_cnt_month": "float32"}
        df_src = pd.DataFrame({"ID": [1, 2], "item_cnt_month": [11, 12]})
        df_dst = pd.DataFrame({"ID": [1, 2, 3], "item_cnt_month": [13, 14, 15]})
        expected_df_res = pd.DataFrame(
            {"ID": [1, 2, 3], "item_cnt_month": [11, 12, 15]}
        ).astype(types)

        df_src.to_csv(sub_path_src, index=False)
        df_dst.to_csv(sub_path_dst, index=False)

        submission_utils.override_submission(sub_path_src, sub_path_dst, sub_path_res)
        df_res = pd.read_csv(sub_path_res).astype(types)
        pd.testing.assert_frame_equal(expected_df_res, df_res)


class TestCreateWeightedAverageSubmission:
    def test_1(self):
        sub_path_1 = tempfile.NamedTemporaryFile().name
        sub_path_2 = tempfile.NamedTemporaryFile().name
        sub_path_res = tempfile.NamedTemporaryFile().name
        types = {"ID": "int32", "item_cnt_month": "float32"}
        pd.DataFrame({"ID": [1, 2], "item_cnt_month": [11, 12.0]}).to_csv(
            sub_path_1, index=False
        )

        pd.DataFrame({"ID": [1, 2], "item_cnt_month": [33, 35.0]}).to_csv(
            sub_path_2, index=False
        )

        expected_df_res = pd.DataFrame(
            {"ID": [1, 2], "item_cnt_month": [22.0, 23.5]}
        ).astype(types)

        submission_utils.create_weighted_average_submission(
            [sub_path_1, sub_path_2],
            weights=[0.5, 0.5],
            res_submission_path=sub_path_res,
        )

        df_res = pd.read_csv(sub_path_res).astype(types)
        pd.testing.assert_frame_equal(expected_df_res, df_res)
