import os
import typing

import pandas as pd
from scipy.special import softmax

from vk.base.pipelines import BasePipeline
from vk.zimnat.create_tiny_data import SAMPLE_SUBMISSION_FILENAME


class Pipeline(BasePipeline):
    def _create_submission_df(self):
        preds = self.model_wrapper.predict(self.get_sub_ds())
        sub_df = self.data_loader.get_sub_df()
        sub_df["logit"] = preds

        # drop unrelated columns
        keep_cols = ["ID", "product_index", "logit"]
        sub_df = sub_df[keep_cols]

        sub_df = self._calibrate_pred(sub_df)
        sub_df = self._insert_known_labels(sub_df)

        return sub_df

    def _calibrate_pred(self, df):
        df["Label"] = 0
        IDs = df["ID"].unique()
        for ID in IDs:
            df_id = df[df.ID == ID]
            df.loc[df.ID == ID, "Label"] = softmax(df_id["logit"])
        pcode_by_index = {
            val: key for key, val in self.data_loader.product_code_mapping.items()
        }
        df["PCODE"] = df["product_index"].map(pcode_by_index)
        df["ID X PCODE"] = df["ID"] + " X " + df["PCODE"]
        df.drop(columns=["ID", "PCODE", "logit"], inplace=True)
        return df

    def _insert_known_labels(self, df):
        sample_sub_path = os.path.join(
            self.data_loader.data_dir, SAMPLE_SUBMISSION_FILENAME
        )
        sample_sub_df = pd.read_csv(sample_sub_path)
        sample_sub_df = override_df(df, sample_sub_df, id_cols=["ID X PCODE"])
        return sample_sub_df


# TODO: move to a common place
def override_df(
    df_src: pd.DataFrame,
    df_dst: pd.DataFrame,
    id_cols: typing.Union[str, typing.List[str]],
) -> pd.DataFrame:
    """Override predictions in sub_path_dst by predictions in sub_path_src. Save result
    to sub_path_res."""
    df_dst.set_index(id_cols, inplace=True)
    df_dst.update(df_src.set_index(id_cols))
    df_dst.reset_index(inplace=True)
    return df_dst
