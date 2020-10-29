import glob
import os

import pandas as pd

from vk.utils.logger import logger
from vk.utils.utils import reduce_df_mem_usage


class CombinedData:
    """
    Convert vnpt media data to csv files
    """

    def __init__(self):
        self.data_paths = [
            "Lowbalance",
            "Revenue",
            "Topup",
            "airtime_load",
            "member_log",
            "Subscriber",
            "MSC",
        ]
        self.sheet_names = [
            "Lowbalance",
            "Revenue",
            "Topup",
            "Airtime_load",
            "Member_log",
            "Subscriber",
            "MSC",
        ]
        # vnpt media data path
        self.source_path = os.path.join("data", "20201022")
        # describe_data.xlsx have to be moved to vnpt media data folder
        self.describe_data = "describe_data.xlsx"

    def _combine_data(self, data_path, sheet_name):
        sheet_df = pd.read_excel(
            os.path.join(self.source_path, self.describe_data), sheet_name=sheet_name
        )
        data_path = os.path.join(self.source_path, data_path)
        all_data_filenames = glob.glob(os.path.join(data_path, "part-*"))
        # trick to avoid bug
        cols_name = list(sheet_df.columns) + ["unused_col"]
        df = pd.concat(
            (pd.read_csv(f, header=None, names=cols_name) for f in all_data_filenames)
        )
        df.drop(columns="unused_col", inplace=True)
        return reduce_df_mem_usage(df)

    def run(self):
        for data_path, sheet_name in zip(self.data_paths, self.sheet_names):
            logger.info(f"Combining {data_path}...")
            df = self._combine_data(data_path, sheet_name)
            df.to_csv(os.path.join("data", data_path.lower() + ".csv"), index=False)
        logger.info("Done!")


if __name__ == "__main__":
    CombinedData().run()
