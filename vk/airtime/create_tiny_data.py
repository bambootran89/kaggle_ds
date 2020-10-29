import os
import random

import pandas as pd
from vk.utils.logger import logger


class TinyDataset:
    def __init__(self):
        self.input_dir = "./data"
        self.output_dir = "./data_tiny"
        self.num_record = 1000
        self.file_list = (["airtime_load.csv", "lowbalance.csv", "member_log.csv",
                           "msc.csv", "revenue.csv", "subscriber.csv", "topup.csv"])

    def run(self):
        self._process_train()

    @staticmethod
    def _read_csv(csv_path):
        return pd.read_csv(csv_path)

    @staticmethod
    def _write_csv(df, csv_path):
        df.to_csv(csv_path, index=False)

    def _process_train(self):
        for file_name in self.file_list:
            logger.info(f"Processing {file_name}")
            input_path = os.path.join(self.input_dir, file_name)
            output_path = os.path.join(self.output_dir, file_name)
            df = self._read_csv(input_path)
            df = df.sample(n=self.num_record, random_state=42)
            self._write_csv(df, output_path)


if __name__ == "__main__":
    random.seed(0)
    TinyDataset().run()
