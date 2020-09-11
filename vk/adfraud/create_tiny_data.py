import os
import random
import typing

import pandas as pd

from vk.adfraud.utils import down_sample_train_data

TRAIN_FILENAME = "train.csv"
TEST_FILENAME = "test.csv"
SAMPLE_SUBMISSION_FILENAME = "sample_submission.csv"


class TinyDataset:
    def __init__(self):
        self.input_dir = "./data"
        self.output_dir = "./data_tiny"
        self.num_test_record = 10000
        self.num_train_record = 100000
        self.test_record_ids: typing.List[str] = []

    def run(self):
        self._process_train()
        self._process_test()
        self._process_sample_submission()

    @staticmethod
    def _read_csv(csv_path):
        return pd.read_csv(csv_path)

    @staticmethod
    def _write_csv(df, csv_path):
        df.to_csv(csv_path, index=False)

    def _process_train(self):
        input_path = os.path.join(self.input_dir, TRAIN_FILENAME)
        output_path = os.path.join(self.output_dir, TRAIN_FILENAME)
        df = self._read_csv(input_path)
        df = df.sample(n=self.num_train_record, random_state=42)
        self._write_csv(df, output_path)

    def _process_test(self):
        input_path = os.path.join(self.input_dir, TEST_FILENAME)
        output_path = os.path.join(self.output_dir, TEST_FILENAME)
        df = self._read_csv(input_path)
        df = df.sample(n=self.num_test_record, random_state=42)
        self.test_record_ids = df.click_id.tolist()
        self._write_csv(df, output_path)

    def _process_sample_submission(self):
        input_path = os.path.join(self.input_dir, SAMPLE_SUBMISSION_FILENAME)
        output_path = os.path.join(self.output_dir, SAMPLE_SUBMISSION_FILENAME)
        df = self._read_csv(input_path)
        df = df[df["click_id"].isin(self.test_record_ids)]
        self._write_csv(df, output_path)


if __name__ == "__main__":
    random.seed(0)
    TinyDataset().run()
    down_sample_train_data("data_tiny", TRAIN_FILENAME)
