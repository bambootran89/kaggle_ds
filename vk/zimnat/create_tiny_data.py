import os
import subprocess
import typing

import pandas as pd

from vk.utils.logger import logger

TRAIN_FILENAME = "Train.csv"
TEST_FILENAME = "Test.csv"
SAMPLE_SUBMISSION_FILENAME = "SampleSubmission.csv"


class TinyDataset:
    def __init__(self):
        self.input_dir = "./data"
        self.output_dir = "./data_tiny"
        self.num_train_customers = 100
        self.num_test_customers = 10
        self.test_customer_ids: typing.List[str] = []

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
        df = df.sample(n=self.num_train_customers, random_state=42)
        self._write_csv(df, output_path)
        preview(output_path)

    def _process_test(self):
        input_path = os.path.join(self.input_dir, TEST_FILENAME)
        output_path = os.path.join(self.output_dir, TEST_FILENAME)
        df = self._read_csv(input_path)
        df = df.sample(n=self.num_test_customers, random_state=42)
        self.test_customer_ids = df.ID.tolist()
        self._write_csv(df, output_path)
        preview(output_path)

    def _process_sample_submission(self):
        input_path = os.path.join(self.input_dir, SAMPLE_SUBMISSION_FILENAME)
        output_path = os.path.join(self.output_dir, SAMPLE_SUBMISSION_FILENAME)
        df = self._read_csv(input_path)
        df["ID"] = df["ID X PCODE"].apply(lambda x: x.split()[0])
        df = df[df["ID"].isin(self.test_customer_ids)]
        df.drop(columns=["ID"], inplace=True)
        self._write_csv(df, output_path)
        preview(output_path)


# TODO: move preview to a common place
def preview(output_path: str) -> None:
    logger.info("\nFirst 10 lines of {}:".format(output_path))
    out = subprocess.getoutput(f"head -10 {output_path}")
    logger.info(out)
    logger.info("Num lines:")
    out = subprocess.getoutput(f"wc -l {output_path}")
    logger.info(out)


if __name__ == "__main__":
    logger.add("./data_tiny/run.log")
    TinyDataset().run()
