import os

import pandas as pd

from vk.utils.logger import logger

AIRTIME_LOAD = "airtime_load.csv"
LOWBALANCE = "lowbalance.csv"
MEMBER_LOG = "member_log.csv"
MSC = "msc.csv"
REVENUE = "revenue.csv"
SUBSCRIBER = "subscriber.csv"
TOPUP = "topup.csv"
SUGGESTED_DATA = "suggested_data.csv"


class TinyDataset:
    def __init__(self):
        self.input_dir = "./data"
        self.output_dir = "./data_tiny"
        self.num_record = 100

    def run(self):
        member_log = self._process_member_log()
        suggest_data = self._process_suggested_data(member_log)
        self._process_msc(suggest_data)
        self._process_data(suggest_data)

    @staticmethod
    def _read_csv(csv_path):
        return pd.read_csv(csv_path)

    @staticmethod
    def _write_csv(df, csv_path):
        df.to_csv(csv_path, index=False)

    def _process_member_log(self):
        logger.info(f"Processing {MEMBER_LOG}...")
        member_log = self._read_csv(os.path.join(self.input_dir, MEMBER_LOG))
        bad_loan = member_log[
            (member_log["DEBT_CREDIT"] != 0) | (member_log["DEBT_FEE"] != 0)
        ]
        good_loan = member_log[
            (member_log["DEBT_CREDIT"] == 0) & (member_log["DEBT_FEE"] == 0)
        ]
        bad_loan = bad_loan.sample(n=self.num_record, random_state=42)
        good_loan = good_loan.sample(n=self.num_record, random_state=42)
        member_log = pd.concat([bad_loan, good_loan])
        self._write_csv(member_log, os.path.join(self.output_dir, MEMBER_LOG))
        return member_log

    def _process_suggested_data(self, member_log):
        logger.info(f"Processing {SUGGESTED_DATA}...")
        suggest_data = self._read_csv(os.path.join(self.input_dir, SUGGESTED_DATA))
        suggest_data = suggest_data.drop_duplicates("MSISDN", keep="last")
        suggest_data = suggest_data[suggest_data["status"] != 1]
        member_log = member_log[
            (member_log["DEBT_CREDIT"] != 0) | (member_log["DEBT_FEE"] != 0)
        ]
        # drop bad-loan users from suggestion data
        suggest_data = suggest_data[~suggest_data["MSISDN"].isin(member_log["MSISDN"])]
        suggest_data = suggest_data.sample(n=self.num_record, random_state=42)
        self._write_csv(suggest_data, os.path.join(self.output_dir, SUGGESTED_DATA))
        return suggest_data

    def _process_msc(self, suggest_data):
        logger.info(f"Processing {MSC}...")
        msc = self._read_csv(os.path.join(self.input_dir, MSC))
        msc = msc.drop_duplicates("A_SUBS", keep="last")
        msc = msc[msc["A_SUBS"].isin(suggest_data["MSISDN"])]
        msc = (
            msc.groupby("A_SUBS")
            .sample(n=10, random_state=42, replace=True)
            .drop_duplicates()
        )
        self._write_csv(msc, os.path.join(self.output_dir, MSC))

    def _process_data(self, suggest_data):
        files = [LOWBALANCE, REVENUE, SUBSCRIBER, TOPUP, AIRTIME_LOAD]
        for i in range(len(files)):
            logger.info(f"Processing {files[i]}...")
            df = self._read_csv(os.path.join(self.input_dir, files[i]))
            df = df.drop_duplicates("MSISDN", keep="last")
            df = df[df["MSISDN"].isin(suggest_data["MSISDN"])]
            self._write_csv(df, os.path.join(self.output_dir, files[i]))


if __name__ == "__main__":
    TinyDataset().run()
