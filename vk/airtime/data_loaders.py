import os

import pandas as pd
from sklearn.model_selection import train_test_split

from vk.base.data_loaders import BaseDataLoader
from vk.utils.dataset import extract_feature_label
from vk.utils.logger import logger
from vk.utils.utils import preview_file, reduce_df_mem_usage

AIRTIME_LOAD = "airtime_load.csv"
LOWBALANCE = "lowbalance.csv"
MEMBER_LOG = "member_log.csv"
MSC = "msc.csv"
REVENUE = "revenue.csv"
SUBSCRIBER = "subscriber.csv"
TOPUP = "topup.csv"


class BaseAirtimeCreditDataLoader(BaseDataLoader):
    def __init__(self, config):
        super(BaseAirtimeCreditDataLoader, self).__init__(config)
        self.label_col = "is_bad_loan"
        self.full_data = None

    def preprocess(self):
        logger.info("Preprocessing data...")
        self._initialize_data()
        self._engineer_features()
        self._split_and_save_datasets()

    def _engineer_features(self):
        self.full_data = self._initialize_data()
        self.full_data = self._add_revenue_features(self.full_data)
        self.full_data = self._add_topup_features(self.full_data)
        self.full_data = self._fill_na(self.full_data)

    def _initialize_data(self):
        logger.info("Initialize data...")
        airtime = pd.read_csv(os.path.join(self.data_dir, AIRTIME_LOAD))
        member_log = pd.read_csv(os.path.join(self.data_dir, MEMBER_LOG))
        airtime = airtime.merge(member_log, on=["TRANSACTION_ID", "MSISDN"])
        airtime[self.label_col] = (airtime["DEBT_CREDIT"] != 0) | (
            airtime["DEBT_FEE"] != 0
        )
        airtime[self.label_col] = airtime[self.label_col].apply(lambda x: 1 if x else 0)

        # Add credit amount count per msisdn.
        logger.info("Add credit amount count per msisdn feature...")
        msisdn_credit_info = (
            airtime.groupby("MSISDN")
            .agg(credit_amount_count=("CREDIT_AMOUNT", "count"))
            .reset_index()
        )
        airtime = airtime.merge(msisdn_credit_info, on=["MSISDN"])
        return airtime[
            ["MSISDN", "CREDIT_AMOUNT", "credit_amount_count", self.label_col]
        ].drop_duplicates()

    @staticmethod
    def _add_count_feature(
        data: pd.DataFrame, src_df: pd.DataFrame, count_col: str, feature_name: str
    ):
        # Count feature groupby MSISDN
        msisdn_src_count = src_df[src_df["MSISDN"].isin(data["MSISDN"])]
        msisdn_src_count = (
            msisdn_src_count.groupby("MSISDN")
            .agg(count=(count_col, "count"))
            .reset_index()
        )
        msisdn_src_count.rename(columns={"count": feature_name}, inplace=True)
        return data.merge(msisdn_src_count, on="MSISDN", how="left")

    @staticmethod
    def _fill_na(data: pd.DataFrame):
        return data.fillna(0.0)

    def _add_revenue_features(self, data: pd.DataFrame):
        revenue = pd.read_csv(os.path.join(self.data_dir, REVENUE))
        revenue = revenue[revenue["MSISDN"].isin(data["MSISDN"])]
        revenue = revenue[revenue["C2"] != 0]
        # Add revenue count per msisdn.
        logger.info("Add revenue count per msisdn feature...")
        return self._add_count_feature(data, revenue, "C2", "revenue_count")

    def _add_topup_features(self, data: pd.DataFrame):
        logger.info("Add topup features")
        topup = pd.read_csv(os.path.join(self.data_dir, TOPUP))
        topup = topup[topup["TIME"].str.contains("-")][["MSISDN", "C2", "C3", "TIME"]]
        topup = topup.drop_duplicates()
        topup = topup[topup["MSISDN"].isin(data["MSISDN"])]
        # Add topup count per msisdn.
        logger.info("Add topup count per msisdn feature...")
        return self._add_count_feature(data, topup, "C2", "topup_count")

    def _split_and_save_datasets(self):
        logger.info("Split data...")
        self.full_data = self.full_data.drop(columns=["MSISDN"])
        train, test = train_test_split(
            self.full_data,
            stratify=self.full_data[self.label_col],
            test_size=0.1,
            random_state=42,
        )
        train, val = train_test_split(
            train, stratify=train[self.label_col], test_size=0.1, random_state=42
        )

        train = reduce_df_mem_usage(train)
        val = reduce_df_mem_usage(val)
        test = reduce_df_mem_usage(test)

        logger.info("Writing preprocessed datasets...")
        train.to_csv(self.processed_train_path, index=False)
        preview_file(self.processed_train_path)
        val.to_csv(self.processed_val_path, index=False)

        preview_file(self.processed_val_path)
        test = test.drop([self.label_col], axis=1)
        test.to_csv(self.processed_sub_path, index=False)
        preview_file(self.processed_sub_path)

    def get_train_ds(self, train_full: bool = False) -> pd.DataFrame:
        train_ds = pd.read_csv(self.processed_train_path)
        if train_full:
            val_ds = self.get_val_ds()
            train_ds = pd.concat([train_ds, val_ds])
        return reduce_df_mem_usage(train_ds)

    def get_val_ds(self) -> pd.DataFrame:
        return reduce_df_mem_usage(pd.read_csv(self.processed_val_path))

    def get_sub_ds(self) -> pd.DataFrame:
        return reduce_df_mem_usage(pd.read_csv(self.processed_sub_path))

    def get_feature_and_label_val(self):
        feature, true_label = extract_feature_label(self.get_val_ds(), self.label_col)
        return feature, true_label
