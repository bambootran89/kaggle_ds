import os
import typing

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
        self.groupby_cols = ["MSISDN", "month_block"]

    def preprocess(self):
        logger.info("Preprocessing data...")
        self._initialize_data()
        self._engineer_features()
        self._split_and_save_datasets()

    def _engineer_features(self):
        self.full_data = self._initialize_data()
        self.full_data = self._add_credit_amount_features(self.full_data)
        self.full_data = self._add_revenue_features(self.full_data)
        self.full_data = self._add_topup_features(self.full_data)
        self.full_data = self._add_lowbalance_features(self.full_data)
        self.full_data = self._fill_na(self.full_data)

    def _initialize_data(self):
        logger.info("Initialize data...")
        airtime = pd.read_csv(os.path.join(self.data_dir, AIRTIME_LOAD))
        member_log = pd.read_csv(os.path.join(self.data_dir, MEMBER_LOG))
        member_log[self.label_col] = (member_log["DEBT_CREDIT"] != 0) | (
            member_log["DEBT_FEE"] != 0
        )
        member_log[self.label_col] = member_log[self.label_col].apply(
            lambda x: 1 if x else 0
        )

        credit_info = airtime.merge(
            member_log[["TRANSACTION_ID", "MSISDN", self.label_col]],
            on=["TRANSACTION_ID", "MSISDN"],
        )
        credit_info["TIME"] = pd.to_datetime(credit_info["TIME"])
        credit_info["month_block"] = credit_info["TIME"].dt.to_period("M")

        # In current revenue dataset, max of time is 2020-07-31
        credit_info = credit_info[credit_info["TIME"] <= "2020-08-01"]

        return credit_info.drop(columns=["TRANSACTION_ID", "FEE_AMOUNT", "TIME"])

    def _add_lag_features(
        self, data: pd.DataFrame, lags: typing.List[int], cols: typing.List[str]
    ) -> pd.DataFrame:
        for col in cols:
            tmp = data[self.groupby_cols + [col]].drop_duplicates()
            for i in lags:
                shifted = tmp.copy()
                shifted.columns = self.groupby_cols + [col + "_lag_" + str(i)]
                shifted["month_block"] = shifted.month_block + i
                data = pd.merge(data, shifted, on=self.groupby_cols, how="left")
        return data

    @staticmethod
    def _fill_na(data: pd.DataFrame):
        return data.fillna(0)

    def _add_credit_amount_features(self, data: pd.DataFrame):
        logger.info("Add credit amount features...")

        group = (
            data.groupby(self.groupby_cols)
            .agg(
                ca_month_count=("CREDIT_AMOUNT", "count"),
                ca_month_mean=("CREDIT_AMOUNT", "mean"),
            )
            .reset_index()
        )

        data = data.merge(group, on=self.groupby_cols)
        data = self._add_lag_features(data, [1, 2], ["ca_month_count", "ca_month_mean"])
        return data

    def _add_revenue_features(self, data: pd.DataFrame):
        revenue = pd.read_csv(os.path.join(self.data_dir, REVENUE))
        revenue["TIME"] = pd.to_datetime(revenue["TIME"], format="%Y%m%d")
        revenue = revenue[revenue["C2"] != 0]
        revenue["month_block"] = revenue["TIME"].dt.to_period("M")
        # Add revenue features.
        logger.info("Add revenue features...")
        group = (
            revenue.groupby(self.groupby_cols)
            .agg(revenue_month_count=("C2", "count"), revenue_month_sum=("C2", "sum"))
            .reset_index()
        )
        data = data.merge(group, on=self.groupby_cols)
        data = self._add_lag_features(
            data, [1], ["revenue_month_count", "revenue_month_sum"]
        )
        return data

    def _add_topup_features(self, data: pd.DataFrame):
        topup = pd.read_csv(os.path.join(self.data_dir, TOPUP))
        topup = topup[topup["TIME"].str.contains("-")][["MSISDN", "C2", "C3", "TIME"]]
        topup["TIME"] = pd.to_datetime(topup["TIME"])
        topup = topup.drop_duplicates()
        topup["month_block"] = topup["TIME"].dt.to_period("M")
        # Add topup features.
        logger.info("Add topup features...")
        group = (
            topup.groupby(self.groupby_cols)
            .agg(topup_month_count=("C2", "count"), topup_month_sum=("C2", "sum"))
            .reset_index()
        )
        data = data.merge(group, on=self.groupby_cols)
        data = self._add_lag_features(
            data, [1], ["topup_month_count", "topup_month_sum"]
        )
        return data

    def _add_lowbalance_features(self, data: pd.DataFrame):
        lowbalance = pd.read_csv(os.path.join(self.data_dir, LOWBALANCE))
        lowbalance["TIME"] = pd.to_datetime(lowbalance["TIME"])
        lowbalance = lowbalance.drop_duplicates()
        lowbalance["month_block"] = lowbalance["TIME"].dt.to_period("M")
        # Add lowbalance features.
        logger.info("Add lowbalance features...")
        group = (
            lowbalance.groupby(self.groupby_cols)
            .agg(
                lowbalance_month_count=("C2", "count"),
                lowbalance_month_sum=("C2", "sum"),
            )
            .reset_index()
        )
        data = data.merge(group, on=self.groupby_cols)
        data = self._add_lag_features(
            data, [1], ["lowbalance_month_count", "lowbalance_month_sum"]
        )
        return data

    def _split_and_save_datasets(self):
        logger.info("Split data...")
        self.full_data = self.full_data.drop(columns=self.groupby_cols)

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
