import os
import time
from datetime import timedelta
from typing import Callable, List, Union

import numpy as np
import pandas as pd
from pandarallel import pandarallel
from tqdm import tqdm

from vk.base.data_loaders import BaseDataLoader
from vk.utils.dataset import extract_feature_label
from vk.utils.logger import logger
from vk.utils.utils import reduce_df_mem_usage

AIRTIME_LOAD = "airtime_load.csv"
LOWBALANCE = "lowbalance.csv"
MEMBER_LOG = "member_log.csv"
MSC = "msc.csv"
REVENUE = "revenue.csv"
SUBSCRIBER = "subscriber.csv"
TOPUP = "topup.csv"
SUGGESTED_DATA = "suggested_data.csv"
tqdm.pandas()
pandarallel.initialize(progress_bar=True, use_memory_fs=True)


class BaseAirtimeCreditDataLoader(BaseDataLoader):
    def __init__(self, config):
        super(BaseAirtimeCreditDataLoader, self).__init__(config)
        self.label_col = "status"
        self.full_data = None
        self.groupby_cols = ["MSISDN", "month_block"]
        self.main_cols = ["MSISDN", "TIME"]

    def preprocess(self):
        logger.info("Preprocessing data...")
        self._engineer_features()
        self._split_and_save_datasets()

    def _engineer_features(self):
        self.full_data = self._initialize_data()
        self.full_data = self._add_credit_amount_features(self.full_data)
        self.full_data = self._add_revenue_features(self.full_data)
        self.full_data = self._add_topup_features(self.full_data)
        self.full_data = self._add_lowbalance_features(self.full_data)
        self.full_data = self._add_suggest_features(self.full_data)
        self.full_data = self.full_data.replace([np.inf, -np.inf], np.nan)
        self.full_data = self._fill_na(self.full_data)

    def _initialize_data(self) -> pd.DataFrame:
        logger.info("Initialize data...")
        suggest = pd.read_csv(os.path.join(self.data_dir, SUGGESTED_DATA))
        lowbalance = pd.read_csv(os.path.join(self.data_dir, LOWBALANCE))
        member_log = pd.read_csv(os.path.join(self.data_dir, MEMBER_LOG))
        # Time format
        suggest["TIME"] = pd.to_datetime(suggest["TIME"])
        lowbalance["TIME"] = pd.to_datetime(lowbalance["TIME"])

        member_log = member_log[
            (member_log["DEBT_CREDIT"] != 0) | (member_log["DEBT_FEE"] != 0)
        ]
        # drop bad-loan users from suggestion data
        suggest = suggest[~suggest["MSISDN"].isin(member_log["MSISDN"])]
        # drop auto loan users
        suggest_data = suggest[suggest[self.label_col] != 1]
        suggest_data["is_lowbalance"] = 0
        lowbalance["is_lowbalance"] = 1
        suggest_lowbalance = pd.concat([suggest_data, lowbalance], ignore_index=True)
        suggest_lowbalance = suggest_lowbalance.sort_values(by=["MSISDN", "TIME"])
        # within 1 lowbalance event, get suggest status = 2, or last event of status = 0
        data = suggest_lowbalance[
            (
                (suggest_lowbalance["is_lowbalance"] == 0)
                & (suggest_lowbalance["is_lowbalance"].shift(-1) == 1)
                | (suggest_lowbalance[self.label_col] == 2)
            )
        ]
        grouped = suggest_lowbalance.groupby(["MSISDN"])
        tail = grouped.tail(1)
        tail_grouped = tail[tail[self.label_col] == 0]
        data[self.label_col] = data[self.label_col].apply(lambda x: 1 if x else 0)
        data["weekday"] = data["TIME"].apply(lambda x: x.weekday())
        data = (
            pd.concat([data, tail_grouped], ignore_index=True)
            .drop_duplicates()
            .sort_values(by=["MSISDN", "TIME"])
        )
        data["month_block"] = data["TIME"].dt.to_period("M")
        data.drop(["is_lowbalance", "C2"], inplace=True, axis=1)
        return data.drop_duplicates()

    @staticmethod
    def _apply_numpy_function(x: np.ndarray, function_name: str):
        """
        Apply numpy function on an array.

        Attributes:
            x: np.array
                A numpy array
            function_name: str
                A string of numpy function. e.g: mean, sum, var
        """
        x_notnan = x[~np.isnan(x)]
        if len(x_notnan) == 0:
            return np.nan
        elif function_name == "nunique":
            return len(np.unique(x_notnan))
        elif function_name == "count":
            return len(x_notnan)
        return getattr(np, function_name)(x_notnan)

    @staticmethod
    def _fill_na(data: pd.DataFrame):
        return data.fillna(0)

    def _add_lag_features_by_month(
        self, data: pd.DataFrame, lags: List[int], cols: List[str]
    ) -> pd.DataFrame:
        """
        Add month lag features.

        Attributes:
            data: pd.DataFrame
                A DataFrame contains features need to add month lag.
            lags: List[int]
                A list of lag values to shift features.
            cols: List[str]
                A list of column feature names to be shifted.
        """
        for col in cols:
            tmp = data[self.groupby_cols + [col]].drop_duplicates()
            for i in lags:
                shifted = tmp.copy()
                shifted.columns = self.groupby_cols + [col + "_lag_" + str(i)]
                shifted["month_block"] = shifted["month_block"] + i
                data = pd.merge(data, shifted, on=self.groupby_cols, how="left")
        return data

    def _create_and_add_lag_features_by_month(
        self,
        data: pd.DataFrame,
        source_col: str,
        feature_types: List[str],
        feature_name_prefix: str,
        lags: List[int],
        source_df: Union[pd.DataFrame, None] = None,
    ):
        """
        Create features and add month lag features base on it.

        Attributes:
            data: pd.DataFrame
                A DataFrame will contain extracted features
            source_col: str
                A column feature name to be computed
            feature_types: List[str]
                A list of feature types to be computed
                e.g: count, mean, sum,..
            feature_name_prefix: str
                A string to be prefix of extracted feature names
            lags: List[int]
                A list of lag values to shift features.
            source_df: Union[pd.DataFrame, None] = None
                A DataFrame to compute features. If source_df=None,
                features will be computed base on param data.
        """
        features_funcs = {
            f"{feature_name_prefix}_month_{ft}": (source_col, ft)
            for ft in feature_types
        }
        feature_names = list(features_funcs.keys())
        if source_df is None:
            group = data.groupby(self.groupby_cols).agg(**features_funcs).reset_index()
        else:
            group = (
                source_df.groupby(self.groupby_cols).agg(**features_funcs).reset_index()
            )
        data = data.merge(group, on=self.groupby_cols, how="left")
        del group
        # add lag features
        data = self._add_lag_features_by_month(data, lags, feature_names)
        data = data.drop(columns=feature_names)
        return data

    def _add_rolling_features(
        self,
        data: pd.DataFrame,
        source_col: str,
        rolling_func: Callable,
        source_df: Union[pd.DataFrame, None] = None,
    ) -> pd.DataFrame:
        """
        Group data by MSISDN and add rolling or expanding features.

        Attributes:
            data: pd.DataFrame
                A DataFrame will contain extracted features
            source_col: str
                A column feature name to be computed
            rolling_func: Callable
                A function (rolling or expanding) which will be applied on
            source_df: Union[pd.DataFrame, None] = None
                A DataFrame to compute features. If source_df=None,
                features will be computed base on param data.
        """

        if source_df is None:
            tmp = data[self.main_cols + [source_col]].sort_values(by=["TIME"])
        else:
            tmp = data[self.main_cols]
            tmp = pd.concat(
                [tmp, source_df[self.main_cols + [source_col]]], ignore_index=True
            ).sort_values(by=["TIME"])

        tmp = tmp.set_index("TIME")
        group = tmp.groupby("MSISDN").parallel_apply(rolling_func)
        del tmp
        group.reset_index(level="MSISDN", inplace=True)
        group = group.drop_duplicates(subset=self.main_cols, keep="last")
        return data.merge(group, on=self.main_cols, how="left")

    def _add_last_x_days_features(
        self,
        data: pd.DataFrame,
        source_col: str,
        feature_types: List[str],
        feature_name_prefix: str,
        num_days_before: int,
        source_df: Union[pd.DataFrame, None] = None,
    ) -> pd.DataFrame:
        """
        Add rolling features

        Attributes:
            data: pd.DataFrame
                A DataFrame will contain extracted features
            source_col: str
                A column feature name to be computed
            feature_types: List[str]
                A list of feature types to be computed
                e.g: count, mean, sum,..
            feature_name_prefix: str
                A string to be prefix of extracted feature names
            num_days_before: int
                A integer number define number of days will be rolled
            source_df: Union[pd.DataFrame, None] = None
                A DataFrame to compute features. If source_df=None,
                features will be computed base on param data.
        """

        def rolling(grouped_df):
            rol = grouped_df[source_col].rolling(f"{num_days_before}D")
            result = pd.DataFrame()
            for ft in feature_types:
                # without current row (avoid data leakage)
                result[
                    f"{feature_name_prefix}_{ft}_last_{num_days_before}_days"
                ] = rol.apply(
                    lambda x: self._apply_numpy_function(x[:-1], ft), raw=True
                )
            result = result.reset_index()
            return result

        return self._add_rolling_features(data, source_col, rolling, source_df)

    def _add_groupby_cumulative_features(
        self,
        data: pd.DataFrame,
        source_col: str,
        feature_types: List[str],
        feature_name_prefix: str,
        source_df: Union[pd.DataFrame, None] = None,
    ) -> pd.DataFrame:
        """
        Add expanding(cumulative) features

        Attributes:
            data: pd.DataFrame
                A DataFrame will contain extracted features
            source_col: str
                A column feature name to be computed
            feature_types: List[str]
                A list of feature types to be computed
                e.g: count, mean, sum,..
            feature_name_prefix: str
                A string to be prefix of extracted feature names
            source_df: Union[pd.DataFrame, None] = None
                A DataFrame to compute features. If source_df=None,
                features will be computed base on data.
        """

        def expanding(grouped_df):
            rol = grouped_df[source_col].expanding()
            result = pd.DataFrame()
            for ft in feature_types:
                # without current row (avoid data leakage)
                result[f"{feature_name_prefix}_cum{ft}"] = rol.apply(
                    lambda x: self._apply_numpy_function(x[:-1], ft), raw=True
                )
            result = result.reset_index()
            return result

        return self._add_rolling_features(data, source_col, expanding, source_df)

    def _add_common_features_for_all_dataset(
        self,
        data: pd.DataFrame,
        source_col: str,
        feature_name_prefix: str,
        source_df: Union[pd.DataFrame, None] = None,
    ) -> pd.DataFrame:
        """
        Add common features for revenue, top_up, airtime_load.

        Attributes:
            data: pd.DataFrame
                A DataFrame will contain extracted features
            source_col: str
                A column feature name to be computed
            feature_name_prefix: str
                A string to be prefix of extracted feature names
            source_df: Union[pd.DataFrame, None] = None
                A DataFrame to compute features. If source_df=None,
                features will be computed base on data.
        """

        # month lag features
        logger.info(f"Add common {feature_name_prefix} features...")
        start_time = time.perf_counter()
        data = self._create_and_add_lag_features_by_month(
            data,
            source_col,
            ["count", "sum", "var"],
            feature_name_prefix,
            [1],
            source_df,
        )
        data = self._create_and_add_lag_features_by_month(
            data, source_col, ["mean"], feature_name_prefix, [1, 2], source_df
        )
        # velocity features
        data[f"{feature_name_prefix}_month_mean_lag_1_div_2"] = (
            data[f"{feature_name_prefix}_month_mean_lag_1"]
            / data[f"{feature_name_prefix}_month_mean_lag_2"]
        )
        data[f"{feature_name_prefix}_month_mean_lag_1_div_var_lag_1"] = (
            data[f"{feature_name_prefix}_month_mean_lag_1"]
            / data[f"{feature_name_prefix}_month_var_lag_1"]
        )
        data = data.drop(
            columns=[
                f"{feature_name_prefix}_month_var_lag_1",
                f"{feature_name_prefix}_month_mean_lag_2",
            ]
        )

        # last x days features
        data = self._add_last_x_days_features(
            data,
            source_col,
            ["count", "sum", "mean"],
            feature_name_prefix,
            14,
            source_df,
        )

        data = self._add_last_x_days_features(
            data,
            source_col,
            ["count", "sum", "mean", "var"],
            feature_name_prefix,
            30,
            source_df,
        )

        data = self._add_last_x_days_features(
            data, source_col, ["mean"], feature_name_prefix, 60, source_df
        )

        # velocity features
        data[f"{feature_name_prefix}_mean_last_14_days_div_60_days"] = (
            data[f"{feature_name_prefix}_mean_last_14_days"]
            / data[f"{feature_name_prefix}_mean_last_60_days"]
        )
        data[f"{feature_name_prefix}_mean_last_30_days_div_60_days"] = (
            data[f"{feature_name_prefix}_mean_last_30_days"]
            / data[f"{feature_name_prefix}_mean_last_60_days"]
        )
        data[f"{feature_name_prefix}_mean_last_30_days_div_var_last_30_days"] = (
            data[f"{feature_name_prefix}_mean_last_30_days"]
            / data[f"{feature_name_prefix}_var_last_30_days"]
        )
        data = data.drop(
            columns=[
                f"{feature_name_prefix}_mean_last_30_days",
                f"{feature_name_prefix}_mean_last_60_days",
                f"{feature_name_prefix}_var_last_30_days",
            ]
        )
        end_time = time.perf_counter()
        logger.info(f"Extracted features in {end_time - start_time:0.4f} seconds")
        return data

    def _add_credit_amount_features(self, data: pd.DataFrame) -> pd.DataFrame:
        # read data
        airtime = pd.read_csv(os.path.join(self.data_dir, AIRTIME_LOAD))
        airtime = airtime[airtime["MSISDN"].isin(data["MSISDN"])]
        airtime["TIME"] = pd.to_datetime(airtime["TIME"])
        airtime["month_block"] = airtime["TIME"].dt.to_period("M")
        # credit amount on accepted loans
        data = self._add_common_features_for_all_dataset(
            data,
            source_df=airtime,
            source_col="CREDIT_AMOUNT",
            feature_name_prefix="ca",
        )
        # days between loans
        airtime = airtime.sort_values(by="TIME")
        airtime["days_between_loans"] = airtime.groupby("MSISDN")["TIME"].apply(
            lambda x: (x - x.shift(1)) / np.timedelta64(1, "D")
        )
        data = self._add_common_features_for_all_dataset(
            data,
            source_df=airtime,
            source_col="days_between_loans",
            feature_name_prefix="days_between_loans",
        )
        # delete days between loans count cols (= credit amount count)
        del_cols = [
            col
            for col in data.columns
            if "count" in col and "days_between_loans" in col
        ]
        data = data.drop(columns=del_cols)
        return data

    def _add_suggest_features(self, data: pd.DataFrame) -> pd.DataFrame:
        # read data
        suggest = pd.read_csv(os.path.join(self.data_dir, SUGGESTED_DATA))
        suggest = suggest[suggest["MSISDN"].isin(data["MSISDN"])]
        suggest = suggest[self.main_cols + ["status"]]
        suggest["TIME"] = pd.to_datetime(suggest["TIME"])
        suggest["month_block"] = suggest["TIME"].dt.to_period("M")
        # accepted loan rate
        logger.info("Add accepted rate features...")
        start_time = time.perf_counter()
        suggest = self._create_and_add_lag_features_by_month(
            suggest,
            source_col="status",
            feature_types=["mean"],
            feature_name_prefix="accepted_rate",
            lags=[1, 2],
        )

        suggest = self._add_last_x_days_features(
            suggest,
            source_col="status",
            feature_types=["count", "mean"],
            feature_name_prefix="accepted_rate",
            num_days_before=30,
        )

        suggest = self._add_last_x_days_features(
            suggest,
            source_col="status",
            feature_types=["mean"],
            feature_name_prefix="accepted_rate",
            num_days_before=60,
        )
        suggest = suggest.drop(columns=["status", "month_block"])
        data = data.merge(suggest, on=self.main_cols, how="left")
        end_time = time.perf_counter()
        logger.info(f"Extracted features in {end_time - start_time:0.4f} seconds")
        return data

    def _add_lowbalance_features(self, data: pd.DataFrame) -> pd.DataFrame:
        lowbalance = pd.read_csv(os.path.join(self.data_dir, LOWBALANCE))
        lowbalance = lowbalance[lowbalance["MSISDN"].isin(data["MSISDN"])]
        lowbalance["TIME"] = pd.to_datetime(lowbalance["TIME"])
        lowbalance = lowbalance.drop_duplicates(subset=self.main_cols)
        lowbalance["month_block"] = lowbalance["TIME"].dt.to_period("M")
        # lowbalance month lag features
        logger.info("Add lowbalance features...")
        start_time = time.perf_counter()
        data = self._create_and_add_lag_features_by_month(
            data,
            source_col="C2",
            feature_types=["count"],
            feature_name_prefix="lowbalance",
            lags=[1, 2],
            source_df=lowbalance,
        )
        data["lowbalance_month_count_lag_1_div_2"] = (
            data["lowbalance_month_count_lag_1"] / data["lowbalance_month_count_lag_2"]
        )
        data = data.drop(columns="lowbalance_month_count_lag_2")

        # last x days features
        data = self._add_last_x_days_features(
            data,
            source_col="C2",
            feature_types=["count"],
            feature_name_prefix="lowbalance",
            num_days_before=30,
            source_df=lowbalance,
        )
        data = self._add_last_x_days_features(
            data,
            source_col="C2",
            feature_types=["count"],
            feature_name_prefix="lowbalance",
            num_days_before=14,
            source_df=lowbalance,
        )
        data = self._add_last_x_days_features(
            data,
            source_col="C2",
            feature_types=["count"],
            feature_name_prefix="lowbalance",
            num_days_before=60,
            source_df=lowbalance,
        )
        data["lowbalance_count_last_14_days_div_60_days"] = (
            data["lowbalance_count_last_14_days"]
            / data["lowbalance_count_last_60_days"]
        )
        data["lowbalance_count_last_30_days_div_60_days"] = (
            data["lowbalance_count_last_30_days"]
            / data["lowbalance_count_last_60_days"]
        )
        data = data.drop(columns="lowbalance_count_last_60_days")
        end_time = time.perf_counter()
        logger.info(f"Extracted features in {end_time - start_time:0.4f} seconds")
        return data

    def _add_topup_features(self, data: pd.DataFrame) -> pd.DataFrame:
        topup = pd.read_csv(os.path.join(self.data_dir, TOPUP))
        topup = topup[topup["MSISDN"].isin(data["MSISDN"])]
        topup = topup[topup["TIME"].str.contains("-")][["MSISDN", "C2", "C3", "TIME"]]
        topup["TIME"] = pd.to_datetime(topup["TIME"])
        topup = topup.sort_values(by="TIME")
        topup = topup.drop_duplicates(subset=self.main_cols)
        topup["month_block"] = topup["TIME"].dt.to_period("M")
        # balance before recharge
        topup["bbr"] = topup["C3"] - topup["C2"]
        # days between topups
        topup["days_between_topups"] = topup.groupby("MSISDN")["TIME"].apply(
            lambda x: (x - x.shift(1)) / np.timedelta64(1, "D")
        )
        # topup features
        data = self._add_common_features_for_all_dataset(
            data, source_df=topup, source_col="C2", feature_name_prefix="topup"
        )
        # balance before recharge features
        data = self._add_common_features_for_all_dataset(
            data, source_df=topup, source_col="bbr", feature_name_prefix="bbr"
        )
        # delete bbr count cols (= topup count)
        del_cols = [col for col in data.columns if "count" in col and "bbr" in col]
        data = data.drop(columns=del_cols)
        # days between topups
        data = self._add_common_features_for_all_dataset(
            data,
            source_df=topup,
            source_col="days_between_topups",
            feature_name_prefix="days_between_topups",
        )
        # delete seconds between topup count cols (= topup count)
        del_cols = [
            col
            for col in data.columns
            if "count" in col and "days_between_topups" in col
        ]
        data = data.drop(columns=del_cols)
        # ca/topup rate
        data = self._add_groupby_cumulative_features(
            data, "C2", ["mean"], "topup", topup
        )
        data["ca_div_topup_rate"] = data["ung"] / data["topup_cummean"]
        data = data.drop(columns=["topup_cummean"])
        return data

    def _add_revenue_features(self, data: pd.DataFrame) -> pd.DataFrame:
        revenue = pd.read_csv(os.path.join(self.data_dir, REVENUE))
        revenue = revenue[revenue["MSISDN"].isin(data["MSISDN"])]
        revenue["TIME"] = pd.to_datetime(revenue["TIME"], format="%Y%m%d")
        revenue = revenue[revenue["C2"] != 0]
        revenue["month_block"] = revenue["TIME"].dt.to_period("M")
        # TIME in revenue actually is date format, e.g: (2020-01-01)
        # need to add very last hour to avoid data leakage
        revenue["TIME"] = revenue["TIME"] + timedelta(hours=23, minutes=59, seconds=59)

        # revenue features
        data = self._add_common_features_for_all_dataset(
            data, source_df=revenue, source_col="C2", feature_name_prefix="revenue"
        )
        # cumulative count
        data = self._add_groupby_cumulative_features(
            data,
            source_col="C2",
            feature_types=["count"],
            feature_name_prefix="revenue",
            source_df=revenue,
        )
        return data

    def _split_and_save_datasets(self):
        logger.info("Split data...")
        self.full_data = self.full_data.drop(columns="TIME")
        self.full_data = self.full_data.drop_duplicates()
        train = self.full_data[self.full_data["month_block"] < "2020-08"]
        train = train[train["month_block"] > "2020-02"]
        val = self.full_data[self.full_data["month_block"] == "2020-08"]
        test = self.full_data[self.full_data["month_block"] > "2020-08"]

        train = train.drop(columns=self.groupby_cols)
        val = val.drop(columns=self.groupby_cols)
        test = test.drop(columns="month_block")

        train = reduce_df_mem_usage(train)
        val = reduce_df_mem_usage(val)
        test = reduce_df_mem_usage(test)

        logger.info(
            "train vay/kvay: {}, {}",
            len(train[train["status"] == 1]),
            len(train[train["status"] == 0]),
        )
        logger.info(
            "val vay/kvay: {}, {}",
            len(val[val["status"] == 1]),
            len(val[val["status"] == 0]),
        )
        logger.info(
            "test vay/kvay: {}, {}",
            len(test[test["status"] == 1]),
            len(test[test["status"] == 0]),
        )

        logger.info("Writing preprocessed datasets...")
        train.to_csv(self.processed_train_path, index=False)
        val.to_csv(self.processed_val_path, index=False)
        test.to_csv(self.processed_sub_path, index=False)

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

    def get_feature_and_label_sub(self):
        feature, true_label = extract_feature_label(self.get_sub_ds(), self.label_col)
        return feature, true_label
