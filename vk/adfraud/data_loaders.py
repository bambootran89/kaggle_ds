import gc
import os
import typing

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

from vk.adfraud import utils
from vk.base.data_loaders import BaseDataLoader
from vk.utils.dirs import create_dirs
from vk.utils.features import VocabHelper
from vk.utils.logger import logger
from vk.utils.utils import preview_file, reduce_df_mem_usage


class BaseAdfruadDataLoader(BaseDataLoader):
    def __init__(self, config):
        super(BaseAdfruadDataLoader, self).__init__(config)
        self.data_dir = self.config.data_loader.data_dir
        self.force_preprocess = self.config.data_loader.force_preprocess
        self.preprocess_dir = os.path.join(self.data_dir, "preprocessed")
        create_dirs([self.preprocess_dir])
        self.processed_train_path = os.path.join(self.preprocess_dir, "train.csv")
        self.processed_val_path = os.path.join(self.preprocess_dir, "val.csv")
        self.processed_sub_path = os.path.join(self.preprocess_dir, "sub.csv")
        self.len_train = None
        self.TESTS_FILENAME = "test.csv"
        self.label_col = "is_attributed"
        self.dtypes = {
            "ip": "uint32",
            "app": "uint16",
            "device": "uint16",
            "os": "uint16",
            "channel": "uint16",
            "is_attributed": "uint8",
            "click_id": "uint32",
        }
        self.features_to_drop = self.config.data_loader.features_to_drop

    def preprocess(self):
        logger.info("Preprocessing data...")
        self.data = reduce_df_mem_usage(self._prepare())
        self.data = reduce_df_mem_usage(self._gen_vocabs(self.data))
        self.data = reduce_df_mem_usage(self._get_user_info(self.data))
        self.data = reduce_df_mem_usage(self._get_kernel_fe(self.data))
        self.data = reduce_df_mem_usage(self._get_hourly_app_info(self.data))
        self.data = reduce_df_mem_usage(self._get_click_time_info(self.data))
        self.data = reduce_df_mem_usage(self._get_next_click_stat(self.data))
        # self.data = self.get_old_size(self.data)
        # self.data = self.get_old_unique(self.data)
        # self.data = self.get_yulia_fe(self.data)
        self.data = self.data.sort_values(by=["row_id"])
        self._split_and_save_datasets(self.data)

    def _prepare(self):
        # TODO: docstrings
        train_down_sample = self._read_csv(utils.TRAIN_DOWN_SAMPLE)
        test = pd.read_csv(
            os.path.join(self.data_dir, self.TESTS_FILENAME), dtype=self.dtypes
        )
        df = pd.concat([train_down_sample, test], axis=0, ignore_index=True)
        self.len_train = len(train_down_sample)
        del test, train_down_sample
        gc.collect()
        df["row_id"] = range(df.shape[0])
        df.click_time = pd.to_datetime(df.click_time)
        df["day"] = df.click_time.dt.day.astype("uint8")
        df["hour"] = df.click_time.dt.hour.astype("uint8")
        most_freq_hours_in_test_data = [4, 5, 9, 10, 13, 14]
        least_freq_hours_in_test_data = [6, 11, 15]
        df["in_test_hh"] = (
            3
            - 2 * df["hour"].isin(most_freq_hours_in_test_data)
            - 1 * df["hour"].isin(least_freq_hours_in_test_data)
        ).astype("uint8")
        return df

    def _gen_vocabs(self, df: pd.DataFrame) -> pd.DataFrame:
        cat_features = ["ip", "os", "app", "device", "channel"]
        for cat_feature in cat_features:
            vocab_helper = VocabHelper(base_dir=self.preprocess_dir)
            vocab_helper.save_vocab_encode_feature(df, cat_feature)
        return df

    def _read_csv(self, input_filename: str) -> pd.DataFrame:
        input_path = os.path.join(self.data_dir, input_filename)
        return pd.read_csv(input_path, dtype=self.dtypes)

    def _split_and_save_datasets(self, df):
        logger.info("Split data...")
        df = df.drop(columns=self.features_to_drop, axis=1)
        train, test = df.iloc[: self.len_train, :], df.iloc[self.len_train :, :]
        train[self.label_col] = train[self.label_col].astype(int)
        train_split, val_split = train_test_split(train, test_size=0.1, random_state=42)
        logger.info("Writing preprocessed datasets...")
        train_split.to_csv(self.processed_train_path, index=False)
        preview_file(self.processed_train_path)
        val_split.to_csv(self.processed_val_path, index=False)
        del df, train, train_split, val_split
        preview_file(self.processed_val_path)
        test = test.drop([self.label_col], axis=1)
        test.to_csv(self.processed_sub_path, index=False)
        preview_file(self.processed_sub_path)
        del test
        gc.collect()

    # TODO: docstrings + annotations
    def get_size(self, group_column, df):
        # train_down_sample = self._read_csv(utils.TRAIN_DOWN_SAMPLE)
        # group_column: categorical columns to group on
        used_cols = group_column.copy()
        used_cols.extend(["row_id"])
        all_df = df[used_cols]
        grouped = all_df[group_column].groupby(group_column)
        # size of each level in group_column
        the_size = pd.DataFrame(grouped.size()).reset_index()
        names = group_column.copy()
        new_name = "_".join(x for x in names) + "_size"
        names.append(new_name)
        the_size.columns = names
        all_df = pd.merge(all_df, the_size)
        all_df.sort_values("row_id", inplace=True)
        df[new_name] = np.array(all_df[new_name])
        del all_df
        gc.collect()
        return df

    # TODO: docstrings + annotations
    def get_unique(self, df, grouping_col, target_col):
        # train_down_sample = self._read_csv(utils.TRAIN_DOWN_SAMPLE)
        used_cols = grouping_col.copy()
        used_cols.extend(["row_id"])
        used_cols.extend(target_col)
        all_df = df[used_cols]
        group_used_cols = grouping_col.copy()
        group_used_cols.extend(target_col)
        grouped = all_df[group_used_cols].groupby(grouping_col)
        # unique count
        the_count = pd.DataFrame(grouped[target_col].nunique()).reset_index()
        names = grouping_col.copy()
        new_name = (
            "_".join(x for x in target_col)
            + "_unique_count_on_"
            + "_".join(x for x in grouping_col)
        )
        names.append(new_name)
        the_count.columns = names
        all_df = pd.merge(all_df, the_count)
        all_df.sort_values("row_id", inplace=True)
        df[new_name] = np.array(all_df[new_name])
        del all_df
        gc.collect()
        return df

    def _get_user_info(self, df):
        user = ["ip", "device", "os"]
        # get total count
        df = self.get_size(user, df)
        new_name1 = "_".join(x for x in user) + "_size"
        # get total count on an app
        df = self.get_size(["ip", "app", "device", "os"], df)
        new_name2 = "_".join(x for x in (["ip", "app", "device", "os"])) + "_size"
        # get proportion of app count on this user
        new_name3 = new_name2 + "/" + new_name1
        df[new_name3] = df[new_name2] / df[new_name1]
        # get unique app count
        df = self.get_unique(df, user, ["app"])
        new_name4 = (
            "_".join(x for x in ["app"])
            + "_unique_count_on_"
            + "_".join(x for x in user)
        )
        # get unique/size ratio
        new_name5 = new_name4 + "/" + new_name1
        df[new_name5] = df[new_name4] / df[new_name1]
        # cumcount
        df["user_newness"] = df.groupby(user).cumcount()
        df["user_app_oldness"] = df.groupby(user + ["app"]).cumcount(ascending=False)
        df.drop(["ip_device_os_size"], axis=1, inplace=True)
        gc.collect()
        logger.info("_get_user_info done")
        return df

    def _get_kernel_fe(self, df):
        df = self.get_size(["ip", "day", "in_test_hh"], df)
        df = self.get_size(["ip", "day", "hour"], df)
        df = self.get_size(["ip", "day", "hour", "app"], df)
        df = self.get_size(["ip", "day", "hour", "app", "os"], df)
        df = self.get_size(["app", "day", "hour"], df)
        df = self.get_size(["ip", "app"], df)
        df = self.get_size(["ip", "app", "os"], df)
        df = self.get_size(["ip", "device"], df)
        df = self.get_size(["app", "channel"], df)
        logger.info("_get_kernel_fe is done")
        gc.collect()
        return df

    def _get_hourly_app_info(self, df):
        app = ["app", "day", "hour"]
        df = self.get_unique(df, app, ["ip"])
        new_name1 = (
            "_".join(x for x in ["ip"]) + "_unique_count_on_" + "_".join(x for x in app)
        )
        new_name2 = "_".join(x for x in app) + "_size"
        new_name3 = new_name1 + "/" + new_name2
        df[new_name3] = df[new_name1] / df[new_name2]
        df = self.get_size(["ip", "app", "device", "os", "day", "hour"], df)
        gc.collect()
        logger.info("_get_hourly_app_info done")
        return df

    def _get_click_time_info(self, df):
        df.click_time = pd.to_datetime(df.click_time, errors="ignore")
        used_cols = ["ip", "app", "device", "os", "click_time", "row_id"]
        all_df = df[used_cols]
        all_df = all_df.sort_values(by=used_cols)

        all_df["next_ip"] = all_df.ip.shift(-1)
        all_df["next_app"] = all_df.app.shift(-1)
        all_df["next_device"] = all_df.device.shift(-1)
        all_df["next_os"] = all_df.os.shift(-1)
        all_df["next_click_time"] = all_df.click_time.shift(-1)

        all_df["has_next_ip"] = np.where(all_df.ip == all_df.next_ip, 1, 0)
        all_df["has_next_app"] = np.where(all_df.app == all_df.next_app, 1, 0)
        all_df["has_next_device"] = np.where(all_df.device == all_df.next_device, 1, 0)
        all_df["has_next_os"] = np.where(all_df.os == all_df.next_os, 1, 0)

        all_df["next_click"] = np.where(
            (all_df.has_next_ip == 1)
            & (all_df.has_next_app == 1)
            & (all_df.has_next_device == 1)
            & (all_df.has_next_os == 1),
            (all_df.next_click_time - all_df.click_time) / np.timedelta64(1, "s"),
            np.NaN,
        )

        all_df["previous_ip"] = all_df.ip.shift(1)
        all_df["previous_app"] = all_df.app.shift(1)
        all_df["previous_device"] = all_df.device.shift(1)
        all_df["previous_os"] = all_df.os.shift(1)
        all_df["previous_click_time"] = all_df.click_time.shift(1)

        all_df["has_previous_ip"] = np.where(all_df.ip == all_df.previous_ip, 1, 0)
        all_df["has_previous_app"] = np.where(all_df.app == all_df.previous_app, 1, 0)
        all_df["has_previous_device"] = np.where(
            all_df.device == all_df.previous_device, 1, 0
        )
        all_df["has_previous_os"] = np.where(all_df.os == all_df.previous_os, 1, 0)

        all_df["last_click"] = np.where(
            (all_df.has_previous_ip == 1)
            & (all_df.has_previous_app == 1)
            & (all_df.has_previous_device == 1)
            & (all_df.has_previous_os == 1),
            (all_df.click_time - all_df.previous_click_time) / np.timedelta64(1, "s"),
            np.NaN,
        )

        all_df = all_df.sort_values(by=["row_id"])
        df["next_click"] = np.array(all_df["next_click"])
        df["last_click"] = np.array(all_df["last_click"])
        del all_df
        gc.collect()
        logger.info("_get_click_time_info done")
        return df

    def _get_next_click_stat(self, df):
        grouping_col = ["ip", "app", "device", "os"]
        target_col = ["next_click"]

        used_cols = grouping_col.copy()
        used_cols.extend(["row_id"])
        used_cols.extend(target_col)
        all_df = df[used_cols]

        group_used_cols = grouping_col.copy()
        group_used_cols.extend(target_col)
        grouped = all_df[group_used_cols].groupby(grouping_col)

        new_names = []
        # mean
        the_mean = pd.DataFrame(grouped[target_col].mean()).reset_index()
        names = grouping_col.copy()
        new_name = "next_click_mean"
        new_names.append(new_name)
        names.append(new_name)
        the_mean.columns = names
        # median
        the_median = pd.DataFrame(grouped[target_col].median()).reset_index()
        names = grouping_col.copy()
        new_name = "next_click_median"
        new_names.append(new_name)
        names.append(new_name)
        the_median.columns = names
        the_stats = pd.merge(the_mean, the_median)
        # max
        the_max = pd.DataFrame(grouped[target_col].max()).reset_index()
        names = grouping_col.copy()
        new_name = "next_click_max"
        new_names.append(new_name)
        names.append(new_name)
        the_max.columns = names
        the_stats = pd.merge(the_stats, the_max)

        all_df = pd.merge(all_df, the_stats)
        all_df.sort_values("row_id", inplace=True)

        for new_name in new_names:
            df[new_name] = np.array(all_df[new_name])
        del all_df
        gc.collect()
        logger.info("_get_next_click_stat is done")
        return df

    def get_old_size(self, df):
        candidates = [["ip", "app", "device", "os"], ["app", "device", "os"]]
        df["minute"] = df.click_time.dt.minute.astype("uint8")
        df["second"] = df.click_time.dt.second.astype("uint8")
        gc.collect()
        for i in range(0, 2):
            used = candidates[i].copy()
            if i == 0:
                df = self.get_size(used + ["day", "hour", "minute"], df)
                df = self.get_size(used + ["day", "hour", "minute", "second"], df)
                a = df["ip_app_device_os_day_hour_size"]
                b = df["ip_app_device_os_day_hour_minute_size"]
                c = df["ip_app_device_os_day_hour_minute_second_size"]
                df["ip_app_device_os_size_hour/min_rate"] = a / b
                df["ip_app_device_os_size_min/sec_rate"] = b / c
                dropped = ["ip_app_device_os_day_hour_minute_second_size"]
                df.drop(dropped, axis=1, inplace=True)
                gc.collect()
            elif i == 1:
                df = self.get_size(used + ["day", "hour"], df)
                df = self.get_size(used + ["day", "hour", "minute"], df)
                df = self.get_size(used + ["day", "hour", "minute", "second"], df)
                a = df["app_device_os_day_hour_size"]
                b = df["app_device_os_day_hour_minute_size"]
                c = df["app_device_os_day_hour_minute_second_size"]
                df["app_device_os_size_hour/min_rate"] = a / b
                df["app_device_os_size_hour/sec_rate"] = a / c
                df["app_device_os_size_min/sec_rate"] = b / c
                dropped = [
                    "app_device_os_day_hour_minute_size",
                    "app_device_os_day_hour_minute_second_size",
                ]
                df.drop(dropped, axis=1, inplace=True)
                gc.collect()
        df.drop(["minute", "second"], axis=1, inplace=True)
        logger.info("get old size done")
        gc.collect()
        return df

    def get_old_unique(self, df):
        # os
        df = self.get_size(["ip"], df)
        df = self.get_unique(df, ["ip"], ["os"])
        new_name1 = "os_unique_count_on_ip" + "/" + "ip_size"
        df[new_name1] = df["os_unique_count_on_ip"] / df["ip_size"]
        # device
        df = self.get_unique(df, ["ip"], ["device"])
        new_name2 = "device_unique_count_on_ip" + "/" + "ip_size"
        df[new_name2] = df["device_unique_count_on_ip"] / df["ip_size"]

        df.drop(["ip_size"], axis=1, inplace=True)
        gc.collect()
        logger.info("get old unique done")
        return df

    def get_yulia_fe(self, df):
        df = self.get_unique(df, ["ip", "device", "os", "day", "hour"], ["channel"])
        df = self.get_size(["ip", "channel"], df)
        logger.info("get yulia fe is done")
        return df


class LgbmDataLoader(BaseAdfruadDataLoader):
    def __init__(self, config):
        super(LgbmDataLoader, self).__init__(config)

    def get_train_ds(self, train_full: bool = False) -> pd.DataFrame:
        if self.force_preprocess or not os.path.exists(self.processed_train_path):
            self.preprocess()
        return reduce_df_mem_usage(pd.read_csv(self.processed_train_path))

    def get_val_ds(self) -> pd.DataFrame:
        return reduce_df_mem_usage(pd.read_csv(self.processed_val_path))

    def get_sub_ds(self) -> pd.DataFrame:
        chunksize = 10 ** 6
        return pd.read_csv(self.processed_sub_path, chunksize=chunksize)


class KerasDataLoader(BaseAdfruadDataLoader):
    def __init__(self, config):
        super(KerasDataLoader, self).__init__(config)

    def get_train_ds(self, train_full: bool = False):
        # TODO if train_full
        if self.force_preprocess or not os.path.exists(self.processed_train_path):
            self.preprocess()
        return self._make_csv_dataset(self.processed_train_path, shuffle=True)

    def get_val_ds(self):
        return self._make_csv_dataset(self.processed_val_path, shuffle=False)

    def get_sub_ds(self):
        return self._make_csv_dataset(
            self.processed_sub_path, shuffle=False, label_name=None
        )

    def _make_csv_dataset(
        self,
        filename: str,
        shuffle: bool,
        label_name="is_attributed",
        num_epochs: int = 1,
    ):
        # assuming all features are string
        select_columns: typing.List[str] = []
        # column_defaults is assumed to be sorted in order of increasing column index
        column_defaults: typing.List = []
        select_columns += ["ip", "app", "device", "os", "channel"]
        # force all columns to be strings
        column_defaults += [""] * len(select_columns)
        if label_name:
            select_columns.append(label_name)
            column_defaults.append(0)

        return tf.data.experimental.make_csv_dataset(
            filename,
            batch_size=self.config.data_loader.batch_size,
            column_names=None,
            column_defaults=column_defaults,
            label_name=label_name,
            select_columns=select_columns,
            shuffle=shuffle,
            num_epochs=num_epochs,
            shuffle_buffer_size=400000,
        )
