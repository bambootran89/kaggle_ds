import calendar
import os
import re
import typing
from itertools import product

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from vk.base.data_loaders import BaseDataLoader, ModelStackingDataLoader
from vk.base.transform import DfLabelEncoder
from vk.sales import utils
from vk.utils.dataset import extract_feature_label
from vk.utils.logger import logger
from vk.utils.utils import reduce_df_mem_usage


class DataLoader(BaseDataLoader):
    """Follow top 3% Kaggle
    https://www.kaggle.com/gordotron85/future-sales-xgboost-top-3.
    """

    def __init__(self, config):
        super(DataLoader, self).__init__(config)
        self.ignore_return = False
        self.df_sales_train = None
        self.df_test = self._read_csv(utils.TESTS_FILENAME)
        self.df_items = None
        self.df_shops = None
        self.df_item_category = None
        self.label_col = "item_cnt_month"
        self.main_cols = ["date_block_num", "shop_id", "item_id"]
        self.shops_to_train = self._get_shops_to_train()
        self.features_to_drop = self.config.data_loader.features_to_drop

    def _get_shops_to_train(self):
        # NOTE: some training shops are not in test shops. We might want to experiment
        # with training the shops that are not in test or not.
        all_shops = self.df_test["shop_id"].tolist()
        if self.config.sales_config.shops_to_train:
            shops = pd.read_csv(self.config.sales_config.shops_to_train)[
                "shop_id"
            ].tolist()
            return [shop for shop in all_shops if shop in shops]
        return all_shops

    def get_train_ds(self, train_full: bool = False) -> pd.DataFrame:
        train_ds = pd.read_csv(self.processed_train_path)
        if train_full:
            val_ds = self.get_val_ds()
            train_ds = pd.concat([train_ds, val_ds])
        train_ds = reduce_df_mem_usage(self.drop_features(self.filter_shops(train_ds)))
        train_ds[self.label_col] = train_ds[self.label_col].astype(np.float32)
        return train_ds

    def get_val_ds(self) -> pd.DataFrame:
        val_ds = reduce_df_mem_usage(
            self.drop_features(self.filter_shops(pd.read_csv(self.processed_val_path)))
        )
        val_ds[self.label_col] = val_ds[self.label_col].astype(np.float32)
        return val_ds

    def get_feature_and_label_val(self):
        val_df = self.get_val_ds()
        feature, true_label = extract_feature_label(val_df, self.label_col)
        return feature, true_label

    def get_sub_ds(self) -> pd.DataFrame:
        return reduce_df_mem_usage(
            self.drop_features(self.filter_shops(pd.read_csv(self.processed_sub_path)))
        )

    def filter_shops(self, df: pd.DataFrame) -> pd.DataFrame:
        return df[df["shop_id"].isin(self.shops_to_train)]

    def drop_features(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.drop(columns=self.features_to_drop)

    def _get_or_process(self, csv_path: str, force: bool = False) -> pd.DataFrame:
        if force or not os.path.exists(csv_path):
            self.preprocess()
        return pd.read_csv(csv_path)

    def preprocess(self):
        self._preprocess_sales_train_test()
        self._preprocess_shops()
        self._preprocess_item_categories()
        self._preprocess_items()
        self._engineer_features()
        self._split_and_save_datasets()

    def _read_csv(self, input_filename: str) -> pd.DataFrame:
        input_path = os.path.join(self.data_dir, input_filename)
        return pd.read_csv(input_path)

    def _preprocess_sales_train_test(self):
        train = self._read_csv(utils.SALES_TRAIN_FILENAME)
        test = self._read_csv(utils.TESTS_FILENAME)
        # remove outlier
        train = train[(train.item_price < 300000) & (train.item_cnt_day < 1000)]
        # TODO: check if these filters are neccessary
        train = train[train.item_price > 0].reset_index(drop=True)
        if self.ignore_return:
            train.loc[train.item_cnt_day < 1, "item_cnt_day"] = 0

        # Several of the shops look like duplicates of each other. This could be down
        # to shops re-opening or possibly moving store location on the same street or
        # shopping centre.
        # Якутск Орджоникидзе, 56
        train.loc[train.shop_id == 0, "shop_id"] = 57
        test.loc[test.shop_id == 0, "shop_id"] = 57
        # Якутск ТЦ "Центральный"
        train.loc[train.shop_id == 1, "shop_id"] = 58
        test.loc[test.shop_id == 1, "shop_id"] = 58
        # Жуковский ул. Чкалова 39м²
        train.loc[train.shop_id == 11, "shop_id"] = 10
        test.loc[test.shop_id == 11, "shop_id"] = 10

        # add revenue to sales_train, will be useful later for creating more feature
        train["revenue"] = train["item_cnt_day"] * train["item_price"]

        self.df_sales_train = train
        self.df_test = test

    def _preprocess_shops(self):
        # Clean up some shop names and add 'city' and 'category' to shops df.
        shops = self._read_csv(utils.SHOPS_FILENAME)
        shops.loc[
            shops.shop_name == 'Сергиев Посад ТЦ "7Я"', "shop_name"
        ] = 'СергиевПосад ТЦ "7Я"'
        shops["city"] = shops.shop_name.str.split(" ").map(lambda x: x[0])
        shops["category"] = shops.shop_name.str.split(" ").map(lambda x: x[1])
        shops.loc[shops.city == "!Якутск", "city"] = "Якутск"

        # TODO: refactor this an a similar block code in _preprocess_item_category
        category = []
        for cat in shops.category.unique():
            if len(shops[shops.category == cat]) >= 5:
                category.append(cat)
        shops.category = shops.category.apply(
            lambda x: x if (x in category) else "other"
        )
        shops = DfLabelEncoder(
            col_name="category",
            transforming_name="shop_category",
            mapping_dir=self.mapping_dir,
        ).fit_transform(shops)
        shops = DfLabelEncoder(
            col_name="city", transforming_name="shop_city", mapping_dir=self.mapping_dir
        ).fit_transform(shops)
        shops = shops[["shop_id", "shop_category", "shop_city"]]
        self.df_shops = shops

    def _preprocess_item_categories(self):
        cats = self._read_csv(utils.ITEM_CATEGORIES_FILENAME)
        cats["type_code"] = cats.item_category_name.apply(
            lambda x: x.split(" ")[0]
        ).astype(str)
        cats.loc[
            (cats.type_code == "Игровые") | (cats.type_code == "Аксессуары"), "category"
        ] = "Игры"

        # TODO: refactor this
        category = []
        for cat in cats.type_code.unique():
            if len(cats[cats.type_code == cat]) >= 5:
                category.append(cat)
        cats.type_code = cats.type_code.apply(lambda x: x if (x in category) else "etc")
        cats = DfLabelEncoder(
            col_name="type_code", mapping_dir=self.mapping_dir
        ).fit_transform(cats)
        cats["split"] = cats.item_category_name.apply(lambda x: x.split("-"))
        cats["subtype"] = cats.split.apply(
            lambda x: x[1].strip() if len(x) > 1 else x[0].strip()
        )
        cats["subtype_code"] = LabelEncoder().fit_transform(cats["subtype"])
        cats = DfLabelEncoder(
            col_name="subtype",
            transforming_name="subtype_code",
            mapping_dir=self.mapping_dir,
        ).fit_transform(cats)
        cats = cats[["item_category_id", "subtype_code", "type_code"]]
        self.df_item_category = cats

    def _preprocess_items(self):
        def name_correction(x):
            x = x.lower()  # all letters lower case
            x = x.partition("[")[0]  # partition by square brackets
            x = x.partition("(")[0]  # partition by curly brackets
            x = re.sub("[^A-Za-z0-9А-Яа-я]+", " ", x)  # remove special characters
            x = x.replace("  ", " ")  # replace double spaces with single spaces
            x = x.strip()  # remove leading and trailing white space
            return x

        items = self._read_csv(utils.ITEMS_FILENAME)
        items["name1"], items["name2"] = items.item_name.str.split("[", 1).str
        items["name1"], items["name3"] = items.item_name.str.split("(", 1).str

        # replace special characters and turn to lower case
        items["name2"] = items.name2.str.replace("[^A-Za-z0-9А-Яа-я]+", " ").str.lower()
        items["name3"] = items.name3.str.replace("[^A-Za-z0-9А-Яа-я]+", " ").str.lower()

        # fill nulls with '0'
        items = items.fillna("0")

        items["item_name"] = items["item_name"].apply(lambda x: name_correction(x))

        # return all characters except the last if name 2 is not "0"
        # - the closing bracket
        items.name2 = items.name2.apply(lambda x: x[:-1] if x != "0" else "0")
        items["type"] = items.name2.apply(
            lambda x: x[0:8] if x.split(" ")[0] == "xbox" else x.split(" ")[0]
        )
        items.loc[
            (items.type == "x360")
            | (items.type == "xbox360")
            | (items.type == "xbox 360"),
            "type",
        ] = "xbox 360"
        items.loc[items.type == "", "type"] = "mac"
        items.type = items.type.apply(lambda x: x.replace(" ", ""))
        items.loc[
            (items.type == "pc") | (items.type == "pс") | (items.type == "pc"), "type"
        ] = "pc"
        items.loc[items.type == "рs3", "type"] = "ps3"

        group_sum = items.groupby(["type"]).agg({"item_id": "count"})
        group_sum = group_sum.reset_index()
        drop_cols = []
        for cat in group_sum.type.unique():
            if group_sum.loc[(group_sum.type == cat), "item_id"].values[0] < 40:
                drop_cols.append(cat)
        items.name2 = items.name2.apply(lambda x: "other" if (x in drop_cols) else x)
        items = items.drop(["type"], axis=1)
        items = DfLabelEncoder(
            col_name="name2", mapping_dir=self.mapping_dir
        ).fit_transform(items)
        items = DfLabelEncoder(
            col_name="name3", mapping_dir=self.mapping_dir
        ).fit_transform(items)

        items.drop(["item_name", "name1"], axis=1, inplace=True)
        items.head()
        self.df_items = items

    def _engineer_features(self):
        self.data = self._initialize_data()
        self.data = self._add_monthy_count(self.data)
        self.data = self._concat_test(self.data)
        self.data = self._add_shop_item_cat_features(self.data)
        self.data = self._add_count_features(self.data)
        self.data = self._add_price_features(self.data)
        self.data = self._add_revenue_features(self.data)
        self.data = self._add_month_day_features(self.data)
        self.data = self._add_first_sale_features(self.data)
        self.data = self._clip_label(self.data)
        # self.data = self._delete_first_months(self.data)
        self.data = self._fill_na(self.data)

    def _fill_na(self, data: pd.DataFrame) -> pd.DataFrame:
        for col in data.columns:
            if ("_lag_" in col) & (data[col].isnull().any()):
                if "item_cnt" in col:
                    data[col].fillna(0, inplace=True)
        return data

    def _split_and_save_datasets(self):
        logger.info("Spliting data ...")
        df_train = self.data[self.data.date_block_num < 33]
        df_val = self.data[self.data.date_block_num == 33]
        df_sub = self.data[self.data.date_block_num == 34].drop(
            ["item_cnt_month"], axis=1
        )
        logger.info("Writing to dataset ...")
        df_train.to_csv(self.processed_train_path, index=False)
        df_val.to_csv(self.processed_val_path, index=False)
        df_sub.to_csv(self.processed_sub_path, index=False)

    def _initialize_data(self) -> pd.DataFrame:
        week_data = []

        # populate data_block_name, shop_id, item_id to all weeks
        for i in range(34):
            # filter data for week i
            sales = self.df_sales_train[self.df_sales_train.date_block_num == i]
            # get all combinations of shop_id and item_id
            week = np.array(
                list(product([i], sales.shop_id.unique(), sales.item_id.unique())),
                dtype=np.int16,
            )
            week_data.append(week)

        # stack all weeks
        data = pd.DataFrame(np.vstack(week_data), columns=self.main_cols)
        data = reduce_df_mem_usage(data)
        # make sure rows are sorted by data_num_block, then shop_id, then item_id
        data.sort_values(self.main_cols, inplace=True)
        return data

    def _add_monthy_count(self, data: pd.DataFrame) -> pd.DataFrame:
        # get total count by shop_id by item id for each month
        group = self.df_sales_train.groupby(self.main_cols).agg(
            {"item_cnt_day": ["sum"]}
        )
        group.columns = ["item_cnt_month"]
        group.reset_index(inplace=True)

        # add to main data
        data = pd.merge(data, group, on=self.main_cols, how="left")

        # if there is no information for an item in a shop at a month, then
        # item_cnt_month = 0
        data["item_cnt_month"] = data["item_cnt_month"].fillna(0).astype(np.float16)
        return data

    def _concat_test(self, data: pd.DataFrame) -> pd.DataFrame:
        # Create a test set for month 34.
        self.df_test["date_block_num"] = 34

        return pd.concat(
            [data, self.df_test.drop(["ID"], axis=1)],
            ignore_index=True,
            sort=False,
            keys=self.main_cols,
        )

    def _add_shop_item_cat_features(self, data: pd.DataFrame) -> pd.DataFrame:
        # Add shop, items and categories data onto data df.
        data = pd.merge(data, self.df_shops, on=["shop_id"], how="left")
        data = pd.merge(data, self.df_items, on=["item_id"], how="left")
        data = pd.merge(
            data, self.df_item_category, on=["item_category_id"], how="left"
        )
        shop_cols = ["shop_city", "shop_category"]
        item_cols = ["item_category_id", "subtype_code", "name2", "name3", "type_code"]
        data = reduce_df_mem_usage(data, cols=shop_cols + item_cols)
        return data

    def _add_lag_features(
        self, data: pd.DataFrame, lags: typing.List[int], cols: typing.List[str]
    ) -> pd.DataFrame:
        # Define a lag feature function
        for col in cols:
            logger.info(f"Processing {col}")
            tmp = data[self.main_cols + [col]]
            for i in lags:
                shifted = tmp.copy()
                # rename the col column
                shifted.columns = self.main_cols + [col + "_lag_" + str(i)]
                # increase data_block_num by i so that data in a month is actually data
                # from i month(s) ago
                shifted.date_block_num = shifted.date_block_num + i
                # by merging, we creating a lag column in the main data dataframe
                data = pd.merge(data, shifted, on=self.main_cols, how="left")
        return data

    def _add_count_features(self, data: pd.DataFrame) -> pd.DataFrame:
        # Add item_cnt_month lag features.
        data = self._add_lag_features(data, [1, 2, 3], ["item_cnt_month"])
        # Add the previous month's average item_cnt for all shops and items
        group = data.groupby(["date_block_num"]).agg({"item_cnt_month": ["mean"]})
        group.columns = ["date_avg_item_cnt"]
        group.reset_index(inplace=True)

        data = pd.merge(data, group, on=["date_block_num"], how="left")
        data.date_avg_item_cnt = data["date_avg_item_cnt"].astype(np.float16)
        data = self._add_lag_features(data, [1], ["date_avg_item_cnt"])
        data.drop(["date_avg_item_cnt"], axis=1, inplace=True)

        # Add lag values of item_cnt_month for month / item_id.
        group = data.groupby(["date_block_num", "item_id"]).agg(
            {"item_cnt_month": ["mean"]}
        )
        group.columns = ["date_item_avg_item_cnt"]
        group.reset_index(inplace=True)

        data = pd.merge(data, group, on=["date_block_num", "item_id"], how="left")
        data.date_item_avg_item_cnt = data["date_item_avg_item_cnt"].astype(np.float16)
        data = self._add_lag_features(data, [1, 2, 3], ["date_item_avg_item_cnt"])
        data.drop(["date_item_avg_item_cnt"], axis=1, inplace=True)

        # Add lag values for item_cnt_month for every month / shop combination.
        group = data.groupby(["date_block_num", "shop_id"]).agg(
            {"item_cnt_month": ["mean"]}
        )
        group.columns = ["date_shop_avg_item_cnt"]
        group.reset_index(inplace=True)

        data = pd.merge(data, group, on=["date_block_num", "shop_id"], how="left")
        data.date_avg_item_cnt = data["date_shop_avg_item_cnt"].astype(np.float16)
        data = self._add_lag_features(data, [1, 2, 3], ["date_shop_avg_item_cnt"])
        data.drop(["date_shop_avg_item_cnt"], axis=1, inplace=True)
        # Add lag values for item_cnt_month for month/shop/item.
        group = data.groupby(["date_block_num", "shop_id", "item_id"]).agg(
            {"item_cnt_month": ["mean"]}
        )
        group.columns = ["date_shop_item_avg_item_cnt"]
        group.reset_index(inplace=True)

        data = pd.merge(
            data, group, on=["date_block_num", "shop_id", "item_id"], how="left"
        )
        data.date_avg_item_cnt = data["date_shop_item_avg_item_cnt"].astype(np.float16)
        data = self._add_lag_features(data, [1, 2, 3], ["date_shop_item_avg_item_cnt"])
        data.drop(["date_shop_item_avg_item_cnt"], axis=1, inplace=True)

        # Add lag values for item_cnt_month for month/shop/item subtype.
        group = data.groupby(["date_block_num", "shop_id", "subtype_code"]).agg(
            {"item_cnt_month": ["mean"]}
        )
        group.columns = ["date_shop_subtype_avg_item_cnt"]
        group.reset_index(inplace=True)

        data = pd.merge(
            data, group, on=["date_block_num", "shop_id", "subtype_code"], how="left"
        )
        data.date_shop_subtype_avg_item_cnt = data[
            "date_shop_subtype_avg_item_cnt"
        ].astype(np.float16)
        data = self._add_lag_features(data, [1], ["date_shop_subtype_avg_item_cnt"])
        data.drop(["date_shop_subtype_avg_item_cnt"], axis=1, inplace=True)
        # Add lag values for item_cnt_month for month/city.

        group = data.groupby(["date_block_num", "shop_city"]).agg(
            {"item_cnt_month": ["mean"]}
        )
        group.columns = ["date_city_avg_item_cnt"]
        group.reset_index(inplace=True)

        data = pd.merge(data, group, on=["date_block_num", "shop_city"], how="left")
        data.date_city_avg_item_cnt = data["date_city_avg_item_cnt"].astype(np.float16)
        data = self._add_lag_features(data, [1], ["date_city_avg_item_cnt"])
        data.drop(["date_city_avg_item_cnt"], axis=1, inplace=True)

        # Add lag values for item_cnt_month for month/city/item.

        group = data.groupby(["date_block_num", "item_id", "shop_city"]).agg(
            {"item_cnt_month": ["mean"]}
        )
        group.columns = ["date_item_city_avg_item_cnt"]
        group.reset_index(inplace=True)

        data = pd.merge(
            data, group, on=["date_block_num", "item_id", "shop_city"], how="left"
        )
        data.date_item_city_avg_item_cnt = data["date_item_city_avg_item_cnt"].astype(
            np.float16
        )
        data = self._add_lag_features(data, [1], ["date_item_city_avg_item_cnt"])
        data.drop(["date_item_city_avg_item_cnt"], axis=1, inplace=True)
        return data

    def _add_price_features(self, data: pd.DataFrame) -> pd.DataFrame:
        # Add average item price on to matix df.
        # Add lag values of item price per month.
        # Add delta price values - how current month average pirce relates to global
        # average.
        group = self.df_sales_train.groupby(["item_id"]).agg({"item_price": ["mean"]})
        group.columns = ["item_avg_item_price"]
        group.reset_index(inplace=True)

        data = data.merge(group, on=["item_id"], how="left")
        data["item_avg_item_price"] = data.item_avg_item_price.astype(np.float16)

        group = self.df_sales_train.groupby(["date_block_num", "item_id"]).agg(
            {"item_price": ["mean"]}
        )
        group.columns = ["date_item_avg_item_price"]
        group.reset_index(inplace=True)

        data = data.merge(group, on=["date_block_num", "item_id"], how="left")
        data["date_item_avg_item_price"] = data.date_item_avg_item_price.astype(
            np.float16
        )
        lags = [1, 2, 3]

        data = self._add_lag_features(data, lags, ["date_item_avg_item_price"])
        for i in lags:
            data["delta_price_lag_" + str(i)] = (
                data["date_item_avg_item_price_lag_" + str(i)]
                - data["item_avg_item_price"]
            ) / data["item_avg_item_price"]

        def select_trends(row):
            """Fillna by 0 in delta_price_lag_{i} columns."""
            for i in lags:
                if row["delta_price_lag_" + str(i)]:
                    return row["delta_price_lag_" + str(i)]
            return 0

        for i in lags:
            data[f"delta_price_lag_{i}"].fillna(0, inplace=True)
        data = reduce_df_mem_usage(data)
        data["delta_price_lag"] = data[[f"delta_price_lag_{i}" for i in lags]].apply(
            select_trends, axis=1
        )
        data["delta_price_lag"] = data.delta_price_lag.astype(np.float16)
        data["delta_price_lag"].fillna(0, inplace=True)

        features_to_drop = ["item_avg_item_price", "date_item_avg_item_price"]
        for i in lags:
            features_to_drop.append("date_item_avg_item_price_lag_" + str(i))
            features_to_drop.append("delta_price_lag_" + str(i))
        data.drop(features_to_drop, axis=1, inplace=True)
        return data

    def _add_revenue_features(self, data: pd.DataFrame) -> pd.DataFrame:
        logger.info(
            """
        # Add total shop revenue per month to matix df.
        # Add lag values of revenue per month.
        # Add delta revenue values - how current month revenue relates to global average
        """
        )
        group = self.df_sales_train.groupby(["date_block_num", "shop_id"]).agg(
            {"revenue": ["sum"]}
        )
        group.columns = ["date_shop_revenue"]
        group.reset_index(inplace=True)

        data = data.merge(group, on=["date_block_num", "shop_id"], how="left")
        data["date_shop_revenue"] = data["date_shop_revenue"].astype(np.float32)

        group = group.groupby(["shop_id"]).agg({"date_block_num": ["mean"]})
        group.columns = ["shop_avg_revenue"]
        group.reset_index(inplace=True)

        data = data.merge(group, on=["shop_id"], how="left")
        data["shop_avg_revenue"] = data.shop_avg_revenue.astype(np.float32)
        data["delta_revenue"] = (
            data["date_shop_revenue"] - data["shop_avg_revenue"]
        ) / data["shop_avg_revenue"]
        data["delta_revenue"] = data["delta_revenue"].astype(np.float32)

        data = self._add_lag_features(data, [1], ["delta_revenue"])
        data["delta_revenue_lag_1"] = data["delta_revenue_lag_1"].astype(np.float32)
        data.drop(
            ["date_shop_revenue", "shop_avg_revenue", "delta_revenue"],
            axis=1,
            inplace=True,
        )
        return data

    def _add_month_day_features(self, data: pd.DataFrame) -> pd.DataFrame:
        logger.info(
            """
        # Add month and number of days in each month to data df.
        """
        )

        data["month"] = data["date_block_num"] % 12
        days = pd.Series([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
        data["days"] = data["month"].map(days).astype(np.int8)

        def weekends(date_block_num):
            month = date_block_num % 12 + 1
            year = 2013 + date_block_num // 12
            return len([1 for i in calendar.monthcalendar(year, month) if i[6] != 0])

        # number of weekends
        data["weekends"] = (
            data["date_block_num"].apply(lambda x: weekends(x)).astype(np.int8)
        )
        return data

    def _add_first_sale_features(self, data: pd.DataFrame) -> pd.DataFrame:
        logger.info(
            """
        # Add the month of each shop and item first sale.
        """
        )
        first_sale_in = data.groupby(["item_id", "shop_id"])[
            "date_block_num"
        ].transform("min")

        data["item_shop_first_sale"] = data["date_block_num"] - first_sale_in
        data["item_first_sale"] = data["date_block_num"] - data.groupby(["item_id"])[
            "date_block_num"
        ].transform("min")
        return data

    def _delete_first_months(self, data: pd.DataFrame) -> pd.DataFrame:
        # Delete first three months from data. They don't have lag values.
        data = data[data["date_block_num"] > 3]
        return data

    def _clip_label(self, data: pd.DataFrame) -> pd.DataFrame:
        data[self.label_col] = np.clip(data[self.label_col], 0, 20)
        return data


class StackingDataLoader(DataLoader):
    def __init__(self, config):
        super(StackingDataLoader, self).__init__(config)
        self.date_block_threshold = 28

    def _split_ds(self, is_meta_model: bool) -> pd.DataFrame:
        ds = pd.read_csv(self.processed_train_path)
        if is_meta_model:
            return ds[ds["date_block_num"] >= 28]
        return ds[ds["date_block_num"] < 28]


class BaseModelDataLoader(StackingDataLoader):
    def get_train_ds(self, train_full: bool = False) -> pd.DataFrame:
        train_ds = self._split_ds(is_meta_model=False)
        if train_full:
            val_ds = self.get_val_ds()
            train_ds = pd.concat([train_ds, val_ds])
        # for catboost
        train_ds = reduce_df_mem_usage(self.drop_features(self.filter_shops(train_ds)))
        train_ds[self.label_col] = train_ds[self.label_col].astype(np.float32)
        return train_ds

    def get_val_ds(self) -> pd.DataFrame:
        # for catboost
        val_ds = super().get_val_ds()
        val_ds[self.label_col] = val_ds[self.label_col].astype(np.float32)
        return val_ds


class MetaModelDataLoader(ModelStackingDataLoader, StackingDataLoader):
    def __init__(self, config):
        super(MetaModelDataLoader, self).__init__(config)
        self.train_ds = None
        self.val_ds = None

    def _get_base_ds(self) -> pd.DataFrame:
        stack_ds = self._split_ds(is_meta_model=True)

        val_ds = pd.read_csv(self.processed_val_path)
        stack_ds = pd.concat([stack_ds, val_ds])
        return reduce_df_mem_usage(self.drop_features(self.filter_shops(stack_ds)))

    def get_base_features(self) -> pd.DataFrame:
        train_base_ds = self._get_base_ds()
        return train_base_ds.drop(columns=[self.label_col])

    def process_meta_ds(self, data: typing.Dict[str, pd.Series]):
        df_data = pd.DataFrame(data=data)
        stack_ds = self._get_base_ds().reset_index()
        df_data[self.label_col] = stack_ds[self.label_col]
        df_data["date_block_num"] = stack_ds["date_block_num"]
        self.train_ds = df_data[df_data["date_block_num"] < 33].drop(
            columns="date_block_num"
        )
        self.val_ds = df_data[df_data["date_block_num"] == 33].drop(
            columns="date_block_num"
        )
        # preview
        logger.info("Preview meta train data")
        logger.info(self.train_ds.head(10))
        logger.info("=" * 80)
        logger.info("Preview meta val data")
        logger.info(self.val_ds.head(10))

    def get_train_ds(self, train_full: bool = False):
        if train_full:
            return pd.concat([self.train_ds, self.val_ds])
        return self.train_ds

    def get_val_ds(self):
        return self.val_ds

    def get_sub_ds(self):
        return StackingDataLoader.get_sub_ds(self)

    def preprocess(self):
        pass
