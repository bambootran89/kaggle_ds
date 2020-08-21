import os
import typing

import pandas as pd

from vk.utils.dirs import create_dirs

SALES_TRAIN_FILENAME = "sales_train.csv"
ITEMS_FILENAME = "items.csv"
ITEM_CATEGORIES_FILENAME = "item_categories.csv"
SHOPS_FILENAME = "shops.csv"
TESTS_FILENAME = "test.csv"
SAMPLE_SUBMISSION_FILENAME = "sample_submission.csv"
LAST_SELL_SHOPS_FILENAME = "last_sell_shops.csv"
LAST_SELL_ITMES_FILENAME = "last_sell_items.csv"
LAST_SELL_SHOP_ITEM_FILENAME = "last_sell_shop_item.csv"


class TinyDataset:
    """Create a tiny dataset with only 3 shops and 3 items."""

    def __init__(self):
        self.input_dir = "./data"
        self.output_dir = "./data_tiny"
        create_dirs([self.output_dir])
        self.shop_ids = [2, 10, 11, 38]
        self.item_ids = [5401, 9500, 6093, 7893, 10389, 22162, 2399, 20659]
        self.item_category_ids: typing.List[int] = []
        self.test_ids: typing.List[int] = []

    def run(self):
        self._procress_sales_train()
        self._process_items()
        self._process_item_categories()
        self._process_shops()
        self._process_tests()
        self._process_sample_submission()
        self._process_stop_items()
        self._process_stop_shops()
        self._process_last_sell_shop_item()

    @staticmethod
    def _read_csv(csv_path):
        return pd.read_csv(csv_path)

    @staticmethod
    def _write_csv(df, csv_path):
        df.to_csv(csv_path, index=False)

    def _procress_sales_train(self):
        input_path = os.path.join(self.input_dir, SALES_TRAIN_FILENAME)
        output_path = os.path.join(self.output_dir, SALES_TRAIN_FILENAME)
        df = self._read_csv(input_path)
        shop_filter = df["shop_id"].isin(self.shop_ids)
        item_filter = df["item_id"].isin(self.item_ids)
        filters = shop_filter & item_filter
        df = df[filters]
        self._write_csv(df, output_path)
        preview(output_path)

    def _process_items(self):
        input_path = os.path.join(self.input_dir, ITEMS_FILENAME)
        output_path = os.path.join(self.output_dir, ITEMS_FILENAME)
        df = self._read_csv(input_path)
        item_filter = df["item_id"].isin(self.item_ids)
        df = df[item_filter]
        self.item_category_ids = df["item_category_id"].unique()
        self._write_csv(df, output_path)
        preview(output_path)

    def _process_item_categories(self):
        input_path = os.path.join(self.input_dir, ITEM_CATEGORIES_FILENAME)
        output_path = os.path.join(self.output_dir, ITEM_CATEGORIES_FILENAME)
        df = self._read_csv(input_path)
        item_filter = df["item_category_id"].isin(self.item_category_ids)
        df = df[item_filter]
        self.item_category_ids = df["item_category_id"].unique()
        self._write_csv(df, output_path)
        preview(output_path)

    def _process_shops(self):
        input_path = os.path.join(self.input_dir, SHOPS_FILENAME)
        output_path = os.path.join(self.output_dir, SHOPS_FILENAME)
        df = self._read_csv(input_path)
        item_filter = df["shop_id"].isin(self.shop_ids)
        df = df[item_filter]
        self._write_csv(df, output_path)
        preview(output_path)

    def _process_stop_shops(self):
        input_path = os.path.join(self.input_dir, LAST_SELL_SHOPS_FILENAME)
        output_path = os.path.join(self.output_dir, LAST_SELL_SHOPS_FILENAME)
        df = self._read_csv(input_path)
        shop_filter = df["shop_id"].isin(self.shop_ids)
        df = df[shop_filter]
        self._write_csv(df, output_path)
        preview(output_path)

    def _process_stop_items(self):
        input_path = os.path.join(self.input_dir, LAST_SELL_ITMES_FILENAME)
        output_path = os.path.join(self.output_dir, LAST_SELL_ITMES_FILENAME)
        df = self._read_csv(input_path)
        item_filter = df["item_id"].isin(self.item_ids)
        df = df[item_filter]
        self._write_csv(df, output_path)
        preview(output_path)

    def _process_last_sell_shop_item(self):
        input_path = os.path.join(self.input_dir, LAST_SELL_SHOP_ITEM_FILENAME)
        output_path = os.path.join(self.output_dir, LAST_SELL_SHOP_ITEM_FILENAME)
        df = self._read_csv(input_path)
        item_filter = df["item_id"].isin(self.item_ids)
        df = df[item_filter]
        shop_filter = df["shop_id"].isin(self.shop_ids)
        df = df[shop_filter]
        self._write_csv(df, output_path)
        preview(output_path)

    def _process_tests(self):
        input_path = os.path.join(self.input_dir, TESTS_FILENAME)
        output_path = os.path.join(self.output_dir, TESTS_FILENAME)
        df = self._read_csv(input_path)
        shop_filter = df["shop_id"].isin(self.shop_ids)
        item_filter = df["item_id"].isin(self.item_ids)
        filters = shop_filter & item_filter
        df = df[filters]
        self.test_ids = df["ID"].unique()
        self._write_csv(df, output_path)
        preview(output_path)

    def _process_sample_submission(self):
        input_path = os.path.join(self.input_dir, SAMPLE_SUBMISSION_FILENAME)
        output_path = os.path.join(self.output_dir, SAMPLE_SUBMISSION_FILENAME)
        df = self._read_csv(input_path)
        ID_filter = df["ID"].isin(self.test_ids)
        df = df[ID_filter]
        self._write_csv(df, output_path)
        preview(output_path)


def gen_last_sell_shops_items():
    data_dir = "./data"
    sales_train = pd.read_csv(os.path.join(data_dir, SALES_TRAIN_FILENAME))
    sales_train["datetime"] = pd.to_datetime(sales_train["date"], dayfirst=True)

    # get stop shop
    last_action_shop = sales_train.sort_values(["shop_id", "datetime"]).drop_duplicates(
        subset="shop_id", keep="last"
    )
    last_action_shop = last_action_shop[
        ["shop_id", "date", "date_block_num"]
    ].reset_index(drop=True)
    last_action_shop.columns = ["shop_id", "last_sell_day", "last_date_block_num"]
    last_sell_shop_path = os.path.join(data_dir, LAST_SELL_SHOPS_FILENAME)
    last_action_shop.to_csv(last_sell_shop_path, index=False)
    preview(last_sell_shop_path)

    # get stop items
    items_outdate = sales_train.sort_values(["item_id", "datetime"]).drop_duplicates(
        subset="item_id", keep="last"
    )
    items_outdate = items_outdate[["item_id", "date", "date_block_num"]].reset_index(
        drop=True
    )
    items_outdate.columns = ["item_id", "last_sell_day", "last_date_block_num"]
    last_sell_item_path = os.path.join(data_dir, LAST_SELL_ITMES_FILENAME)
    items_outdate.to_csv(last_sell_item_path, index=False)
    preview(last_sell_item_path)

    last_sell_shop_item = sales_train.sort_values(
        ["shop_id", "item_id", "datetime"]
    ).drop_duplicates(subset=["shop_id", "item_id"], keep="last")
    last_sell_shop_item = last_sell_shop_item[
        ["shop_id", "item_id", "date", "date_block_num"]
    ].reset_index(drop=True)
    last_sell_shop_item.columns = [
        "shop_id",
        "item_id",
        "last_sell_day",
        "last_date_block_num",
    ]
    last_sell_shop_item_path = os.path.join(data_dir, LAST_SELL_SHOP_ITEM_FILENAME)
    last_sell_shop_item.to_csv(last_sell_shop_item_path, index=False)
    preview(last_sell_shop_item_path)


def preview(output_path):
    print("\nFirst 10 lines of {}:".format(output_path))
    os.system(f"head -10 {output_path}")
    print("Num lines:")
    os.system(f"wc -l {output_path}")


if __name__ == "__main__":
    gen_last_sell_shops_items()
    TinyDataset().run()
