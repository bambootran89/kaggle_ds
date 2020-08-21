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
STOP_SHOPS = "stop_shops.csv"
STOP_ITEMS = "stop_items.csv"
LAST_SOLD_SHOP_ITEM = "last_sold_shop_item.csv"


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
        # self._procress_sales_train()
        # self._process_items()
        # self._process_item_categories()
        # self._process_shops()
        # self._process_tests()
        # self._process_sample_submission()
        self._process_stop_items()
        self._process_stop_shops()
        self._process_last_sold_shop_item()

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
        input_path = os.path.join(self.input_dir, STOP_SHOPS)
        output_path = os.path.join(self.output_dir, STOP_SHOPS)
        df = self._read_csv(input_path)
        shop_filter = df["shop_id"].isin(self.shop_ids)
        df = df[shop_filter]
        self._write_csv(df, output_path)
        preview(output_path)

    def _process_stop_items(self):
        input_path = os.path.join(self.input_dir, STOP_ITEMS)
        output_path = os.path.join(self.output_dir, STOP_ITEMS)
        df = self._read_csv(input_path)
        item_filter = df["item_id"].isin(self.item_ids)
        df = df[item_filter]
        self._write_csv(df, output_path)
        preview(output_path)

    def _process_last_sold_shop_item(self):
        input_path = os.path.join(self.input_dir, LAST_SOLD_SHOP_ITEM)
        output_path = os.path.join(self.output_dir, LAST_SOLD_SHOP_ITEM)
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


def preview(output_path):
    print("\nFirst 10 lines of {}:".format(output_path))
    os.system(f"cat {output_path} | head -10")
    print("Num lines:")
    os.system(f"cat {output_path} | wc -l")


if __name__ == "__main__":
    TinyDataset().run()
    output_path = os.path.join("./data_tiny", SALES_TRAIN_FILENAME)
