import os
import typing

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from vk.base.data_loaders import BaseDataLoader
from vk.utils.dataset import df_to_tf_dataset
from vk.utils.features import VocabHelper
from vk.utils.logger import logger
from vk.utils.utils import preview_file
from vk.zimnat.create_tiny_data import TEST_FILENAME, TRAIN_FILENAME


class FactorizedDataLoader(BaseDataLoader):
    """DataLoader for DNN Matrix Factorization"""

    def __init__(self, config):
        self.label_col = "bought"
        self.config = config
        self.data_dir = self.config.data_loader.data_dir
        self.force_preprocess = self.config.data_loader.force_preprocess

        preprocess_name = "preprocessed_factorized"
        self.preprocess_dir = os.path.join(self.data_dir, preprocess_name)
        if not os.path.isdir(self.preprocess_dir):
            os.makedirs(self.preprocess_dir)
        self.processed_train_path = os.path.join(self.preprocess_dir, "train.csv")
        self.processed_val_path = os.path.join(self.preprocess_dir, "val.csv")
        self.processed_sub_path = os.path.join(self.preprocess_dir, "sub.csv")
        self.product_code_mapping: typing.Dict[str, int] = {}
        self.test_customer_ids: typing.Dict[str] = []

    def get_train_ds(self, train_full: bool = False):
        if self.force_preprocess or not os.path.exists(self.processed_train_path):
            self.preprocess()
        if not train_full:
            train_df = pd.read_csv(self.processed_train_path)
            return df_to_tf_dataset(train_df, self.label_col, shuffle=True)
        else:
            # TODO: merge to datasets here
            raise NotImplementedError

    def get_sub_df(self):
        return pd.read_csv(self.processed_sub_path)

    def get_val_ds(self):
        return df_to_tf_dataset(pd.read_csv(self.processed_val_path), self.label_col)

    def get_sub_ds(self):
        return df_to_tf_dataset(pd.read_csv(self.processed_sub_path), label_col=None)

    def preprocess(self):
        np.random.seed(42)
        data = self._get_merged_data()
        data = self._preprocess_cat_features(data)
        data = self._add_features(data)
        data = self._melt_data(data)
        self._split_and_save_datasets(data)

    def _get_merged_data(self) -> pd.DataFrame:
        logger.info("Reading csv files")
        train_df = self._read_csv(TRAIN_FILENAME)
        test_df = self._read_csv(TEST_FILENAME)
        self.test_customer_ids = test_df.ID.tolist()
        self.product_code_mapping = {
            code: i for i, code in enumerate(train_df.columns[-21:])
        }

        data = pd.concat([train_df, test_df], ignore_index=False)
        return data

    def _preprocess_cat_features(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Processing categorical features")
        cat_features = [
            "sex",
            "marital_status",
            "branch_code",
            "occupation_code",
            "occupation_category_code",
        ]
        for cat_feature in cat_features:
            vocab_helper = VocabHelper(base_dir=self.preprocess_dir)
            vocab_helper.save_vocab_encode_feature(df, cat_feature)
        return df

    def _add_features(self, data):
        logger.info("Adding features")
        data = self._add_join_features(data)
        return data

    def _add_join_features(self, data):
        data["join_year"] = pd.DatetimeIndex(data["join_date"]).year
        data["birth_year"] = data["birth_year"].astype(int)
        data["join_age"] = data["join_year"] - data["birth_year"]
        data.drop(columns=["join_date"], axis=1, inplace=True)
        return data

    def _melt_data(self, data):
        """consider each product code is an indicator feature."""
        logger.info("Melting data")
        columns_to_unpivot = list(self.product_code_mapping)
        id_columns = [col for col in data.columns if col not in columns_to_unpivot]
        data = pd.melt(
            data,
            id_vars=id_columns,
            value_vars=columns_to_unpivot,
            var_name="product_index",
            value_name="bought",
        )
        data["product_index"] = data["product_index"].map(self.product_code_mapping)
        return data

    def _split_and_save_datasets(self, data):
        logger.info("Spliting and saving datasets")
        test_filter = data["ID"].isin(self.test_customer_ids)
        train_full_split = data[~test_filter]
        train_split, val_split = train_test_split(
            train_full_split, random_state=42, test_size=0.1
        )
        test_split = data[test_filter]
        known_test_filer = test_split["bought"] == 1
        known_test_split = test_split[known_test_filer]
        test_split = test_split[~known_test_filer]

        train_split = pd.concat(
            [train_split, known_test_split], ignore_index=False, sort=False
        )
        logger.info("Writing preprocessed datasets")
        train_split.to_csv(self.processed_train_path, index=False)
        preview_file(self.processed_train_path)
        val_split.to_csv(self.processed_val_path, index=False)
        preview_file(self.processed_val_path)
        test_split.to_csv(self.processed_sub_path, index=False)
        preview_file(self.processed_sub_path)

    def _read_csv(self, input_filename: str) -> pd.DataFrame:
        input_path = os.path.join(self.data_dir, input_filename)
        return pd.read_csv(input_path)
