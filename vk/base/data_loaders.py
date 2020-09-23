import os
from abc import ABC, abstractmethod

import pandas as pd
from pandas_profiling import ProfileReport

from vk.utils.dirs import create_dirs
from vk.utils.logger import logger


class BaseDataLoader(ABC):
    def __init__(self, config):
        self.config = config
        self.label_col = None  # must be decalred in subclasses
        self.data_dir = self.config.data_loader.data_dir
        self.preprocess_dir = os.path.join(
            self.data_dir, self.config.data_loader.preprocess_name
        )
        create_dirs([self.preprocess_dir])
        self.processed_train_path = os.path.join(self.preprocess_dir, "train.csv")
        self.processed_val_path = os.path.join(self.preprocess_dir, "val.csv")
        self.processed_sub_path = os.path.join(self.preprocess_dir, "sub.csv")
        self.train_profile_path = os.path.join(
            self.preprocess_dir, "train_profile.html"
        )
        self.val_profile_path = os.path.join(self.preprocess_dir, "val_profile.html")
        self.sub_profile_path = os.path.join(self.preprocess_dir, "sub_profile.html")

    def preprocess_if_needed(self):
        if (
            self.config.data_loader.force_preprocess
            or not os.path.exists(self.processed_train_path)
            or not os.path.exists(self.processed_val_path)
            or not os.path.exists(self.processed_sub_path)
        ):
            self.preprocess()

        if self.config.data_loader.gen_profiling and (
            not os.path.exists(self.train_profile_path)
            or not os.path.exists(self.val_profile_path)
            or not os.path.exists(self.sub_profile_path)
        ):
            _gen_profiling(self.processed_train_path, self.train_profile_path)
            _gen_profiling(self.processed_val_path, self.val_profile_path)
            _gen_profiling(self.processed_sub_path, self.sub_profile_path)

    @abstractmethod
    def preprocess(self):
        """Clean, impute, normalize, engineer features and split datasets."""
        pass

    @abstractmethod
    def get_train_ds(self, train_full: bool = False):
        pass

    @abstractmethod
    def get_val_ds(self):
        pass

    @abstractmethod
    def get_sub_ds(self):
        pass

    @abstractmethod
    def get_feature_and_label_val(self):
        """Split feature and label of validation data to analysis error"""
        pass


class ModelStackingDataLoader(BaseDataLoader):
    def __init__(self, config):
        super(ModelStackingDataLoader, self).__init__(config)

    @abstractmethod
    def get_base_features(self):
        """
        Returns:
            Features for base models predict in order to generate meta features.
        """
        pass

    @abstractmethod
    def process_meta_ds(self, meta_features):
        """
        create meta_ds
        Split meta_ds and assign to self.train_ds, self.val_ds
        """


def _gen_profiling(csv_path: str, html_path: str) -> None:
    logger.info(f"Profiling {csv_path}")
    df_train = pd.read_csv(csv_path)
    profile = ProfileReport(
        df_train,
        title=f"Profiling Report for {csv_path}",
        explorative=True,
        minimal=True,
    )
    profile.to_file(html_path)
