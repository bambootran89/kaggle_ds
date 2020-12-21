import os
from abc import ABC, abstractmethod

import pandas as pd
from pandas_profiling import ProfileReport

from vk.utils.dirs import create_dirs
from vk.utils.logger import logger


class BaseDataLoader(ABC):
    """Base class for data loader.

    This class supports processing, engineering and splitting data.

    Attributes:
        config: A config protobuf object.
        label_col: A string of label column name.
        data_dir: A string of raw data directory.
        preprocessing_dir: A string of directory where preprocessed data is saved.
        processed_train_path: A string of path to processed train data file.
        processed_val_path: A string of path to processed validation data file.
        processed_sub_path: A string of path to processed submission or test data file.
        train_profile_path: A string of path to train profile html file.
        val_profile_path: A string of path to val profile html file.
        sub_profile_path: A string of path to submission or test profile html file.
        mapping_dir: A string of directory to store mapping files.
    """

    def __init__(self, config):
        self.config = config
        self.label_col = None  # must be decalred in subclasses
        self.data_dir = self.config.data_loader.data_dir
        self.preprocessing_dir = os.path.join(
            self.data_dir, self.config.data_loader.preprocessing_name
        )
        create_dirs([self.preprocessing_dir])
        self.processed_train_path = os.path.join(self.preprocessing_dir, "train.csv")
        self.processed_val_path = os.path.join(self.preprocessing_dir, "val.csv")
        self.processed_sub_path = os.path.join(self.preprocessing_dir, "sub.csv")
        self.train_profile_path = os.path.join(
            self.preprocessing_dir, "train_profile.html"
        )
        self.val_profile_path = os.path.join(self.preprocessing_dir, "val_profile.html")
        self.sub_profile_path = os.path.join(self.preprocessing_dir, "sub_profile.html")
        self.mapping_dir = os.path.join(self.preprocessing_dir, "feature_mapping")
        if not os.path.exists(self.mapping_dir):
            os.makedirs(self.mapping_dir)

    def preprocess_if_needed(self):
        """Processes data if necessary.

        data is forced to be re-processed if force_preprocess is True in config or one
        of processed data files does not exist.
        """
        if (
            self.config.data_loader.force_preprocess
            or not os.path.exists(self.processed_train_path)
            or not os.path.exists(self.processed_val_path)
            or not os.path.exists(self.processed_sub_path)
        ):
            self.preprocess()

        # TODO: separate profiling from processing data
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
        """Cleans, imputes, normalizes, engineers features and splits datasets."""
        pass

    @abstractmethod
    def get_train_ds(self, train_full: bool = False):
        """Returns training dataset.

        Args:
            train_full:
                If True, returns the combination of training and validation data.
                If Flase, returns only the training split of data.
        """
        pass

    @abstractmethod
    def get_val_ds(self):
        pass

    @abstractmethod
    def get_sub_ds(self):
        """Gets submission dataset."""
        pass

    # TODO: depricate after analyze error is deprecated (in favor of analyze_model)
    @abstractmethod
    def get_feature_and_label_val(self):
        """Splits feature and label of validation data to analysis error"""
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
