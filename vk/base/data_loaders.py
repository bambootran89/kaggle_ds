import os
from abc import ABC, abstractmethod

from vk.utils.dirs import create_dirs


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

    def preprocess_if_needed(self):
        if (
            self.config.data_loader.force_preprocess
            or not os.path.exists(self.processed_train_path)
            or not os.path.exists(self.processed_val_path)
            or not os.path.exists(self.processed_sub_path)
        ):
            self.preprocess()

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
