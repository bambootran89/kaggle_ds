from abc import ABC, abstractmethod


class BaseDataLoader(ABC):
    def __init__(self, config):
        self.config = config
        self.label_col = None  # must be decalred in subclasses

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
