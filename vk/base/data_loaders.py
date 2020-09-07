import os
from abc import ABC, abstractmethod

import pandas as pd
from sklearn.preprocessing import LabelEncoder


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


def encode_label_save_summary(data: pd.DataFrame, base_dir: str, cat_feature: str):
    """Encode a category column of data, save summary to a file.

    summary is a csv file <base_dir/cat_feature.csv> with columns <value, mapping,
    count>
    """
    filename_to_write = os.path.join(base_dir, cat_feature + ".csv")
    value_counts = dict(data[cat_feature].value_counts())

    encoder = LabelEncoder()
    data[cat_feature] = encoder.fit_transform(data[cat_feature])
    name_mapping = dict(zip(encoder.classes_, encoder.transform(encoder.classes_)))

    df = pd.DataFrame({"original": list(name_mapping)})
    df["encoded"] = df["original"].map(name_mapping)
    df["count"] = df["original"].map(value_counts)
    df.to_csv(filename_to_write, index=False)
    return data
