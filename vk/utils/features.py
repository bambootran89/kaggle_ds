import os
import typing

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from vk.utils.dirs import create_dirs
from vk.utils.utils import hash_str


def hash_cross_features(
    data: pd.DataFrame, feature_lists: typing.List[str], num_hash_buckets: int
):
    assert len(feature_lists) > 0, feature_lists
    if len(feature_lists) == 1:
        data[feature_lists[0]] = (
            data[feature_lists[0]]
            .astype(str)
            .apply(lambda x: hash_str(x, num_hash_buckets))
        )
        return data
    new_feature = "_X_".join([feature for feature in feature_lists])
    data[new_feature] = (
        data[feature_lists[0]].astype(str) + "_X_" + data[feature_lists[1]].astype(str)
    )
    for feature in feature_lists[2:]:
        data[new_feature] = data[new_feature] + "_X_" + data[feature].astype(str)
    data[new_feature] = data[new_feature].apply(lambda x: hash_str(x, num_hash_buckets))
    return data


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


class VocabHelper:
    """Vocab helper for categorical features.

    Attributes:
        base_dir: base vocabs folder
        feature_name:
        name_mapping: Dict[original feature value, encoded value]
        data: pandas DataFrame with columns: original, encoded, count

    Methods:
        from_df: initilized from a df and a column
        save_to_csv: save the data DataFrame to <base_idr>/<feature_name>.csv
        load_from_csv:
        get_encoded_values(num_val, min_count): get encoded values list for keras
            preprocessing layers

    """

    def __init__(self, base_dir: str):
        if not base_dir.rstrip("/").endswith("/vocabs"):
            self.base_dir: str = os.path.join(base_dir, "vocabs")
        self.feature_name: str = ""
        # self.name_mapping: typing.Dict[str, int] = {}
        self.columns = ["original", "encoded", "count"]
        self.dtype = {"encoded": np.int64, "count": np.int64}  # for tensorflow
        self.data = pd.DataFrame(columns=self.columns)

    def save_vocab_encode_feature(self, df: pd.DataFrame, feature_name: str):
        """Create vocab file, replace df[feature_name] by encoded version in place."""
        self.from_df(df, feature_name)
        self.save_to_csv()
        df[feature_name] = df[feature_name].map(self.get_name_mapping())

    def from_df(self, df: pd.DataFrame, feature_name: str):
        self.feature_name = feature_name
        value_counts = dict(df[feature_name].value_counts())
        self.data = pd.DataFrame({"original": list(value_counts)})
        self.data["count"] = self.data["original"].map(value_counts)
        self.data.sort_values(
            ["count", "original"], ascending=[False, True], inplace=True
        )
        self.data["encoded"] = range(len(self.data))

    def _check_if_valid(self):
        # check if attributes are initialized
        assert (
            self.feature_name != "" and len(self.data) > 0
        ), f"CatFeature instance has not been initialized, {self}"
        # check if self.data.count is sorted
        assert _is_decreasing(self.data["count"].tolist()), self.data["count"].tolist()

    def get_name_mapping(self) -> typing.Dict[str, int]:
        self._check_if_valid()
        return {
            key: val
            for key, val in zip(self.data.original.tolist(), self.data.encoded.tolist())
        }

    def _get_encoded_count_mapping(self) -> typing.Dict[int, int]:
        self._check_if_valid()
        return {
            key: val
            for key, val in zip(self.data.encoded.tolist(), self.data["count"].tolist())
        }

    def save_to_csv(self):
        create_dirs([self.base_dir])
        self.data.to_csv(
            os.path.join(self.base_dir, self.feature_name + ".csv"), index=False
        )

    def load_from_csv(self, csv_filename: str) -> None:
        assert "/" not in csv_filename, (
            "must be a file name with or without csv extension, "
            "possibly receiving a full path"
        )
        if not csv_filename.endswith(".csv"):
            csv_filename += ".csv"

        self.feature_name = csv_filename.split(".")[0]
        self.data = pd.read_csv(os.path.join(self.base_dir, csv_filename))
        assert sorted(self.data.columns) == sorted(self.columns), self.data.info()
        self._check_if_valid()

    def get_encoded_values_from_csv(
        self, csv_filename: str, num_val: int = 0, min_count: int = 0
    ) -> typing.List:
        self.load_from_csv(csv_filename)
        return self.get_encoded_values(num_val, min_count)

    def get_encoded_values(self, num_val: int = 0, min_count: int = 0) -> typing.List:
        assert not (
            num_val > 0 and min_count > 0
        ), "num_val and min_count can not be both positive"
        self._check_if_valid()
        encoded_vals = self.data.encoded.tolist()
        if num_val > 0:
            return encoded_vals[: min(num_val, len(encoded_vals))]
        if min_count > 0:
            count_mapping = self._get_encoded_count_mapping()

            return [
                encoded
                for encoded, count in count_mapping.items()
                if count >= min_count
            ]
        return encoded_vals


def _is_decreasing(vals: typing.List) -> bool:
    if len(vals) < 2:
        return True
    return all(a >= b for a, b in zip(vals[:-1], vals[1:]))
