import os
import typing

import pandas as pd
from sklearn.preprocessing import LabelEncoder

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
