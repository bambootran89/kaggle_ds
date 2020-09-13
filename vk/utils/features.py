import typing

import pandas as pd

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
