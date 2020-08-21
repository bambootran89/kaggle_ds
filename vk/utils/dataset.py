from typing import Tuple, Union

import pandas as pd
import tensorflow as tf


def df_to_tf_dataset(
    dataframe: pd.DataFrame,
    label_col: Union[str, None],
    shuffle: bool = True,
    batch_size: int = 32,
    buffer_size: int = 10000,
) -> tf.data.Dataset:
    """A method to create a tf.data dataset from a Pandas Dataframe."""
    dataframe = dataframe.copy()
    # force float32 type to be compatible with keras input_signature
    dataframe.loc[:, dataframe.dtypes == "float64"] = dataframe.loc[
        :, dataframe.dtypes == "float64"
    ].astype("float32")
    if label_col is None:
        dataframe_dict = dict(dataframe)
        ds = tf.data.Dataset.from_tensor_slices(dataframe_dict)
    else:
        labels = dataframe.pop(label_col)
        dataframe_dict = dict(dataframe)
        ds = tf.data.Dataset.from_tensor_slices((dataframe_dict, labels))

    if shuffle:
        ds = ds.shuffle(buffer_size=buffer_size)
    ds = ds.batch(batch_size)
    return ds


def extract_feature_label(
    dataset: pd.DataFrame, label_col: str
) -> Tuple[pd.DataFrame, pd.Series]:
    feature = dataset.copy()
    label = feature.pop(label_col)
    return (feature, label)
