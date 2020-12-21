import os
from abc import ABC, abstractmethod
from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, MinMaxScaler


class BaseTransformOneColumn:
    """A base class for transforming one column of dataframe based a transformer."""

    def __init__(self, transformer, col_name: str, need_reshape: bool = False):
        self.col_name = col_name
        self.transformer = transformer
        self.need_reshape = need_reshape

    def fit(self, data: pd.DataFrame):
        if not self.need_reshape:
            self.transformer.fit(data[self.col_name])
        else:
            self.transformer.fit(data[[self.col_name]])

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        if not self.need_reshape:
            data[self.col_name] = self.transformer.transform(data[self.col_name])
        else:
            data[self.col_name] = self.transformer.transform(
                data[[self.col_name]]
            ).reshape(-1)

        return data


class BaseDfNoFitTransformer(ABC):
    """A base class for transformers that don't require fitting."""

    def fit(self, data: pd.DataFrame):
        pass

    @abstractmethod
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        pass


class DfPipeline:
    """A pipeline that applies a list of transformers serially."""

    def __init__(self, transformers: List):
        self.transformers = transformers
        self.is_fitted = False

    def fit(self, data: pd.DataFrame) -> None:
        assert False, (
            "fit() method is known to cause errors, use fit_transform instead. "
            "See more https://github.com/tiepvupsu/vk/issues/37"
        )

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        assert self.is_fitted, "Transformers must be fitted first"

        for i in range(len(self.transformers)):
            data = self.transformers[i].transform(data)

        return data

    def fit_transform(self, data: pd.DataFrame) -> None:
        for i in range(len(self.transformers)):
            self.transformers[i].fit(data)
            data = self.transformers[i].transform(data)
        self.is_fitted = True
        return data


class DfSimpleImputer:
    def __init__(self, col_name, missing_values, strategy: str):
        self.col_name = col_name
        self.transformer = SimpleImputer(
            missing_values=missing_values, strategy=strategy
        )

    def fit(self, data: pd.DataFrame):
        self.transformer.fit(data[[self.col_name]])

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        col = data[[self.col_name]]
        data[self.col_name] = self.transformer.transform(col).reshape(-1)
        return data


class DfDropColumns(BaseDfNoFitTransformer):
    def __init__(self, columns_to_drop: List[str]):
        self.columns_to_drop = columns_to_drop

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        return data.drop(self.columns_to_drop, axis=1)


class DfKeepColumns(BaseDfNoFitTransformer):
    def __init__(self, columns_to_keep: List[str]):
        self.columns_to_keep = columns_to_keep

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        all_columns: List = data.columns.values.tolist()
        columns_to_drop = [
            col for col in all_columns if col not in self.columns_to_keep
        ]
        return data.drop(columns_to_drop, axis=1)


class DfClipTransformer(BaseDfNoFitTransformer):
    def __init__(
        self,
        col_name: str,
        min_val: float = float("-inf"),
        max_val: float = float("inf"),
    ):
        self.col_name = col_name
        self.min_val = min_val
        self.max_val = max_val

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        data[self.col_name] = data[self.col_name].clip(
            lower=self.min_val, upper=self.max_val
        )
        return data


class DfScaleTransformer(BaseDfNoFitTransformer):
    def __init__(self, col_name: str, scale_factor: float):
        self.col_name = col_name
        self.scale_factor = scale_factor

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        data[self.col_name] = data[self.col_name] * self.scale_factor
        return data


class DfLabelEncoder(TransformerMixin, BaseEstimator):
    """A transfromer similar to LabelEncoder for a column of dataframe with unknown.

    Unknown will be added in fit and transform will take care of new item. It gives
    unknown class id.

    Attributes:
        col_name:
            Name of column in the dataframe that needs to be transformed.
        mapping_dir:
            If not None, is the directory where the mapping (raw_value, encoding_value)
            is saved. If None, don't save.
        mapping_file_name:
            Filename of the mapping file. If None, assign it to
            transforming_name + ".csv"
        unknown_name:
            Name of the unknown category, default to "Unknown"
        transforming_name:
            the transforiming column name. If None, override the self.col_name.
    """

    def __init__(
        self,
        col_name: str,
        mapping_dir: Optional[str] = None,
        mapping_file_name: Optional[str] = None,
        unknown_name: str = "Unknown",
        transforming_name: Optional[str] = None,
    ):
        self.label_encoder = LabelEncoder()
        self.col_name = col_name
        self.classes_ = None
        self.mapping_dir = mapping_dir
        self.mapping_file_name = mapping_file_name
        self.unknown_name = unknown_name
        if transforming_name is None:
            transforming_name = self.col_name
        self.transforming_name = (
            self.col_name if transforming_name is None else transforming_name
        )

    def fit(self, data: pd.DataFrame):
        """Fits the encoder for all the unique values and introduces unknown value."""
        unique_labels = list(set(list(data[self.col_name]) + [self.unknown_name]))
        unique_labels = sorted(str(label) for label in unique_labels)
        self.label_encoder = self.label_encoder.fit(unique_labels)
        self.classes_ = self.label_encoder.classes_
        if self.mapping_dir is not None:
            df = pd.DataFrame(
                data={
                    "encoding_value": self.label_encoder.transform(unique_labels),
                    "raw_value": unique_labels,
                }
            )
            if self.mapping_file_name is None:
                self.mapping_file_name = self.transforming_name + ".csv"

            csv_file = os.path.join(self.mapping_dir, self.mapping_file_name)
            df.to_csv(csv_file, index=False)

        return self

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transforms the data_list to id list. """
        data = data.copy()
        data_list = data[self.col_name]
        new_data_list = list(data_list)
        for unique_item in np.unique(data_list):
            if unique_item not in self.label_encoder.classes_:
                new_data_list = [
                    self.unknown_name if x == unique_item else x for x in new_data_list
                ]

        data[self.transforming_name] = self.label_encoder.transform(new_data_list)
        return data


class DfLabelEncoderMulti:
    """Encode multiple category features."""

    def __init__(self, col_names: List[str]):
        self.label_encoders = [DfLabelEncoder(col_name) for col_name in col_names]

    def fit(self, data: pd.DataFrame):
        for i in range(len(self.label_encoders)):
            self.label_encoders[i].fit(data)

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        for i in range(len(self.label_encoders)):
            data = self.label_encoders[i].transform(data)
        return data


class DfCategoryTrimmer:
    """A transformer that maps uncommon categories to one other category.

    self.fit() and self.transform() are similar to sklearn syntax.
    self.fit() receives a _training_ dataframe as input, does some statistics to compute
    frequency of each category then infers the mapping.
    self.transform() applies the mapping to a new dataframe.

    See tests/base/test_transform.py to see expected inputs and outputs.

    """

    def __init__(
        self,
        col_name: str,
        num_unique: Optional[int] = None,
        min_count: Optional[int] = None,
        min_ratio: Optional[float] = None,
        other_category: Any = "other",
    ):
        """
        Args:
            col_name: name of the column in the input dataframe that self.fit and
                self.transform apply on
            num_unique: If not None, only keep num_unique most frequent values as
                main categories, all others are converted to other_category.
            min_count: If not None, only keep categories with at least min_count counts,
                all others are converted to other_category.
            min_ratio: If not None, only keeps categories with at least min_ratio ratio
                of all data, all others are converted to other_category
            other_category: value of the remaining category.

        NOTE: At most one of num_unique, min_count and min_ratio can be not None.
        If all of them are None, then all unseen values that are NOT in train_data of
        self.fit method will be transformed to other_category.

        Drop nan before computing frequency

        """
        assert (
            sum(int(val is not None) for val in [num_unique, min_count, min_ratio]) <= 1
        ), "At most one not None among num_unique, min_count, min_ratio is allowed"
        if min_ratio is not None:
            assert 0 <= min_ratio <= 1, min_ratio

        self.col_name = col_name
        self.num_unique = num_unique
        self.min_count = min_count
        self.min_ratio = min_ratio
        self.main_cats: List = []
        self.other_category = other_category

    def fit(self, train_data: pd.DataFrame) -> None:
        count_by_cat = train_data[self.col_name].value_counts(
            normalize=self.min_ratio is not None
        )
        if self.num_unique is not None:
            assert (
                0 < self.num_unique <= len(count_by_cat)
            ), f"Expect 0 < num_unique = {self.num_unique} < {len(count_by_cat)}"
            self.main_cats = count_by_cat.index[: self.num_unique].tolist()
        elif self.min_count is not None:
            assert (
                self.min_count <= count_by_cat.iloc[0]
            ), f"min_count ({self.min_count}) must be <= {count_by_cat.iloc[0]}"
            # TODO: could be faster using binary search
            self.main_cats = [
                key for key, val in dict(count_by_cat).items() if val >= self.min_count
            ]
        elif self.min_ratio is not None:
            # TODO: could be faster using binary search
            self.main_cats = [
                key for key, val in dict(count_by_cat).items() if val >= self.min_ratio
            ]
        else:
            self.main_cats = count_by_cat.index.tolist()

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        # TODO: optimize speed for large dataframe.
        mapper = {cat: cat for cat in self.main_cats}
        data[self.col_name] = pd.Series(
            map(
                lambda x: mapper.get(x, self.other_category),
                data[self.col_name].tolist(),
            )
        )
        return data


class DfBucketizeTransformer(BaseDfNoFitTransformer):
    def __init__(
        self,
        col_name: str,
        bins: List[float],
        new_col: Optional[str] = None,
        drop_original_col: bool = False,
    ):
        self.col_name = col_name
        assert _is_increasing(bins), f"bins must be an increasing list, got {bins}"
        self.bins = bins
        if new_col is None:
            self.new_col = "Bucketized_" + col_name
        else:
            self.new_col = new_col

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        # note: np.digitize is more friendly than pd.cut
        data[self.new_col] = np.digitize(data[self.col_name], self.bins).tolist()
        return data


class DfFunctionTransformer(BaseDfNoFitTransformer):
    def __init__(self, func, col_name: str):
        self.func = func
        self.col_name = col_name

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        data[self.col_name] = self.func(data[self.col_name])
        return data


class DfFillNanByConstant(BaseDfNoFitTransformer):
    def __init__(self, col_name, fill_val):
        self.col_name = col_name
        self.fill_val = fill_val

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        data[self.col_name].fillna(self.fill_val, inplace=True)
        return data


class DfMinMaxScaler:
    def __init__(self, col_name: str, feature_range: Tuple[float, float] = (0, 1)):
        self.col_name = col_name
        self.transformer = MinMaxScaler(feature_range=feature_range)

    def fit(self, data: pd.DataFrame):
        self.transformer.fit(data[[self.col_name]])

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        col_name = self.col_name
        data[col_name] = self.transformer.transform(data[[col_name]]).reshape(-1)
        return data


def minmax_scale_fn(data):
    def minmax(x):
        mini = data.min()
        maxi = data.max()
        return (x - mini) / (maxi - mini)

    return minmax


def _is_increasing(bins: List[float]) -> bool:
    return all(a < b for a, b in zip(bins[:-1], bins[1:]))
