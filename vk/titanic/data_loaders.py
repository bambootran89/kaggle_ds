import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from vk.base import transform
from vk.base.data_loaders import BaseDataLoader
from vk.utils.dataset import df_to_tf_dataset


class TfDataLoader(BaseDataLoader):
    def __init__(self, config):
        super(TfDataLoader, self).__init__(config)
        self.data_dir = self.config.data_loader.data_dir
        self.preprocess()
        self.label_col = "Survived"

    def preprocess(self, val_size=0.2):
        """
        data preprocessing -- returning a list of tensorflow feature columns
        """
        np.random.seed(42)
        train_csv_path = os.path.join(self.data_dir, "train.csv")
        test_csv_path = os.path.join(self.data_dir, "test.csv")
        df_train = pd.read_csv(train_csv_path)
        df_test = pd.read_csv(test_csv_path)

        df_pipeline = get_df_pipeline()
        df_train = df_pipeline.fit_transform(df_train)
        df_test = df_pipeline.transform(df_test)

        train, val = train_test_split(df_train, test_size=val_size, random_state=42)

        self.train = train
        self.val = val
        self.sub = df_test

    def get_train_ds(self, train_full: bool = False):
        if not train_full:
            return df_to_tf_dataset(self.train, self.label_col)
        else:
            # TODO: merge to datasets here
            raise NotImplementedError

    def get_val_ds(self):
        return df_to_tf_dataset(self.val, self.label_col)

    def get_feature_and_label_val(self):
        pass

    def get_sub_ds(self):
        return df_to_tf_dataset(self.sub, label_col=None, shuffle=False)


class TitleTransformer(transform.BaseDfNoFitTransformer):
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        data["Title"] = data.Name.str.extract(r" ([A-Za-z]+)\.", expand=False)
        data["Title"] = data["Title"].replace(
            [
                "Dr",
                "Rev",
                "Col",
                "Major",
                "Countess",
                "Sir",
                "Jonkheer",
                "Lady",
                "Capt",
                "Don",
                "Dona",
            ],
            "Others",
        )
        data["Title"] = data["Title"].replace("Ms", "Miss")
        data["Title"] = data["Title"].replace("Mme", "Mrs")
        data["Title"] = data["Title"].replace("Mlle", "Miss")
        return data


class FamilySizeTransform(transform.BaseDfNoFitTransformer):
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        data["Family_size"] = data["SibSp"] + data["Parch"] + 1
        return data


def get_df_pipeline():
    return transform.DfPipeline(
        transformers=[
            transform.DfSimpleImputer("Age", missing_values=np.nan, strategy="mean"),
            transform.DfBucketizeTransformer(
                "Age", [10, 18, 30, 40, 65], "BucketizedAge"
            ),
            transform.DfSimpleImputer(
                "Embarked", missing_values=np.nan, strategy="most_frequent"
            ),
            TitleTransformer(),
            FamilySizeTransform(),
            transform.DfDropColumns(
                columns_to_drop=["Cabin", "Name", "PassengerId", "Ticket"]
            ),
            transform.DfLabelEncoderMulti(["Pclass", "Sex", "Embarked", "Title"]),
            transform.DfMinMaxScaler("Age"),
            transform.DfMinMaxScaler("Fare"),
            transform.DfMinMaxScaler("Parch"),
            transform.DfMinMaxScaler("Family_size"),
            transform.DfMinMaxScaler("SibSp"),
        ]
    )


class LgbmDataLoader(BaseDataLoader):
    def __init__(self, config):
        super(LgbmDataLoader, self).__init__(config)
        self.data_dir = self.config.data_loader.data_dir
        self.feature_columns_active = True
        self.label_col = "Survived"
        self.categorical_features = ["Embarked", "Pclass", "Sex", "Title"]
        self.preprocess()

    def preprocess(self, val_size: float = 0.0) -> None:
        """
        data preprocessing -- returning a list of tensorflow feature columns
        feature_columns_active : to be removed once bugs are solved
        """
        np.random.seed(42)
        train_csv_path = os.path.join(self.data_dir, "train.csv")
        test_csv_path = os.path.join(self.data_dir, "test.csv")
        df_train = pd.read_csv(train_csv_path)
        df_test = pd.read_csv(test_csv_path)

        df_pipeline = self.get_df_pipeline_lgbm()
        df_train = df_pipeline.fit_transform(df_train)
        df_test = df_pipeline.transform(df_test)
        for col in self.categorical_features:
            df_train[col] = df_train[col].astype("category")
            df_test[col] = df_test[col].astype("category")

        if val_size > 0:
            train, val = train_test_split(df_train, test_size=val_size, random_state=42)
        else:
            train = df_train
            val = df_train

        train.to_csv(self.processed_train_path, index=False)
        val.to_csv(self.processed_val_path, index=False)
        df_test.to_csv(self.processed_sub_path, index=False)
        self.feature_names = df_test.columns.tolist()

    def get_df_pipeline_lgbm(self):
        # TODO: move label_mapping to base data loader
        self.mapping_dir = os.path.join(self.preprocessing_dir, "feature_mapping")
        if not os.path.exists(self.mapping_dir):
            os.makedirs(self.mapping_dir)
        return transform.DfPipeline(
            transformers=[
                transform.DfSimpleImputer(
                    "Age", missing_values=np.nan, strategy="mean"
                ),
                transform.DfSimpleImputer(
                    "Embarked", missing_values=np.nan, strategy="most_frequent"
                ),
                TitleTransformer(),
                FamilySizeTransform(),
                transform.DfDropColumns(
                    columns_to_drop=["Cabin", "Name", "PassengerId", "Ticket"]
                ),
                transform.DfLabelEncoder("Sex", mapping_dir=self.mapping_dir),
                transform.DfLabelEncoder("Embarked", mapping_dir=self.mapping_dir),
                transform.DfLabelEncoder("Title", mapping_dir=self.mapping_dir),
            ]
        )

    def get_train_ds(self, train_full: bool = False):
        if not train_full:
            return pd.read_csv(self.processed_train_path)
        else:
            # TODO: merge two datasets here
            raise NotImplementedError

    def get_val_ds(self):
        return pd.read_csv(self.processed_val_path)

    def get_sub_ds(self):
        return pd.read_csv(self.processed_sub_path)

    def get_feature_and_label_val(self):
        pass

    def get_label_col(self):
        return self.label_col
