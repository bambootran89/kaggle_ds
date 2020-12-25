from typing import Dict

import pandas as pd

from vk.airtime.pipelines import Pipeline, ServingPipeline
from vk.airtime.utils import DataName


def train_lgbm():
    path_to_config = "./configs/lgbm_config.pb"
    pipeline = Pipeline(path_to_config)
    pipeline.run()
    analyzed_features = ["ung", "lowbalance_count_last_14_days"]
    pipeline.analyze_model(analyzed_features)


def train_xgb():
    path_to_config = "./configs/xgb_config.pb"
    pipeline = Pipeline(path_to_config)
    pipeline.run()
    analyzed_features = ["ung", "lowbalance_count_last_14_days"]
    pipeline.analyze_model(analyzed_features)


def train_serving_lgbm(input_data_dict: Dict[str, pd.DataFrame]):
    path_to_config = "./configs/serving_lgbm_config.pb"
    pipeline = ServingPipeline(path_to_config, input_data_dict)
    pipeline.run()
    analyzed_features = ["ung", "lowbalance_count_last_14_days"]
    pipeline.analyze_model(analyzed_features)


if __name__ == "__main__":
    # train_lgbm()
    # train_xgb()
    # replaces read_csv with corresponding dataframe
    input_dict = {
        DataName.SUBSCRIBER: pd.read_csv(f"data/{DataName.SUBSCRIBER}.csv"),
        DataName.LOWBALANCE: pd.read_csv(f"data/{DataName.LOWBALANCE}.csv"),
        DataName.REVENUE: pd.read_csv(f"data/{DataName.REVENUE}.csv"),
        DataName.TOPUP: pd.read_csv(f"data/{DataName.TOPUP}.csv"),
        DataName.SUGGESTED: pd.read_csv(f"data/{DataName.SUGGESTED}.csv"),
        DataName.AIRTIME_LOAD: pd.read_csv(f"data/{DataName.AIRTIME_LOAD}.csv"),
        DataName.MEMBER_LOG: pd.read_csv(f"data/{DataName.MEMBER_LOG}.csv"),
    }
    train_serving_lgbm(input_dict)
