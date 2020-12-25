import pandas as pd

from vk.airtime.pipelines import Pipeline, ServingPipeline
from vk.airtime.utils import DataName


def test_train_lgbm():
    path_to_config = "./tests/airtime/configs/test_lgbm.pb"
    pipeline = Pipeline(path_to_config)
    pipeline.run()
    analyzed_features = ["ung", "lowbalance_count_last_14_days"]
    pipeline.analyze_model(analyzed_features)


def test_train_xgb():
    path_to_config = "./tests/airtime/configs/test_xgb.pb"
    pipeline = Pipeline(path_to_config)
    pipeline.run()
    analyzed_features = ["ung", "lowbalance_count_last_14_days"]
    pipeline.analyze_model(analyzed_features)


def test_train_serving_lgbm():
    data_dir = "./vk/airtime/data_tiny"
    input_dict = {
        DataName.SUBSCRIBER: pd.read_csv(f"{data_dir}/{DataName.SUBSCRIBER}.csv"),
        DataName.LOWBALANCE: pd.read_csv(f"{data_dir}/{DataName.LOWBALANCE}.csv"),
        DataName.REVENUE: pd.read_csv(f"{data_dir}/{DataName.REVENUE}.csv"),
        DataName.TOPUP: pd.read_csv(f"{data_dir}/{DataName.TOPUP}.csv"),
        DataName.SUGGESTED: pd.read_csv(f"{data_dir}/{DataName.SUGGESTED}.csv"),
        DataName.AIRTIME_LOAD: pd.read_csv(f"{data_dir}/{DataName.AIRTIME_LOAD}.csv"),
        DataName.MEMBER_LOG: pd.read_csv(f"{data_dir}/{DataName.MEMBER_LOG}.csv"),
    }
    path_to_config = "./tests/airtime/configs/test_serving_lgbm_config.pb"
    # replaces read_csv with corresponding dataframe
    pipeline = ServingPipeline(path_to_config, input_dict)
    pipeline.run()
    analyzed_features = ["ung", "lowbalance_count_last_14_days"]
    pipeline.analyze_model(analyzed_features)
