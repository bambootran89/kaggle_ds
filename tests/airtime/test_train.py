from vk.airtime.pipelines import Pipeline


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


# TODO: create test case of ServingDataPipeline
def test_train_serving_lgbm():
    pass
