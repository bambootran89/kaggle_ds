from vk.airtime.pipelines import Pipeline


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


if __name__ == "__main__":
    train_lgbm()
    # train_xgb(
