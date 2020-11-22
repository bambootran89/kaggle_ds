"""The best training configs and pipelines for titanic."""

from vk.titanic.pipelines import Pipeline


def train_keras():
    config_file = "./configs/keras.pb"
    Pipeline(config_file).run()


def train_lgbm():
    path_to_config = "./configs/lgbm.pb"
    pipeline = Pipeline(path_to_config)
    pipeline.run()
    features_to_analyze = ["Pclass", "Sex", "Title"]
    pipeline.analyze_model(features_to_analyze)


if __name__ == "__main__":
    train_lgbm()
    # train_keras()
