"""The best training configs and pipelines for titanic."""

from vk.titanic.pipelines import Pipeline


def train_keras():
    config_file = "./configs/keras_config.json"
    exp_name = "default"
    pipeline = Pipeline(config_file)
    pipeline.train(exp_name)


def train_lgbm():
    path_to_config = "./configs/lgbm_config.json"
    exp_name = "default"
    pipeline = Pipeline(path_to_config)
    pipeline.train(exp_name)


if __name__ == "__main__":
    train_keras()
