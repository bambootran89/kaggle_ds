"""The best training configs and pipelines for titanic."""

from vk.titanic.pipelines import Pipeline


def train_keras():
    config_file = "./tests/titanic/keras_config.json"
    pipeline = Pipeline(config_file)
    pipeline.train()


def train_lgbm():
    path_to_config = "./tests/titanic/test_lgbm_config.json"
    pipeline = Pipeline(path_to_config)
    pipeline.train()
