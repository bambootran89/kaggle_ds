"""The best training configs and pipelines for titanic."""

from vk.titanic.pipelines import Pipeline


def train_keras():
    config_file = "./tests/titanic/keras_config.json"
    exp_name = "keras"
    run_name = "default"
    pipeline = Pipeline(config_file)
    pipeline.train(exp_name=exp_name, run_name=run_name)


def train_lgbm():
    path_to_config = "./tests/titanic/test_lgbm_config.json"
    exp_name = "lgbm"
    run_name = "default"
    pipeline = Pipeline(path_to_config)
    pipeline.train(exp_name=exp_name, run_name=run_name)
