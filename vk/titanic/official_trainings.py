"""The best training configs and pipelines for titanic."""

from vk.titanic.pipelines import Pipeline


def train_keras():
    config_file = "./configs/keras.pb"
    Pipeline(config_file).run()


def train_lgbm():
    path_to_config = "./configs/lgbm.pb"
    Pipeline(path_to_config).run()


if __name__ == "__main__":
    train_lgbm()
    # train_keras()
