from vk.adfraud.pipelines import Pipeline


def train_lgbm():
    path_to_config = "./configs/lgbm_config.pb"
    Pipeline(path_to_config).run()


def train_keras():
    path_to_config = "./configs/keras.pb"
    Pipeline(path_to_config).run()


if __name__ == "__main__":
    # train_lgbm()
    train_keras()
