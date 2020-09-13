from vk.adfraud.pipelines import Pipeline


def test_train_lgbm():
    path_to_config = "./tests/adfraud/configs/lgbm_config.pb"
    Pipeline(path_to_config).run()


def test_train_keras():
    path_to_config = "./tests/adfraud/configs/keras.pb"
    Pipeline(path_to_config).run()
