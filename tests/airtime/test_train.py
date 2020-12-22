from vk.airtime.pipelines import Pipeline


def test_train_lgbm():
    path_to_config = "./tests/airtime/configs/test_lgbm.pb"
    Pipeline(path_to_config).run()


def test_train_xgb():
    path_to_config = "./tests/airtime/configs/test_xgb.pb"
    Pipeline(path_to_config).run()
