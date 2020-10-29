from vk.airtime.pipelines import Pipeline


def test_train_lgbm():
    path_to_config = "./tests/airtime/configs/test_lgbm.pb"
    Pipeline(path_to_config).run()
