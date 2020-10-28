from vk.sales.pipelines import Pipeline


def test_train_lgbm():
    path_to_config = "./tests/sales/configs/test_lgbm_config.pb"
    Pipeline(path_to_config).run()
