from vk.sales import train


def test_tuning():
    path_to_config = "./tests/sales/test_tuning_config.json"
    train.Pipeline(path_to_config).hyperparam_tuning()
