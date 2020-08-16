from kfc.sales import train


def test_train():
    path_to_config = "./tests/sales/test_config.json"
    train.Pipeline(path_to_config).run()
