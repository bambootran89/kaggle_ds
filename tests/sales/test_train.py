from vk.sales import train


def test_train():
    path_to_config = "./tests/sales/test_config.json"
    pipeline = train.Pipeline(path_to_config)
    pipeline.run()
    pipeline.model_wrapper.show_feature_importance()
