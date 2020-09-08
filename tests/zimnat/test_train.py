from vk.zimnat.pipelines import Pipeline


def test_train_keras():
    path_to_config = "./tests/zimnat/test_keras_config.pb"
    pipeline = Pipeline(path_to_config)
    pipeline.run()
