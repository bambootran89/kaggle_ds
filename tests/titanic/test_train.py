from vk.titanic.pipelines import Pipeline


def test_train_keras():
    path_to_config = "./tests/titanic/test_keras_config.pb"
    pipeline = Pipeline(path_to_config)
    pipeline.run()
    # make sure the trained model is deleted
    # TODO (tiep) uncommment after fixing keras config
    pipeline.model_wrapper.model = None
    # pipeline.load_model(
    #     utils.get_model_path(pipeline.model_wrapper.name, exp_name, "epoch_2")
    # )
    # metric = pipeline.model_wrapper.evaluate_ds(pipeline.data_loader.get_val_ds())[0]
    # assert_gt(metric, 0.7)
    # pipeline.create_submission()


def test_train_lgbm():
    path_to_config = "./tests/titanic/test_lgbm_config.pb"
    Pipeline(path_to_config).run()
