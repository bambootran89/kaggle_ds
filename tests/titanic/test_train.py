from qcore.asserts import assert_gt

from vk.titanic.pipelines import Pipeline


def test_train_keras():
    path_to_config = "./tests/titanic/test_keras_config.pb"
    pipeline = Pipeline(path_to_config)
    pipeline.run()
    # make sure the trained model is deleted
    pipeline.model_wrapper.model = None
    # reload and make prediction
    pipeline.load_most_recent_saved_model()
    metric = pipeline.model_wrapper.evaluate_ds(pipeline.data_loader.get_val_ds())[0]
    assert_gt(metric, 0.7)
    pipeline.create_submission()

    # test create pipeline from the saved model
    # get model_path
    model_path = pipeline.exp_manager.get_most_recent_saved_model_path()
    del pipeline
    pipeline2 = Pipeline.init_from_model_path(model_path)
    pipeline2.load_model(model_path)
    metric = pipeline2.model_wrapper.evaluate_ds(pipeline2.data_loader.get_val_ds())[0]
    assert_gt(metric, 0.7)


def test_train_lgbm():
    path_to_config = "./tests/titanic/test_lgbm_config.pb"
    pipeline = Pipeline(path_to_config)
    pipeline.run()
    pipeline.analyze_model(features_to_analyze=["Sex", "Pclass"])
