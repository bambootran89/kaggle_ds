import os

from qcore.asserts import assert_gt

from vk.base.pipelines import ExperimentManger
from vk.titanic.pipelines import Pipeline


def test_train_keras():
    path_to_config = "./tests/titanic/test_keras_config.pb"
    pipeline = Pipeline(path_to_config)
    pipeline.run()
    # make sure the trained model is deleted
    pipeline.model_wrapper.model = None
    # reload and make prediction
    exp_manager = ExperimentManger(path_to_config)
    run_dir = exp_manager.get_most_recent_run_dir()
    model_path = os.path.join(run_dir, "epoch_2")
    pipeline.load_model(model_path)
    metric = pipeline.model_wrapper.evaluate_ds(pipeline.data_loader.get_val_ds())[0]
    assert_gt(metric, 0.7)
    pipeline.create_submission()


def test_train_lgbm():
    path_to_config = "./tests/titanic/test_lgbm_config.pb"
    Pipeline(path_to_config).run()
