import os

from qcore.asserts import assert_gt

from vk.titanic.pipelines import Pipeline
from vk.utils import utils


def test_train_keras():
    path_to_config = "./tests/titanic/test_keras_config.json"
    pipeline = Pipeline(path_to_config)
    exp_name = "keras"
    run_name = "test"
    pipeline.train(exp_name=exp_name, run_name=run_name)
    # make sure the trained model is deleted
    pipeline.model_wrapper.model = None
    pipeline.load_model(
        os.path.join(utils.get_model_dir(exp_name, run_name), "epoch_2")
    )
    metric = pipeline.model_wrapper.evaluate_ds(pipeline.data_loader.get_val_ds())[0]
    assert_gt(metric, 0.7)
    pipeline.create_submission()


def test_train_lgbm():
    path_to_config = "./tests/titanic/test_lgbm_config.json"
    exp_name = "lgbm"
    run_name = "test"
    pipeline = Pipeline(path_to_config)
    pipeline.train(exp_name=exp_name, run_name=run_name)
