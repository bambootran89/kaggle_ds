import os

from qcore.asserts import assert_lt

from vk.base.pipelines import ExperimentManger
from vk.sales.pipelines import Pipeline
from vk.utils.dataset import extract_feature_label


def test_train_load_xgboost():
    path_to_config = "./tests/sales/configs/test_xgb_config.pb"
    pipeline = Pipeline(path_to_config)
    # train and save model
    pipeline.run()
    # load model
    pipeline.model_wrapper.model = None
    exp_manager = ExperimentManger(path_to_config)
    run_dir = exp_manager.get_most_recent_run_dir()
    model_path = os.path.join(run_dir, "model")
    pipeline.load_model(model_path)
    print("Loaded model")
    # split data and evaluate
    feature, label = extract_feature_label(
        pipeline.data_loader.get_val_ds(), pipeline.data_loader.label_col
    )

    eval_results = pipeline.model_wrapper.evaluate_ds(tuple([feature, label]))
    assert_lt(eval_results["rmse"], 1.0)


def test_train_lgbm():
    path_to_config = "./tests/sales/configs/test_lgbm_config.pb"
    Pipeline(path_to_config).run()


def test_train_lgbm_high_rmse_shops():
    path_to_config = (
        "./tests/sales/configs/test_lgbm_train_full_config_high_rmse_shops.pb"
    )
    Pipeline(path_to_config).run()


def test_train_lgbm_poisson():
    path_to_config = "./tests/sales/configs/test_lgbm_config_poisson.pb"
    Pipeline(path_to_config).run()
