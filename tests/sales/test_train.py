from qcore.asserts import assert_lt

from vk.base.pipelines import BaseModelStackingPipeline
from vk.sales.pipelines import Pipeline, StackingPipeline
from vk.utils.dataset import extract_feature_label


def test_train_load_xgboost():
    path_to_config = "./tests/sales/configs/test_xgb_config.pb"
    pipeline = Pipeline(path_to_config)
    # train and save model
    pipeline.run()
    # make sure to delete the train model before reloading it again
    pipeline.model_wrapper.model = None
    # load the most recent saved model
    pipeline.load_most_recent_saved_model()
    print("Loaded model")
    # split data and evaluate
    feature, label = extract_feature_label(
        pipeline.data_loader.get_val_ds(), pipeline.data_loader.label_col
    )

    eval_results = pipeline.model_wrapper.evaluate_ds(tuple([feature, label]))
    assert_lt(eval_results["rmse"], 1.3)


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


def test_train_catboost():
    path_to_config = "./tests/sales/configs/test_catboost_config.pb"
    Pipeline(path_to_config).run()


def test_train_stacking():
    base_path_to_configs = [
        "./tests/sales/configs/stacking/base_xgb_config.pb",
        "./tests/sales/configs/stacking/base_lgbm_config.pb",
    ]
    meta_path_to_config = "./tests/sales/configs/stacking/meta_lgbm_config.pb"
    base_model_paths = []
    for config_path in base_path_to_configs:
        pipeline = BaseModelStackingPipeline(config_path)
        pipeline.run()
        base_model_paths.append(pipeline.exp_manager.get_most_recent_saved_model_path())
    stacking_pipeline = StackingPipeline(meta_path_to_config, base_model_paths)
    stacking_pipeline.run()
