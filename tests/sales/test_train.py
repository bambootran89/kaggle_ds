from qcore.asserts import assert_lt

from vk.sales.pipelines import Pipeline
from vk.utils import utils
from vk.utils.dataset import extract_feature_label


def test_train_load_xgboost():
    path_to_config = "./tests/sales/configs/test_config.json"
    exp_name = "test"
    pipeline = Pipeline(path_to_config)
    # train and save model
    pipeline.train(exp_name)
    # load model
    pipeline.model_wrapper.model = None
    pipeline.load_model(
        utils.get_model_path(pipeline.model_wrapper.name, exp_name, "final")
    )
    print("Loaded model")
    # split data and evaluate
    feature, label = extract_feature_label(
        pipeline.data_loader.get_val_ds(), pipeline.data_loader.label_col
    )

    eval_results = pipeline.model_wrapper.evaluate_ds(tuple([feature, label]))
    assert_lt(eval_results["rmse"], 1.0)

    pipeline.create_submission()


def test_train_lgbm():
    path_to_config = "./tests/sales/configs/test_lgbm_config.json"
    exp_name = "test"
    pipeline = Pipeline(path_to_config)
    pipeline.train(exp_name=exp_name)


def test_train_lgbm_high_rmse_shops():
    path_to_config = (
        "./tests/sales/configs/test_lgbm_train_full_config_high_rmse_shops.pb"
    )
    exp_name = "test"
    pipeline = Pipeline(path_to_config)
    pipeline.train(exp_name=exp_name)
    pipeline.create_submission()


def test_train_lgbm_poisson():
    path_to_config = "./tests/sales/configs/test_lgbm_config_poisson.pb"
    exp_name = "test"
    pipeline = Pipeline(path_to_config)
    pipeline.train(exp_name=exp_name)
    pipeline.create_submission()
