from qcore.asserts import assert_lt

from vk.sales.pipelines import Pipeline
from vk.utils import utils


def test_train_load_xgboost():
    path_to_config = "./tests/sales/configs/test_config.json"
    pipeline = Pipeline(path_to_config)
    exp_name = "xgb"
    run_name = "test"
    # train and save model
    pipeline.train(exp_name=exp_name, run_name=run_name)
    # load model
    pipeline.model_wrapper.model = None
    pipeline.load_model(utils.get_model_path(exp_name, run_name, "final"))
    print("Loaded model")
    # split data and evaluate
    data = pipeline.data_loader.get_val_ds().copy()
    label = data.pop(pipeline.data_loader.label_col)
    eval_results = pipeline.model_wrapper.evaluate_ds(tuple([data, label]))
    assert_lt(eval_results["rmse"], 1.0)

    pipeline.create_submission()
