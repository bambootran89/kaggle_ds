from qcore.asserts import assert_lt

from vk.utils import utils
from vk.utils.dataset import extract_feature_label
from vk.sales.pipelines import Pipeline


def test_train_load_xgboost():
    path_to_config = "./tests/sales/configs/test_config.json"
    pipeline = Pipeline(path_to_config)
    # train and save model
    pipeline.train()
    # load model
    pipeline.model_wrapper.model = None
    pipeline.load_model(utils.get_model_path(pipeline.model_dir, "final"))
    print("Loaded model")
    # split data and evaluate
    feature, label = extract_feature_label(
        pipeline.data_loader.get_val_ds(), pipeline.data_loader.label_col
    )

    eval_results = pipeline.model_wrapper.evaluate_ds(tuple([feature, label]))
    assert_lt(eval_results["rmse"], 1.0)

    pipeline.create_submission()
