import os

from vk.sales import train
from vk.utils import utils


def test_tuning():
    path_to_config = "./tests/sales/config/test_config.json"
    pipeline = train.Pipeline(path_to_config)
    exp_name = "xgboost"
    run_name = "tuning_test"

    # Tuning lần 1
    tuning_config_1 = "./tests/sales/config/test_tuning_config_1.json"
    pipeline.hyperparam_tuning(tuning_config_1, exp_name, run_name, "phase_1")
    # Load model
    pipeline.model_wrapper.model = None
    pipeline.load_model(
        os.path.join(utils.get_model_dir(exp_name, run_name), "phase_1")
    )
    print("-" * 100)
    # Tuning lần 2
    tuning_config_2 = "./tests/sales/config/test_tuning_config_2.json"
    pipeline.hyperparam_tuning(tuning_config_2, exp_name, run_name, "phase_2")
