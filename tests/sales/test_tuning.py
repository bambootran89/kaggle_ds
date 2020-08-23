from vk.sales.pipelines import TuningPipeline
from vk.utils import utils


def test_tuning():
    path_to_config = "./tests/sales/configs/test_config.json"
    pipeline = TuningPipeline(path_to_config)
    exp_name = "xgboost"
    run_name = "tuning_test"

    # Tuning phase 1
    tuning_config_1 = "./tests/sales/configs/test_tuning_config_1.json"
    pipeline.hyperparam_tuning(tuning_config_1, exp_name, run_name, "phase_1")
    # Load model
    pipeline.model_wrapper.model = None
    pipeline.load_model(utils.get_model_path(exp_name, run_name, "phase_1"))
    print("-" * 100)
    # Tuning phase 2
    tuning_config_2 = "./tests/sales/configs/test_tuning_config_2.json"
    pipeline.hyperparam_tuning(tuning_config_2, exp_name, run_name, "phase_2")
