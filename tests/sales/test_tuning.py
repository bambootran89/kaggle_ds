from vk.base.pipelines import BaseTuningPipeline


def test_tuning():
    path_to_config = "./tests/sales/configs/test_xgb_config.pb"
    tuning_config_1 = "./tests/sales/configs/test_tuning_config_1.pb"

    pipeline = BaseTuningPipeline(path_to_config)
    pipeline.hyperparam_tuning(tuning_config_1)
