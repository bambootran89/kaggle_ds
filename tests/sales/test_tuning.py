# TODO experiment manager for hyperparam_tuning
# import os

# from vk.sales.pipelines import TuningPipeline
# from vk.utils import utils


# def test_tuning():
#     os.mkdir('./saved_models')

#     path_to_config = "./tests/sales/configs/test_xgb_config.pb"
#     exp_name = "test_tuning"
#     pipeline = TuningPipeline(path_to_config)

#     # Tuning phase 1
#     tuning_config_1 = "./tests/sales/configs/test_tuning_config_1.pb"
#     pipeline.hyperparam_tuning(tuning_config_1, exp_name=exp_name, phase="phase_1")
#     __import__("pdb").set_trace()
#     # Load model
#     pipeline.model_wrapper.model = None
#     pipeline.load_model(
#         utils.get_model_path(pipeline.model_wrapper.name, exp_name, "phase_1")
#     )
#     print("-" * 100)
#     # Tuning phase 2
#     tuning_config_2 = "./tests/sales/configs/test_tuning_config_2.pb"
#     pipeline.hyperparam_tuning(tuning_config_2, exp_name=exp_name, phase="phase_2")
