from vk.sales.pipelines import Pipeline, TuningPipeline
from vk.utils import utils


def train_xgb():
    path_to_config = "configs/xgb_config.json"
    exp_name = "xgboost"
    run_name = "default"
    pipeline = Pipeline(path_to_config)
    # TODO: use pipeline.run()
    pipeline.train(exp_name=exp_name, run_name=run_name)
    pipeline.create_submission()


def tune_xgb(load_name):
    # TODO(tu): need to find better parameters, this pipeline results in a RMSE > 1.0
    config_file = "./configs/xgb_config.json"
    tuning_config_file = "./configs/xgb_tuning/config_1.json"
    save_name = "phase_1"
    exp_name = "xgboost"
    run_name = "tuning"
    pipeline = TuningPipeline(config_file)

    if load_name:
        pipeline.load_model(utils.get_model_path(exp_name, run_name, load_name))
    pipeline.hyperparam_tuning(tuning_config_file, exp_name, run_name, save_name)
