from vk.sales.pipelines import Pipeline, TuningPipeline
from vk.utils import utils


def train_xgb():
    path_to_config = "configs/xgb_config.json"
    exp_name = "xgboost"
    pipeline = Pipeline(path_to_config)
    # TODO: use pipeline.run()
    pipeline.train(exp_name)
    pipeline.create_submission()


def tune_xgb(load_name):
    # TODO(tu): need to find better parameters, this pipeline results in a RMSE > 1.0
    config_file = "./configs/xgb_config.json"
    tuning_config_file = "./configs/xgb_tuning/config_1.json"
    exp_name = "xgboost"
    save_name = "phase_1"
    pipeline = TuningPipeline(config_file)

    if load_name:
        model_path = utils.get_model_path(
            pipeline.model_wrapper.name, pipeline.run_name, save_name
        )
        pipeline.load_model(model_path)
        print(f"Load model successfully at {model_path}.")

    pipeline.hyperparam_tuning(tuning_config_file, exp_name=exp_name, phase=save_name)


if __name__ == '__main__':
    train_xgb()
