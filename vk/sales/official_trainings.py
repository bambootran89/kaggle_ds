from vk.sales.pipelines import Pipeline, TuningPipeline
from vk.utils import utils


def train_xgb():
    path_to_config = "configs/xgb_config.pb"
    exp_name = "default"
    pipeline = Pipeline(path_to_config)
    # TODO: use pipeline.run()
    pipeline.train(exp_name)
    pipeline.create_submission()


def tune_xgb(load_name):
    # TODO(tu): need to find better parameters, this pipeline results in a RMSE > 1.0
    config_file = "./configs/xgb_config.json"
    tuning_config_file = "./configs/xgb_tuning/config_1.json"
    exp_name = "default_tunning"
    save_name = "phase_1"
    pipeline = TuningPipeline(config_file)

    if load_name:
        model_path = utils.get_model_path(
            pipeline.model_wrapper.name, exp_name, save_name
        )
        pipeline.load_model(model_path)
        print(f"Load model successfully at {model_path}.")

    pipeline.hyperparam_tuning(tuning_config_file, exp_name=exp_name, phase=save_name)


def train_lgbm():
    path_to_config = "configs/lgbm_config.pb"
    exp_name = "exp_1"
    pipeline = Pipeline(path_to_config)
    pipeline.train(exp_name=exp_name)
    pipeline.create_submission()


def tune_lgbm(load_name):
    config_file = "./configs/lgbm_config.json"
    tuning_config_file = "./configs/lgbm_tuning/config_1.json"
    save_name = "phase_1"
    exp_name = "tuning"
    pipeline = TuningPipeline(config_file)

    if load_name:
        pipeline.load_model(utils.get_model_path(exp_name, load_name))
    pipeline.hyperparam_tuning(tuning_config_file, exp_name, save_name)


def train_lgbm_high_rmse_shops():
    path_to_config = "./configs/lgbm_train_full_config_high_rmse_shops.pb"
    pipeline = Pipeline(path_to_config)
    pipeline.train(exp_name="lgbm_full_high_rmse_shops")
    pipeline.create_submission()


if __name__ == "__main__":
    # train_xgb()
    # train_lgbm()
    train_lgbm_high_rmse_shops()
