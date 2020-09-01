from vk.sales import submission_utils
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
    config_file = "./configs/xgb_config.pb"
    tuning_config_file = "./configs/xgb_tuning/config_1.json"
    exp_name = "default_tuning"
    save_name = "phase_1"
    pipeline = TuningPipeline(config_file)

    if load_name:
        model_path = utils.get_model_path(
            pipeline.model_wrapper.name, exp_name, load_name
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
    config_file = "./configs/lgbm_config.pb"
    tuning_config_file = "./configs/lgbm_tuning/config_1.json"
    save_name = "phase_1"
    exp_name = "default_tuning"
    pipeline = TuningPipeline(config_file)

    if load_name:
        model_path = utils.get_model_path(
            pipeline.model_wrapper.name, exp_name, load_name
        )
        pipeline.load_model(model_path)
        print(f"Load model successfully at {model_path}.")

    pipeline.hyperparam_tuning(tuning_config_file, exp_name, save_name)


def train_lgbm_high_rmse_shops():
    path_to_config = "./configs/lgbm_train_full_config_high_rmse_shops.pb"
    pipeline = Pipeline(path_to_config)
    pipeline.train(exp_name="lgbm_full_high_rmse_shops")
    pipeline.create_submission()


def ensemble(train_again: bool):
    config_paths = ["./configs/lgbm_poisson.pb", "./configs/lgbm_poisson_hard_shops.pb"]
    lgbm_merge_path = "./submissions/lgbm_merge_poisson_1000.csv"

    if train_again:
        for config_path in config_paths:
            pipeline = Pipeline(config_path)
            pipeline.train(exp_name="any_name")
            pipeline.create_submission()

    submission_paths = [
        submission_utils.get_submission_path_from_pb_config(config_path)
        for config_path in config_paths
    ]

    submission_utils.override_submission(
        sub_path_src=submission_paths[1],
        sub_path_dst=submission_paths[0],
        sub_path_res=lgbm_merge_path,
    )
    print(f"Final submission was saved to {lgbm_merge_path}")


if __name__ == "__main__":
    # train_xgb()
    # train_lgbm()
    # train_lgbm_high_rmse_shops()
    # train_multi_model_xgb()
    # ensemble(train_again=True)
    ensemble(train_again=True)
