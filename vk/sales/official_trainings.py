from vk.base import experiment_manager
from vk.base.pipelines import BaseTuningPipeline
from vk.sales import submission_utils
from vk.sales.pipelines import Pipeline


def train_xgb():
    path_to_config = "configs/xgb_config.pb"
    Pipeline(path_to_config).run()


def tune_xgb(load_model_dir: str = None):
    # TODO(tu): need to find better parameters, this pipeline results in a RMSE > 1.0
    config_file = "./configs/xgb_config.pb"
    tuning_config_file = "./configs/xgb_tuning/config_1.pb"
    pipeline = BaseTuningPipeline(config_file)

    if load_model_dir:
        model_path = experiment_manager.get_saved_model_path(load_model_dir)
        pipeline.load_model(model_path)
        print(f"Load model successfully at {model_path}.")

    pipeline.hyperparam_tuning(tuning_config_file)


def train_lgbm():
    path_to_config = "configs/lgbm_config.pb"
    Pipeline(path_to_config).run()


def tune_lgbm(load_model_dir: str = None):
    config_file = "./configs/lgbm_config.pb"
    tuning_config_file = "./configs/lgbm_tuning/config_1.pb"
    pipeline = BaseTuningPipeline(config_file)

    if load_model_dir:
        model_path = experiment_manager.get_saved_model_path(load_model_dir)
        pipeline.load_model(model_path)
        print(f"Load model successfully at {model_path}.")

    pipeline.hyperparam_tuning(tuning_config_file)


def train_lgbm_high_rmse_shops():
    path_to_config = "./configs/lgbm_train_full_config_high_rmse_shops.pb"
    Pipeline(path_to_config).run()


def ensemble(train_again: bool):
    config_paths = ["./configs/lgbm_poisson.pb", "./configs/lgbm_poisson_hard_shops.pb"]
    lgbm_merge_path = "./submissions/ensembled_lgbm.csv"

    if train_again:
        for config_path in config_paths:
            pipeline = Pipeline(config_path)
            pipeline.run()

    submission_paths = [
        experiment_manager.get_sub_path_from_most_recent_run(config_path)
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
