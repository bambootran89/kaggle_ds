import os

from vk.base import experiment_manager
from vk.base.pipelines import BaseTuningPipeline
from vk.sales import submission_utils
from vk.sales.pipelines import Pipeline
from vk.utils.logger import logger


def train_xgb():
    path_to_config = "configs/xgb_config.pb"
    Pipeline(path_to_config).run()


def tune_xgb(load_model_dir: str = None):
    config_file = "./configs/xgb_config.pb"
    tuning_config_file = "./configs/xgb_tuning/config_1.pb"
    pipeline = BaseTuningPipeline(config_file)

    if load_model_dir:
        model_path = os.path.join(load_model_dir, "model_0")
        pipeline.load_model(model_path)
        logger.info(f"Load model successfully at {model_path}.")

    pipeline.tune_hyperparam(tuning_config_file)


def train_lgbm():
    path_to_config = "configs/lgbm_poisson.pb"
    Pipeline(path_to_config).run()
    submit_path = experiment_manager.get_sub_path_from_most_recent_run(path_to_config)
    submission_utils.postprocess_submission(submit_path)


def tune_lgbm(load_model_dir: str = None):
    config_file = "./configs/lgbm_poisson.pb"
    tuning_config_file = "./configs/lgbm_tuning/config_1.pb"
    pipeline = BaseTuningPipeline(config_file)

    if load_model_dir:
        model_path = os.path.join(load_model_dir, "model_0")
        pipeline.load_model(model_path)
        logger.info(f"Load model successfully at {model_path}.")

    pipeline.tune_hyperparam(tuning_config_file)


def train_lgbm_high_rmse_shops():
    path_to_config = "./configs/lgbm_train_full_config_high_rmse_shops.pb"
    Pipeline(path_to_config).run()


def ensemble(train_again: bool):
    config_paths = ["./configs/lgbm_poisson.pb", "./configs/lgbm_poisson_hard_shops.pb"]
    lgbm_merge_path = "./experiments/ensembled_lgbm.csv"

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
    logger.info(f"Final submission was saved to {lgbm_merge_path}")


def ensemble_avg(train_again: bool):
    config_paths = ["./configs/lgbm_poisson.pb", "./configs/catboost_config.pb"]
    ensemble_path = "./experiments/ensembled_avg.csv"

    if train_again:
        for config_path in config_paths:
            pipeline = Pipeline(config_path)
            pipeline.run()

    submission_paths = [
        experiment_manager.get_sub_path_from_most_recent_run(config_path)
        for config_path in config_paths
    ]

    submission_utils.create_weighted_average_submission(
        list_submission_paths=submission_paths,
        weights=[2 / 3, 1 / 3],
        res_submission_path=ensemble_path,
    )
    logger.info(f"Final submission was saved to {ensemble_path}")


def train_catboost():
    path_to_config = "configs/catboost_config.pb"
    Pipeline(path_to_config).run()


def tune_catboost(load_model_dir: str = None):
    config_file = "./configs/catboost_config.pb"
    tuning_config_file = "./configs/catboost_tuning/config.pb"
    pipeline = BaseTuningPipeline(config_file)

    if load_model_dir:
        model_path = os.path.join(load_model_dir, "model_0")
        pipeline.load_model(model_path)
        logger.info(f"Load model successfully at {model_path}.")

    pipeline.tune_hyperparam(tuning_config_file)


def analyze_model():
    path_to_config = "configs/lgbm_poisson.pb"
    pipeline = Pipeline(path_to_config)
    pipeline.load_most_recent_saved_model()
    pipeline.analyze_model(features_to_analyze=["shop_id"])


if __name__ == "__main__":
    # train_xgb()
    train_lgbm()  # LB 0.78506
    # analyze_model()
    # train_lgbm_high_rmse_shops()
    # train_multi_model_xgb()
    # ensemble(train_again=True)
    # train_catboost()
    # tune_catboost()
    # ensemble_avg(train_again=True)  # LB 0.83246
    # tune_lgbm()
