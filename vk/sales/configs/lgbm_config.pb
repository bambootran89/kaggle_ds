config_name: "lgbm"
data_loader {
    name: "vk.sales.data_loaders.Top3pDataLoader"
    data_dir: "data_tiny"
    force_preprocess: false
}
model_wrapper {
    name: "vk.sales.model_wrappers.LGBMModelWrapper"
    lgbm_params {
        learning_rate: 0.075
        n_estimators: 3000
        objective: "regression"
        boosting_type: "gbdt"
        num_leaves: 18
        colsample_bytree: 0.55
        min_child_samples: 399
        min_child_weight: 0.1
        min_split_gain: 0.001
        max_depth: -1
        reg_alpha: 2
        reg_lambda: 5
        subsample_freq: 0
        subsample: 0.75
        subsample_for_bin: 100000
        random_state: 42
    }

}
trainer {
    name: "vk.base.trainers.LgbmTrainer"
    # uncomment the next line to train on full dataset
    # train_full: true
    lgbm_params {
        verbose: true
        early_stopping_rounds: 200
    }
}
metrics: "rmse"
saver {
    submission_name: "lgbm_submission"
}
