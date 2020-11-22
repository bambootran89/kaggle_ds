config_name: "lgbm_full"
data_loader {
    name: "vk.sales.data_loaders.DataLoader"
    data_dir: "data"
    force_preprocess: false
    gen_profiling: false
}
model_wrapper {
    name: "vk.sales.model_wrappers.LGBMModelWrapper"
    lgbm_params {
        learning_rate: 0.1
        n_estimators: 2600
        objective: "poisson"
        num_leaves: 13
        colsample_bytree: 0.8234
        min_child_samples: 299
        min_child_weight: 0.1
        min_split_gain: 0.0
        max_depth: -1
        reg_alpha: 2
        reg_lambda: 5
        subsample_freq: 1
        subsample: 0.855
        subsample_for_bin: 200000
        random_state: 42
    }
}
trainer {
    name: "vk.base.trainers.LgbmTrainer"
    # uncomment the next line to train on full dataset
    # train_full: true
    lgbm_params {
        verbose: true
        # early_stopping_rounds: 300
    }
}
metrics: "rmse"
metrics_to_analyze: "rmse"
