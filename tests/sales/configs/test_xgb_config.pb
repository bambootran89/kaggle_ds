data_loader {
    name: "vk.sales.data_loaders.Top3pDataLoader"
    data_dir: "./vk/sales/data_tiny"
    force_preprocess: true
}
model_wrapper {
    name: "vk.sales.model_wrappers.XGBModelWrapper"
    xgb_params {
        max_depth: 5
        n_estimators: 200
        max_depth: 18
        n_estimators: 1000
        min_child_weight: 0.75
        colsample_bytree: 0.8
        subsample: 0.6
        gamma: 0.0
        reg_alpha: 0.0
        reg_lambda: 1.0
        learning_rate: 0.1
        seed: 42
    }
}
trainer {
    name: "vk.base.trainers.XGBTrainer"
    # uncomment the next line to train on full dataset
#    train_full: true
    xgb_params {
        verbose: true
        early_stopping_rounds: 20
    }
}
metrics: "rmse"
saver {
    submission_name: "xgboost_submission"
}
