config_name: "base_lgbm"
data_loader {
    name: "vk.sales.data_loaders.Top3pBaseModelDataLoader"
    data_dir: "./vk/sales/data_tiny"
    force_preprocess: false
}
model_wrapper {
    name: "vk.sales.model_wrappers.LGBMModelWrapper"
    lgbm_params {
        objective: 'poisson'
        learning_rate: 0.1
        n_estimators: 200
        num_leaves: 13
    }
}
trainer {
    name: "vk.base.trainers.LgbmTrainer"
    # uncomment the next line to train on full dataset
#    train_full: true
     lgbm_params {
        verbose: true
        early_stopping_rounds: 20
    }
}
metrics: "rmse"
