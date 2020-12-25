config_name: "serving_lgbm"
data_loader {
    name: "vk.airtime.data_loaders.ServingDataLoader"
    # This data direction in serving configs
    # only contains preprocessed files.
    data_dir: "data"
    # Do not set False in serving configs.
    force_preprocess: true
    gen_profiling: true
}
model_wrapper {
    name: "vk.base.model_wrappers.LgbmClassifierModelWrapper"
    lgbm_params {
        objective: "binary"
        learning_rate: 0.01
        n_estimators: 1000
    }
}
trainer {
    name: "vk.base.trainers.LgbmTrainer"
    lgbm_params {
        verbose: true
        early_stopping_rounds: 50
    }
}
metrics: "auc"
metrics_to_analyze: "max_f1"
metrics_to_analyze: "roc_auc"
