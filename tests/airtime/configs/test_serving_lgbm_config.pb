config_name: "serving_lgbm"
data_loader {
    name: "vk.airtime.data_loaders.ServingDataLoader"
    # This data direction in serving configs
    # only contains preprocessed files.
    data_dir: "./vk/airtime/data_tiny"
    # Do not set False in serving configs.
    force_preprocess: true
}
model_wrapper {
    name: "vk.base.model_wrappers.LgbmClassifierModelWrapper"
    lgbm_params {
        objective: "binary"
        learning_rate: 0.1
        n_estimators: 5
    }
}
trainer {
    name: "vk.base.trainers.LgbmTrainer"
}
metrics: "auc"
metrics_to_analyze: "max_f1"
metrics_to_analyze: "roc_auc"
