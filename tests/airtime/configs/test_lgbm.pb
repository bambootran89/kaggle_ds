config_name: "lgbm"
data_loader {
    name: "vk.airtime.data_loaders.BaseAirtimeCreditDataLoader"
    data_dir: "./vk/airtime/data_tiny"
    force_preprocess: false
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
