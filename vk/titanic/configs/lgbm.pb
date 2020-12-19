config_name: "lgbm"
data_loader {
    name: "vk.titanic.data_loaders.LgbmDataLoader"
    data_dir: "data"
}
model_wrapper {
    name: "vk.base.model_wrappers.LgbmClassifierModelWrapper"
    lgbm_params {
        learning_rate: 0.07
        n_estimators: 50
    }
}
trainer {
    name: "vk.base.trainers.LgbmTrainer"
}
metrics: "binary_error"
metrics_to_analyze: "accuracy_score"
metrics_to_analyze: "max_f1"
