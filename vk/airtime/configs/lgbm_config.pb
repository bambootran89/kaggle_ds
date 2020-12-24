config_name: "lgbm"
data_loader {
    name: "vk.airtime.data_loaders.BaseAirtimeCreditDataLoader"
    data_dir: "data"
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
