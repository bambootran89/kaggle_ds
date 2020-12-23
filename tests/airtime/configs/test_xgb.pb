config_name: "xgb"
data_loader {
    name: "vk.airtime.data_loaders.BaseAirtimeCreditDataLoader"
    data_dir: "./vk/airtime/data_tiny"
    force_preprocess: false
}
model_wrapper {
    name: "vk.base.model_wrappers.XGBClassifierModelWrapper"
    xgb_params {
        objective: "binary:logistic"
        learning_rate: 0.1
        n_estimators: 5
    }
}
trainer {
    name: "vk.base.trainers.XGBTrainer"
}
metrics: "auc"
metrics_to_analyze: "max_f1"
