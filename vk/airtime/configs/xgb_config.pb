config_name: "xgb"
data_loader {
    name: "vk.airtime.data_loaders.BaseAirtimeCreditDataLoader"
    data_dir: "data"
    force_preprocess: false
    gen_profiling: true
}
model_wrapper {
    name: "vk.base.model_wrappers.XGBClassifierModelWrapper"
    xgb_params {
        objective: "binary:logistic"
        learning_rate: 0.05
        n_estimators: 1000
    }
}
trainer {
    name: "vk.base.trainers.XGBTrainer"
    xgb_params {
        verbose: true
        early_stopping_rounds: 50
    }
}
metrics: "auc"
metrics_to_analyze: "max_f1"
