data_loader {
    name: "vk.airtime.data_loaders.DataLoader"
    data_dir: "./vk/airtime/data_tiny"
    force_preprocess: false
}
model_wrapper {
    name: "vk.airtime.model_wrappers.LGBMModelWrapper"
    lgbm_params {
        objective: 'binary'
        learning_rate: 0.1
        n_estimators: 2
    }
}
trainer {
    name: "vk.base.trainers.LgbmTrainer"
}
metrics: "auc"
}
