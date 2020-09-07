config_name: "lgbm"
data_loader {
    name: "vk.sales.data_loaders.Top3pDataLoader"
    data_dir: "data_tiny"
    force_preprocess: false
}
model_wrapper {
    name: "vk.sales.model_wrappers.LGBMModelWrapper"
}
trainer {
    name: "vk.base.trainers.LgbmTrainer"
    # uncomment the next line to train on full dataset
    # train_full: true
    lgbm_params {
        verbose: true
        early_stopping_rounds: 200
    }
}
metrics: "rmse"
saver {
    submission_name: "lgbm_submission"
}
