data_loader {
    name: "vk.sales.data_loaders.Top3pDataLoader"
    data_dir: "./vk/sales/data_tiny"
    force_preprocess: true
}
model_wrapper {
    name: "vk.sales.model_wrappers.LGBMModelWrapper"
    lgbm_params {
        learning_rate: 0.07
        n_estimators: 50
    }
}
trainer {
    name: "vk.base.trainers.LgbmTrainer"
    # uncomment the next line to train on full dataset
#    train_full: true
}
metrics: "rmse"
saver {
    submission_name: "lgbm_submission"
}
