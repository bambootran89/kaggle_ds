config_name: "meta_lgbm"
data_loader {
    name: "vk.sales.data_loaders.Top3pMetaModelDataLoader"
    data_dir: "./vk/sales/data_tiny"
    force_preprocess: false
}
model_wrapper {
    name: "vk.sales.model_wrappers.LGBMModelWrapper"
    lgbm_params {
        learning_rate: 0.07
        n_estimators: 100
    }
}
trainer {
    name: "vk.base.trainers.LgbmTrainer"
    # uncomment the next line to train on full dataset
#    train_full: true
}
metrics: "rmse"
