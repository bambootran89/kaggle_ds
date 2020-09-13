config_name: "lgbm"
data_loader {
    name: "vk.adfraud.data_loaders.LgbmDataLoader"
    data_dir: "./vk/adfraud/data_tiny"
    force_preprocess: true
    features_to_drop: "click_time"
    features_to_drop: "attributed_time"
}
model_wrapper {
    name: "vk.adfraud.model_wrappers.LGBMModelWrapper"
    lgbm_params {
        learning_rate: 0.01
        n_estimators: 300
    }
}
trainer {
    name: "vk.base.trainers.LgbmTrainer"
    lgbm_params {
        verbose: true
        early_stopping_rounds: 20
    }
}
saver {
    submission_name: "lgbm_submission"
}
