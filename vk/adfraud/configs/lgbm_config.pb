config_name: "lgbm"
data_loader {
    name: "vk.adfraud.data_loaders.LgbmDataLoader"
    data_dir: "data"
    force_preprocess: false
    features_to_drop: "click_time"
    features_to_drop: "attributed_time"
    features_to_drop: "click_id"
}
model_wrapper {
    name: "vk.base.model_wrappers.LgbmClassifierModelWrapper"
    lgbm_params {
        boosting_type: 'gbdt'
        objective: 'binary'
        metric: 'auc'
        num_leaves: 255
        learning_rate: 0.02
        max_depth: 8
        max_bin: 255
        subsample: 0.9
        subsample_freq: 1
        subsample_for_bin: 100000
        colsample_bytree: 0.6548
        reg_alpha: 19.43
        reg_lambda: 0
        min_split_gain: 0
        min_child_weight: 0
        min_child_samples: 200
        scale_pos_weight: 205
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
