config_name: "lgbm_hard_shops"
data_loader {
    name: "vk.sales.data_loaders.Top3pDataLoader"
    data_dir: "data"
    force_preprocess: false
    features_to_drop: "days"
    features_to_drop: "date_shop_item_avg_item_cnt_lag_2"
    features_to_drop: "shop_city"
    features_to_drop: "date_shop_item_avg_item_cnt_lag_1"
    features_to_drop: "date_shop_item_avg_item_cnt_lag_3"
}
model_wrapper {
    name: "vk.sales.model_wrappers.LGBMModelWrapper"
    lgbm_params {
        num_leaves: 50
        max_depth: -1
        colsample_bytree: 0.99
        subsample: 0.99
        reg_alpha: 3
        min_split_gain: 0.1
        n_estimators: 800
        min_child_samples: 299
        min_child_weight: 0.1
        reg_lambda: 5
        subsample_freq: 1
        subsample_for_bin: 200000
        learning_rate: 0.1
        random_state: 42
    }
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
    submission_name: "lgbm_poission_hard_shops"
}

sales_config {
    shops_to_train: "./configs/high_rmse_shops.csv"
}
