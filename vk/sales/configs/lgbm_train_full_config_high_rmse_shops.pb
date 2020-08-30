data_loader {
    name: "vk.sales.data_loaders.Top3pDataLoader"
    data_dir: "data"
    force_preprocess: false
    features_to_drop: "days"
    features_to_drop: "date_shop_item_avg_item_cnt_lag_2"
    features_to_drop: "shop_city"

}
model_wrapper {
    name: "vk.sales.model_wrappers.LGBMModelWrapper"
    lgbm_params {
        learning_rate: 0.1
        n_estimators: 1000
        num_leaves: 30
        max_depth: 15
    }
}
trainer {
    name: "vk.base.trainers.LgbmTrainer"
    # uncomment the next line to train on full dataset
    # train_full: true
}
metrics: "rmse"
saver {
    submission_name: "lgbm_full_high_rmse_shops"
}

sales_config {
    shops_to_train: "./configs/high_rmse_shops.csv"
}
