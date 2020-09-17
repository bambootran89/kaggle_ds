config_name: "catboost"
data_loader {
    name: "vk.sales.data_loaders.CatboostDataLoader"
    data_dir: "data"
    force_preprocess: false
}
model_wrapper {
    name: "vk.sales.model_wrappers.CatboostModelWrapper"
    catboost_params {
        learning_rate: 0.002
        n_estimators: 1000
        random_state: 42
        loss_function: "RMSE"
        od_wait: 25
        depth: 5
        l2_leaf_reg: 1
        one_hot_max_size: 200
        min_data_in_leaf: 1
        bagging_temperature: 1
        border_count: 32
        max_ctr_complexity: 2
    }
}
trainer {
    name: "vk.base.trainers.CatboostTrainer"
    # train_full: true
    catboost_params {
        verbose: true
        early_stopping_rounds: 20
    }
}
metrics: "RMSE"
