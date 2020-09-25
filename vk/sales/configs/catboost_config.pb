config_name: "catboost"
data_loader {
    name: "vk.sales.data_loaders.DataLoader"
    data_dir: "data"
    force_preprocess: false
}
model_wrapper {
    name: "vk.sales.model_wrappers.CatboostModelWrapper"
    catboost_params {
        learning_rate: 0.1
        reg_lambda: 5
        n_estimators: 1500
        random_state: 42
        objective: "Poisson"
        num_leaves: 13
        min_child_samples: 299
        subsample: 0.855
        bootstrap_type: "Poisson"
        grow_policy: "Lossguide"
    }
}
trainer {
    name: "vk.base.trainers.CatboostTrainer"
    # train_full: true
    catboost_params {
        verbose: true
    }
}
metrics: "Poisson"
