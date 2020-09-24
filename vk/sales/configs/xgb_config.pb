  config_name: "xgb"
  data_loader {
    name: "vk.sales.data_loaders.DataLoader"
    data_dir: "data/"
    force_preprocess: false
  }
  model_wrapper {
    name: "vk.sales.model_wrappers.XGBModelWrapper"
    xgb_params {
        max_depth: 5
        n_estimators: 1500
        objective: "count:poisson"
        min_child_weight: 0.1
        gamma: 0.1
        learning_rate: 0.1
        colsample_bytree: 0.8
        subsample: 0.6
        reg_alpha: 2
        reg_lambda: 5
    }
  }

  trainer {
    name: "vk.base.trainers.XGBTrainer"
    # uncomment the next line to train on full dataset
    # train_full: true
    xgb_params {
        verbose: true
        early_stopping_rounds: 100
    }
  }
  metrics: 'rmse'
