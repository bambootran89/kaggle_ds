  saver {
    submission_name: "xgboost_submission"
  }
  data_loader {
    name: "vk.sales.data_loaders.Top3pDataLoader"
    data_dir: "data/"
    force_preprocess: false
  }
  model_wrapper {
    name: "vk.sales.model_wrappers.XGBModelWrapper"
    xgb_params {
        max_depth: 10
        n_estimators: 500
        use_gpu: true
    }
  }
  trainer {
    name: "vk.base.trainers.XGBTrainer"
    # uncomment the next line to train on full dataset
    # train_full: true
    xgb_params {
        verbose: true
        early_stopping_rounds: 20
    }
  }
  metrics: 'rmse'
