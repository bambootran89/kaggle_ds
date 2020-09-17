  config_name: "catboost"
  data_loader {
    name: "vk.sales.data_loaders.CatboostDataLoader"
    data_dir: "./vk/sales/data_tiny"
    force_preprocess: true
  }

  model_wrapper {
    name: "vk.sales.model_wrappers.CatboostModelWrapper"
    catboost_params {
        max_depth: 8
        n_estimators: 300
    }
  }
  trainer {
    name: "vk.base.trainers.CatboostTrainer"
    catboost_params {
        verbose: true
    }
  }
  metrics: "RMSE"
