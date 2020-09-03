searcher {
  name: "vk.base.searchers.GridSearcher"
  grid_params {
    verbose: 1
    return_train_score: true
  }
}
xgb_tuning_params {
  subsample: 0.6
  subsample: 0.7
  colsample_bytree: 0.6
  colsample_bytree: 0.7
}
score: "neg_root_mean_squared_error"
