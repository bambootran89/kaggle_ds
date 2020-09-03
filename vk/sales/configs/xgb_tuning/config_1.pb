searcher {
  name: "vk.base.searchers.GridSearcher"
  grid_params {
    verbose: 1
    return_train_score: true
  }
}
xgb_tuning_params {
  max_depth: 3
  max_depth: 5
  max_depth: 7
  max_depth: 9
  min_child_weight: 1
  min_child_weight: 3
  min_child_weight: 5
}
score: "neg_root_mean_squared_error"
