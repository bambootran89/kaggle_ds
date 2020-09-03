searcher {
  name: "vk.base.searchers.GridSearcher"
  grid_params {
    verbose: 1
    return_train_score: true
  }
}
lgbm_tuning_params {
  num_leaves: 3
  num_leaves: 5
  num_leaves: 7
  num_leaves: 9
  min_child_weight: 0.001
  min_child_weight: 0.01
  min_child_weight: 0.05
}
score: "neg_root_mean_squared_error"
