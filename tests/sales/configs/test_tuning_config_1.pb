searcher {
  name: "vk.base.searchers.BayesSearcher"
  bayes_params {
    verbose: 1
    return_train_score: true
    n_iter: 2
  }
}
xgb_tuning_params {
  max_depth: 2
  max_depth: 3
  min_child_weight: 2
  min_child_weight: 3
  n_estimators: 2
}
score: "neg_root_mean_squared_error"
