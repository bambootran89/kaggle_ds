searcher {
  name: "vk.base.searchers.BayesSearcher"
  bayes_params {
    verbose: 1
    return_train_score: true
    n_iter: 2
  }
}
xgb_tuning_params {
  max_depth: 3
  max_depth: 10
  min_child_weight: 3
  min_child_weight: 6
}
score: "neg_root_mean_squared_error"
