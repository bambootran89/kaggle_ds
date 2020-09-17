searcher {
    name: "vk.base.searchers.GridSearcher"
    grid_params {
        verbose: 1
        return_train_score: true
    }
}
catboost_tuning_params {
    od_wait: 10
    od_wait: 20
    depth: 5
    depth: 15
}
score: "neg_root_mean_squared_error"
