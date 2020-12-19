data_loader {
    name: 'vk.titanic.data_loaders.LgbmDataLoader'
    data_dir: './vk/titanic/data'
    force_preprocess: true
    gen_profiling: true
}
model_wrapper {
    name: 'vk.base.model_wrappers.LgbmClassifierModelWrapper'
    lgbm_params {
        learning_rate: 0.07
        n_estimators: 2
    }
}
metrics: 'acc'
metrics_to_analyze: 'accuracy_score'
metrics_to_analyze: 'max_f1'
metrics_to_analyze: 'f1'
trainer: {
    name: 'vk.base.trainers.LgbmTrainer'
}
