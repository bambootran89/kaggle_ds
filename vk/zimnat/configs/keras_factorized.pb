config_name: "keras"
data_loader {
    name: "vk.zimnat.data_loaders.FactorizedDataLoader"
    batch_size: 64,
    data_dir: "data"
    force_preprocess: true
}
model_wrapper {
    name: "vk.zimnat.model_wrappers.KerasFactorizedModelWrapper"
}
trainer {
    name: "vk.base.trainers.KerasTrainer"
    keras_params{
        num_epochs: 15
        verbose_training: true
    }
}
metrics: "log_loss"
