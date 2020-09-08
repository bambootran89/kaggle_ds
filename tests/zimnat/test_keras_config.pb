data_loader {
    name: "vk.zimnat.data_loaders.FactorizedDataLoader"
    batch_size: 64,
    data_dir: "./vk/zimnat/data_tiny/"
    force_preprocess: true
}
model_wrapper {
    name: "vk.zimnat.model_wrappers.KerasFactorizedModelWrapper"
}
trainer {
    name: "vk.base.trainers.KerasTrainer"
    keras_params{
        num_epochs: 2
        verbose_training: true
    }
}
metrics: "log_loss"
