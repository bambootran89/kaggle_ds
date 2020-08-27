data_loader {
    name: "vk.titanic.data_loaders.TfDataLoader"
    data_dir: "./vk/titanic/data"
}
model_wrapper {
    name: "vk.titanic.model_wrappers.KerasModelWrapper"
}
trainer {
    name: "vk.base.trainers.KerasTrainer"
    keras_params {
        num_epochs: 2
        verbose_training: true
    }
}
metrics: 'acc'
