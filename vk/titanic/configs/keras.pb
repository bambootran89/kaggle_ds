config_name: "keras"
data_loader {
    name: "vk.titanic.data_loaders.TfDataLoader"
    batch_size: 64,
    data_dir: "data"
}
model_wrapper {
    name: "vk.titanic.model_wrappers.KerasModelWrapper"
    keras_params {
        optimizer {
            adam {
                learning_rate: 0.01
            }
        }
    }
}
trainer {
    name: "vk.base.trainers.KerasTrainer"
    keras_params{
        num_epochs: 15
        verbose_training: true
    }
}
metrics: "acc"
