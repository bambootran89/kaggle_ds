config_name: "keras"
data_loader {
    name: "vk.adfraud.data_loaders.KerasDataLoader"
    batch_size: 4096,
    data_dir: "data"
    force_preprocess: false
}
model_wrapper {
    name: "vk.adfraud.model_wrappers.KerasModelWrapper"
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
