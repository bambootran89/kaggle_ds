config_name: "keras"
data_loader {
    name: "vk.adfraud.data_loaders.KerasDataLoader"
    batch_size: 128,
    data_dir: "./vk/adfraud/data_tiny"
    force_preprocess: false
    features_to_drop: "click_time"
    features_to_drop: "attributed_time"
    features_to_drop: "click_id"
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
        num_epochs: 2
        verbose_training: true
    }
}
metrics: "acc"
