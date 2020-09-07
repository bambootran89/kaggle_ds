from vk.zimnat.pipelines import Pipeline


def train_keras():
    path_to_config = "configs/keras_factorized.pb"
    Pipeline(path_to_config).run()


if __name__ == "__main__":
    train_keras()
