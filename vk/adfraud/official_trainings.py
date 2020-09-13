from vk.adfraud.pipelines import Pipeline


def train_lgbm():
    path_to_config = "./configs/lgbm_config.pb"
    Pipeline(path_to_config).run()


def train_keras():
    path_to_config = "./configs/keras.pb"
    Pipeline(path_to_config).run()


def load_last_model_create_submission(path_to_config: str) -> None:
    pipeline = Pipeline(path_to_config)
    pipeline.load_most_recent_saved_model()
    pipeline.create_submission()


if __name__ == "__main__":
    # train_lgbm()
    train_keras()
