import os

import pandas as pd

from vk.base.pipelines import BasePipeline
from vk.utils import utils


class Pipeline(BasePipeline):
    def _create_submission(self, name):
        print("Creating submission file ...")
        preds = self.model_wrapper.predict_ds(self.get_sub_ds())
        sample_submission = pd.read_csv(
            os.path.join(self.config.data_loader.data_dir, "gender_submission.csv")
        )
        sample_submission["Survived"] = preds
        submission_path = f"./submissions/{name}.csv"
        print(f"Saving submission to {submission_path}")
        sample_submission.to_csv(submission_path, index=False)
        print(f"submission was saved to {submission_path}")


def pipeline_train(config_file: str):
    pipeline = Pipeline(config_file)
    pipeline.train()


def pipeline_load_eval_submit(config_file: str):
    pipeline = Pipeline(config_file)
    pipeline.load_model(utils.get_model_path(pipeline.model_dir, "epoch_15"))
    pipeline.model_wrapper.evaluate_ds(pipeline.data_loader.get_train_ds())
    pipeline.create_submission()


if __name__ == "__main__":
    config_file = "./configs/keras_config.json"
    pipeline_train(config_file)
    pipeline_load_eval_submit(config_file)
