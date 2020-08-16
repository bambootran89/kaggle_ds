import os

import pandas as pd

from vk.base.pipelines import BasePipeline
from vk.utils import utils


def _create_submission(pipeline, submit_ds):
    print("Creating submission file ...")
    preds = pipeline.model_wrapper.predict_ds(submit_ds)
    sample_submission = pd.read_csv(
        os.path.join(pipeline.data_loader.data_dir, "gender_submission.csv")
    )
    sample_submission["Survived"] = preds
    submission_path = f"./submissions/keras_submission.csv"
    sample_submission.to_csv(submission_path, index=False)
    print(f"submission was saved to {submission_path}")


class Pipeline(BasePipeline):
    def _create_submission(self):
        _create_submission(self, self.get_sub_ds())


def pipeline_train(config_file, exp_name, run_name):
    pipeline = Pipeline(config_file)
    pipeline.train(exp_name=exp_name, run_name=run_name)
    model_dir = utils.get_model_dir(exp_name, run_name)
    model_dir = os.path.join(model_dir, "epoch_15")
    # pipeline.load_model(model_dir)


def pipeline_load_eval_submit(config_file: str, model_dir: str):
    pipeline = Pipeline(config_file)
    pipeline.load_model(os.path.join(model_dir, "epoch_15"))
    pipeline.model_wrapper.evaluate_ds(pipeline.data_loader.get_train_ds())
    pipeline.create_submission()


if __name__ == "__main__":
    config_file = "./configs/keras_config.json"
    exp_name = "keras"
    run_name = "default"
    pipeline_train(config_file, exp_name, run_name)
    model_dir = utils.get_model_dir(exp_name, run_name)
    pipeline_load_eval_submit(config_file, model_dir)
