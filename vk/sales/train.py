import os

import pandas as pd

from vk.base.pipelines import BasePipeline


class Pipeline(BasePipeline):
    def _create_submission(self):
        print("Creating submission file ...")
        preds = self.model_wrapper.predict_ds(self.get_sub_ds())
        sample_submission = pd.read_csv(
            os.path.join(self.config.data_loader.data_dir, "sample_submission.csv")
        )
        sample_submission["item_cnt_month"] = preds
        submission_path = f"./submissions/xgboost_submission.csv"
        print(f"Saving submission to {submission_path}")
        sample_submission.to_csv(submission_path, index=False)
        print(f"submission was saved to {submission_path}")


def pipeline_train_submit(path_to_config: str, exp_name: str, run_name: str):
    pipeline = Pipeline(path_to_config)
    pipeline.train(exp_name=exp_name, run_name=run_name)
    pipeline.create_submission()


def main(path_to_config: str):
    exp_name = "xgboost"
    run_name = "default"
    pipeline_train_submit(path_to_config, exp_name, run_name)


if __name__ == "__main__":
    main("configs/xgb_config.json")
