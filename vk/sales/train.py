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
        submission_path = f"./submissions/{self.config.model_wrapper.name}.csv"
        print(f"Saving submission to {submission_path}")
        sample_submission.to_csv(submission_path, index=False)
        print(f"submission was saved to {submission_path}")


def main(path_to_config: str):
    pipeline = Pipeline(path_to_config)
    pipeline.train()
    pipeline.create_submission()


if __name__ == "__main__":
    main("configs/tf_config.json")
