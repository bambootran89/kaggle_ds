import os

import pandas as pd

from vk.base.pipelines import BasePipeline


class Pipeline(BasePipeline):
    def _create_submission(self):
        print("Creating submission file ...")
        preds = self.model_wrapper.predict_ds(self.get_sub_ds())
        sample_submission = pd.read_csv(
            os.path.join(self.data_loader.data_dir, "gender_submission.csv")
        )
        sample_submission["Survived"] = preds
        submission_path = f"./submissions/keras_submission.csv"
        sample_submission.to_csv(submission_path, index=False)
        print(f"submission was saved to {submission_path}")
