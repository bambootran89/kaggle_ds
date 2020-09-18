import os

import pandas as pd

from vk.base.pipelines import BasePipeline


class Pipeline(BasePipeline):
    def _create_submission_df(self):
        preds = self.model_wrapper.predict(self.get_sub_ds())
        sample_submission = pd.read_csv(
            os.path.join(self.data_loader.data_dir, "gender_submission.csv")
        )
        sample_submission["Survived"] = preds
        return sample_submission

    def _analysis_error(self):
        pass
