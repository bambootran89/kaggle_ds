import os

import pandas as pd

from vk.base.pipelines import BasePipeline
from vk.utils.logger import logger


class Pipeline(BasePipeline):
    def _create_submission_df(self):
        logger.info("Predicting data...")
        preds = self.model_wrapper.predict(self.get_sub_ds())
        sample_submission = pd.read_csv(
            os.path.join(self.data_loader.data_dir, "sample_submission.csv")
        )
        sample_submission["is_attributed"] = preds
        return sample_submission


class TuningPipeline(BasePipeline):
    def _create_submission_df(self):
        pass
