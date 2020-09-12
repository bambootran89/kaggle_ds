import os

import pandas as pd
import tqdm

from vk.base.pipelines import BasePipeline
from vk.utils.logger import logger
from vk.utils.utils import reduce_df_mem_usage


class Pipeline(BasePipeline):
    def _create_submission_df(self):
        logger.info("Predicting data...")
        preds = self.chunk_sub_ds_preds()
        sample_submission = pd.read_csv(
            os.path.join(self.data_loader.data_dir, "sample_submission.csv")
        )
        sample_submission["is_attributed"] = preds
        return sample_submission

    def chunk_sub_ds_preds(self):
        preds = []
        chunksize = 10 ** 6
        sub_ds = self.data_loader.processed_sub_path
        for chunk in tqdm.tqdm(pd.read_csv(sub_ds, chunksize=chunksize)):
            chunk = reduce_df_mem_usage(chunk)
            chunk_preds = self.model_wrapper.predict(chunk)
            preds += list(chunk_preds)
        return preds


class TuningPipeline(BasePipeline):
    def _create_submission(self, name):
        pass
