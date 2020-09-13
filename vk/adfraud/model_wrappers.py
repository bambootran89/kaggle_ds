import tqdm

from vk.base import model_wrappers
from vk.utils.utils import reduce_df_mem_usage


class ModelWrapper(model_wrappers.BaseModelWrapper):
    def __init__(self, config):
        super(ModelWrapper, self).__init__(config)
        self.metrics = self.config.metrics

    def predict(self, dataset):
        """prod of label being 1."""
        preds = []
        for chunk in tqdm.tqdm(dataset):
            chunk = reduce_df_mem_usage(chunk)
            chunk_preds = self.model.predict_proba(chunk)[:, 1]
            preds += list(chunk_preds)
        return preds


class LGBMModelWrapper(ModelWrapper, model_wrappers.LgbmClassifierModelWrapper):
    pass
