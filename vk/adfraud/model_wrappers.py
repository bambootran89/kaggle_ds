from vk.base import model_wrappers


class ModelWrapper(model_wrappers.BaseModelWrapper):
    def __init__(self, config):
        super(ModelWrapper, self).__init__(config)
        self.metrics = self.config.metrics

    def predict(self, dataset):
        """prod of label being 1."""
        return self.model.predict_proba(dataset)[:, 1]


class LGBMModelWrapper(ModelWrapper, model_wrappers.LgbmClassifierModelWrapper):
    pass
