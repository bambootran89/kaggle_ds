from vk.base import model_wrappers


class ModelWrapper(model_wrappers.BaseModelWrapper):
    def __init__(self, config):
        super(ModelWrapper, self).__init__(config)
        self.metrics = self.config.metrics

    def predict(self, dataset):
        return self.model.predict(dataset)


class LGBMModelWrapper(ModelWrapper, model_wrappers.LGBMRegressorModelWrapper):
    pass
