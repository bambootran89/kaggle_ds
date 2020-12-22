from vk.base import model_wrappers


class ModelWrapper(model_wrappers.BaseModelWrapper):
    def __init__(self, config, data_loader):
        super(ModelWrapper, self).__init__(config, data_loader)
        self.metrics = self.config.metrics

    def evaluate_ds(self, dataset):
        # TODO: write evaluate function
        # TODO: use analyze_model instead
        pass


class LGBMModelWrapper(ModelWrapper, model_wrappers.LgbmClassifierModelWrapper):
    def predict(self, dataset):
        return self.model.predict_proba(dataset)[:, 1]


class XGBoostModelWrapper(ModelWrapper, model_wrappers.XGBClassifierModelWrapper):
    def predict(self, dataset):
        return self.model.predict_proba(dataset)[:, 1]
