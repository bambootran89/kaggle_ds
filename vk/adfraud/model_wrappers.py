from vk.base import model_wrappers


class ModelWrapper(model_wrappers.BaseModelWrapper):
    # TODO
    def __init__(self, config):
        super(ModelWrapper, self).__init__(config)
        self.metrics = self.config.metrics
