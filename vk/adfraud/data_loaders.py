from vk.base.data_loaders import BaseDataLoader


class TfDataLoader(BaseDataLoader):
    # TODO
    def __init__(self, config):
        super(TfDataLoader, self).__init__(config)
        self.metrics = self.config.metrics
