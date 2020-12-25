from typing import Dict

import pandas as pd

from vk.airtime.data_loaders import ServingDataLoader
from vk.base.pipelines import BasePipeline
from vk.utils import factory


class Pipeline(BasePipeline):
    def create_submission(self):
        pass

    def _create_submission_df(self):
        pass


class ServingPipeline(BasePipeline):
    """
    Pipeline takes data as the input of dataloader.

    Attributions:
        input_data:
            A dictionary of input pandas dataframes.

    """

    def __init__(self, path_to_config: str, input_data_dict: Dict[str, pd.DataFrame]):
        self.input_data_dict = input_data_dict
        super(ServingPipeline, self).__init__(path_to_config)

    def _get_data_loader(self) -> ServingDataLoader:
        return factory.create(self.config.data_loader.name)(
            self.config, self.input_data_dict
        )

    # TODO: create output with 3 columns: sdt, ung, phi in next days
    def create_submission(self):
        pass

    def _create_submission_df(self):
        pass
