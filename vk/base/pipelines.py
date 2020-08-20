import os
from abc import ABC, abstractmethod
from typing import Optional

from vk.base.data_loaders import BaseDataLoader
from vk.base.trainers import BaseTrainer
from vk.utils import dirs, factory, utils
from vk.utils.config import process_config


class BasePipeline(ABC):
    def __init__(self, path_to_config: str):
        self.config = process_config(path_to_config)
        self.data_loader = self.get_data_loader()
        assert self.data_loader.label_col is not None, "label_col must be specified"
        self.get_model_wrapper()
        self.trainer = self.get_trainer()

    def run(self):
        self.train()
        self.create_submission()

    def train(self, exp_name: Optional[str] = None, run_name: Optional[str] = None):
        if exp_name is None:
            exp_name = utils.random_string(3)
        if run_name is None:
            run_name = utils.random_string(3)
        model_dir = utils.get_model_dir(exp_name, run_name)
        print("Start training the model.")
        self.trainer.train(model_dir)

    def hyperparam_tuning(
        self, path_to_tuning_config: str, exp_name: str, run_name: str, phase: str
    ):
        model_dir = utils.get_model_dir(exp_name, run_name)
        print("Start hyperparameter tuning")
        self.trainer.hyperparam_tuning(path_to_tuning_config, model_dir, phase)

    @abstractmethod
    def _create_submission(self):
        pass

    def load_model(self, model_dir: str):
        self.get_model_wrapper()
        self.model_wrapper.load_model(model_dir)
        self.trainer = self.get_trainer()

    def get_trainer(self) -> BaseTrainer:
        return factory.create(self.config.trainer.name)(
            self.model_wrapper, self.data_loader, self.config
        )

    def create_submission(self):
        submission_dir = os.path.join("./", "submissions")
        dirs.create_dirs([submission_dir])
        self._create_submission()

    def get_data_loader(self) -> BaseDataLoader:
        print("Get data loader")
        return factory.create(self.config.data_loader.name)(self.config)

    def get_model_wrapper(self):
        self.model_wrapper = factory.create(self.config.model_wrapper.name)(self.config)

    def get_sub_ds(self):
        return self.data_loader.get_sub_ds()
