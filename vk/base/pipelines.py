import os
from abc import ABC, abstractmethod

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
        self.run_name = (
            self.config.save.run_name
            if self.config.save.run_name
            else utils.random_string(3)
        )

    def run(self, exp_name):
        self.train(exp_name)
        self.create_submission()

    def train(self, exp_name: str):
        model_dir = self._set_model_dir(exp_name)
        print("Start training the model.")
        self.trainer.train(model_dir)

    def hyperparam_tuning(self, path_to_tuning_config: str, exp_name: str, phase: str):
        model_dir = self._set_model_dir(exp_name)
        print(f"Start hyperparameter tuning with {path_to_tuning_config}")
        self.trainer.hyperparam_tuning(path_to_tuning_config, model_dir, phase)

    def _set_model_dir(self, exp_name: str) -> str:
        self.model_wrapper.name = exp_name
        return utils.get_model_dir(self.model_wrapper.name, self.run_name)

    @abstractmethod
    def _create_submission(self, name):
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
        submission_name = (
            self.config.save.submission_name
            if self.config.save.submission_name
            else utils.random_string(3)
        )
        submission_dir = os.path.join("./", "submissions")
        dirs.create_dirs([submission_dir])
        self._create_submission(submission_name)

    def get_data_loader(self) -> BaseDataLoader:
        print("Get data loader")
        return factory.create(self.config.data_loader.name)(self.config)

    def get_model_wrapper(self):
        self.model_wrapper = factory.create(self.config.model_wrapper.name)(self.config)

    def get_sub_ds(self):
        return self.data_loader.get_sub_ds()
