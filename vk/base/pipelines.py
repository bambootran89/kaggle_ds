from abc import ABC, abstractmethod
from typing import List

from vk.base import experiment_manager
from vk.base.data_loaders import BaseDataLoader, ModelStackingDataLoader
from vk.base.experiment_manager import ExperimentManger, TuningExpManager
from vk.base.model_analysis import ModelAnalysis
from vk.base.trainers import BaseTrainer
from vk.utils import factory, utils
from vk.utils.config import process_config_pb
from vk.utils.dataset import extract_feature_label
from vk.utils.logger import logger


class BasePipeline(ABC):
    """Base class for pipeline.

    Attributions:
        config:
            the pb object of the prototext config file
            (passed via path_to_config when initialized)
        data_loader:
            a data loader object, a subclass of base.data_loaders.BaseDataLoader.
        trainer:
            a trainer object, a subclass of base.trainers.BaseTrainer.
        experiment_manager:
            a base.experiment_manager.ExperimentManager object.
    """

    def __init__(self, path_to_config: str):
        logger.info("=" * 80)
        logger.info(f"Running pipeline with config {path_to_config}")
        logger.info("=" * 80)
        self.path_to_config = path_to_config
        self.config = process_config_pb(path_to_config)
        self.data_loader = self._get_data_loader()
        self.data_loader.preprocess_if_needed()
        assert self.data_loader.label_col is not None, "label_col must be specified"
        self._get_model_wrapper()
        self.trainer = self._get_trainer()
        self.exp_manager = ExperimentManger(path_to_config)

    @classmethod
    def init_from_model_path(cls, model_path: str):
        """Initialize the pipeline by model path."""
        return cls(experiment_manager.get_config_path_from_model_path(model_path))

    def run(self):
        self.exp_manager.create_new_run_dir()
        handler_id = logger.add(self.exp_manager.get_log_path())
        self.train()
        self.analysis_error()
        self.create_submission()
        logger.remove(handler_id)

    def train(self):
        model_dir = self.exp_manager.run_dir
        logger.info("Start training the model.")
        self.trainer.train(model_dir)

    def load_model(self, model_path: str):
        """Loads a trained model from model_path."""
        self._get_model_wrapper()
        self.model_wrapper.load_model(model_path)
        self.trainer = self._get_trainer()

    def load_most_recent_saved_model(self):
        """Loads the most recent saved model.

        The run directory is implied from the self.exp_manager.
        """
        self.load_model(self.exp_manager.get_most_recent_saved_model_path())

    def get_most_recent_run_dir(self):
        self.exp_manager.get_most_recent_run_dir()

    # TODO: deprecate this method
    def feature_val_ds(self, exp_name, file_name):
        model_path = utils.get_model_path(self.model_wrapper.name, exp_name, file_name)
        self.load_model(model_path)
        logger.info(f"Load model successfully at {model_path}")
        val_ds = self.data_loader.get_val_ds()
        val_label = self.data_loader.label_col
        feature, true_labels = extract_feature_label(val_ds, val_label)
        pred_labels = self.model_wrapper.predict_ds(feature)
        return feature, true_labels, pred_labels

    def create_submission(self):
        logger.info("Creating submission file ...")
        submission = self._create_submission_df()
        submission_path = self.exp_manager.get_submission_path()
        logger.info(f"Saving submission to {submission_path}")
        submission.to_csv(submission_path, index=False)
        logger.info(f"submission was saved to {submission_path}")

    def get_sub_ds(self):
        """Returns the submission dataset."""
        return self.data_loader.get_sub_ds()

    # TODO: deprecate this method
    def analysis_error(self, model_path=None):
        logger.warning("===========DEPRECATION WARNING==============")
        logger.warning("This methods will be deprecated in favor of analyze_model.")
        logger.warning("Please use analyze_model instead.")
        logger.warning("===========END OF DEPRECATION WARNING==============")
        if model_path is not None:
            self.load_model(model_path)
            logger.info(f"Load model successfully at {model_path}")
        logger.info(f"Error Analysis")
        self._analysis_error()

    def analyze_model(self, features_to_analyze: List[str]) -> None:
        """Analyze the model on the validation dataset.

        The trained model is evaluated based on metrics for predictions slicing by
        each categorical feature specified by features_to_analyze.

        Args:
            features_to_analyze: list of features for doing analysis.
        """
        logger.info(f"Model Analysis")
        assert len(self.config.metrics_to_analyze) > 0, (
            "At least one metrics_to_analyze must be specified. "
            "Add the metrics_to_analyze in the pipeline config"
        )
        ModelAnalysis(
            self.data_loader,
            self.model_wrapper,
            features_to_analyze,
            metric_names=self.config.metrics_to_analyze,
            output_dir=self.exp_manager.get_model_analysis_dir(),
        ).analyze()

    def _get_trainer(self) -> BaseTrainer:
        return factory.create(self.config.trainer.name)(
            self.model_wrapper, self.data_loader, self.config
        )

    # TODO: deprecate me
    def _analysis_error(self):
        pass

    # TODO: remove abstracmetod, raise NotImplemetedError instead. This way
    # the dummy method does not need to be specified in the subclasses.
    # Of course, the end subclass needs to define this method explicitly.
    @abstractmethod
    def _create_submission_df(self):
        pass

    def _get_data_loader(self) -> BaseDataLoader:
        return factory.create(self.config.data_loader.name)(self.config)

    def _get_model_wrapper(self):
        self.model_wrapper = factory.create(self.config.model_wrapper.name)(
            self.config, self.data_loader
        )


# TODO: docstring
class BaseTuningPipeline(BasePipeline):
    def __init__(self, path_to_config):
        super(BaseTuningPipeline, self).__init__(path_to_config)
        self.tuning_exp_manager = TuningExpManager(path_to_config)

    def tune_hyperparam(self, path_to_tuning_config: str):
        self.tuning_exp_manager.create_new_tuning_dir(path_to_tuning_config)

        handler_id = logger.add(self.tuning_exp_manager.get_log_path())
        model_dir = self.tuning_exp_manager.run_dir

        logger.info("=" * 80)
        logger.info(f"Start hyperparameter tuning with {path_to_tuning_config}")
        logger.info("=" * 80)
        self.trainer.tune_hyperparam(path_to_tuning_config, model_dir)
        logger.remove(handler_id)

    def _create_submission_df(self):
        pass


# TODO: docstring
class BaseModelStackingPipeline(BasePipeline):
    def run(self):
        self.exp_manager.create_new_run_dir()
        handler_id = logger.add(self.exp_manager.get_log_path())
        self.train()
        logger.remove(handler_id)

    def _create_submission_df(self):
        pass


# TODO: docstring
class BaseStackingPipeline(BasePipeline):
    def __init__(self, path_to_config: str, base_model_paths: List[str]):
        super(BaseStackingPipeline, self).__init__(path_to_config)
        self.data_loader = self._get_data_loader()
        self.trainer = self._get_trainer()
        self.base_model_paths = base_model_paths

    def _get_data_loader(self) -> ModelStackingDataLoader:
        return factory.create(self.config.data_loader.name)(self.config)

    def _get_meta_features(self, base_features):
        meta_features = {}
        for model_path in self.base_model_paths:
            base_pipeline = BaseModelStackingPipeline.init_from_model_path(model_path)
            run_dir = base_pipeline.exp_manager.run_dir
            base_pipeline.load_model(model_path)
            meta_feature = base_pipeline.model_wrapper.predict(base_features)
            meta_features[run_dir] = meta_feature
        return meta_features

    def run(self):
        self.exp_manager.create_new_run_dir()
        handler_id = logger.add(self.exp_manager.get_log_path())
        base_features = self.data_loader.get_base_features()
        meta_features = self._get_meta_features(base_features)
        self.data_loader.process_meta_ds(meta_features)
        self.train()
        self.create_submission()
        logger.remove(handler_id)

    @abstractmethod
    def _create_submission_df(self):
        pass
