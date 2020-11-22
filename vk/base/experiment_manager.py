import datetime
import os
import re
import shutil

from vk.utils.config import process_config_pb


class ExperimentManger:
    LOG_FILENAME = "run.log"
    CONFIG_FILENAME = "config.pb"
    SUBMISSION_FILENAME = "submission.csv"
    MODEL_ANALYSIS_DIR = "model_analysis"

    def __init__(self, path_to_config: str, create_new: bool = True):
        """
        Args:
            path_to_config:
            create_new: create new experiment subfolder (True) ot not (False). If not,
                set the experiment subfolder to the most recent run.

        """
        self.root_dir = "./experiments"
        self.path_to_config = path_to_config
        self.config = process_config_pb(self.path_to_config)
        self.config_name = self.config.config_name
        if not self.config_name:
            self.config_name = "unnamed"
        self.create_new = create_new
        self.run_dir = self._get_run_dir()

    @staticmethod
    def _get_time_stamp() -> str:
        """Retmurn time stamp string in format 'YYmmdd_HHMMSS'.
        Example: 200907_123344"""
        return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")[2:]

    def _get_run_dir(self):
        if not self.create_new:
            return self.get_most_recent_run_dir()
        return os.path.join(
            self.root_dir, self.config_name + "_" + self._get_time_stamp()
        )

    def create_new_run_dir(self):
        _make_dir_if_needed(self.run_dir)
        self._copy_config_file()

    def create_analysis_error_dir(self):
        analysis_error_dir = os.path.join(self.run_dir, "analysis_error")
        _make_dir_if_needed(analysis_error_dir)
        return analysis_error_dir

    def get_submission_path(self):
        return self._make_path(self.SUBMISSION_FILENAME)

    def get_log_path(self):
        return self._make_path(self.LOG_FILENAME)

    def get_config_path(self):
        return self._make_path(self.CONFIG_FILENAME)

    def get_model_analysis_dir(self):
        res = self._make_path(self.MODEL_ANALYSIS_DIR)
        _make_dir_if_needed(res)
        return res

    def _make_path(self, filename: str) -> str:
        return os.path.join(self.run_dir, filename)

    def _copy_config_file(self):
        shutil.copyfile(self.path_to_config, self.get_config_path())

    def get_most_recent_run_dir(self):
        """Return the run_dir corresponding to the most recent timestamp.

        Raises:
            IOError if there is no such folder
        """
        folder = os.path.join(self.root_dir)
        subfolders = sorted(
            [
                sub
                for sub in os.listdir(folder)
                if os.path.isdir(os.path.join(folder, sub))
                and sub.startswith(self.config_name + "_")
                and bool(re.match("[0-9]{6}_[0-9]{6}", sub[-13:]))
            ],
            key=lambda x: x[-13:],  # YYmmDD_HHMMSS
        )
        if len(subfolders) == 0:
            raise IOError(
                f"Could not find any experiment with config {self.path_to_config}"
            )
        sub = subfolders[-1]
        most_recent_run_dir = os.path.join(folder, sub)
        self.run_dir = most_recent_run_dir
        return self.run_dir

    def get_most_recent_saved_model_path(self):
        model_dir = self.get_most_recent_run_dir()
        model_filename = sorted(
            [
                model_.split(".")[0]  # keras models end with .index, .data-
                for model_ in os.listdir(model_dir)
                if model_.startswith("model_")
                and os.path.isfile(os.path.join(model_dir, model_))
            ],
            key=lambda model_epoch: int(model_epoch.split("_")[-1]),
        )[-1]
        return os.path.join(model_dir, model_filename)


def _make_dir_if_needed(dir_path: str):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)


def get_sub_path_from_most_recent_run(config_path: str) -> str:
    """Return submission path from the most recent run with config = config_path."""
    experiment_manager = ExperimentManger(config_path, create_new=False)
    return experiment_manager.get_submission_path()


def get_config_path_from_model_path(model_path: str) -> str:
    run_dir = os.path.dirname(model_path)
    config_full_path = os.path.join(run_dir, ExperimentManger.CONFIG_FILENAME)
    assert os.path.exists(
        config_full_path
    ), f"{config_full_path} does not exists in the same directory as {model_path}"
    return config_full_path


class TuningExpManager(ExperimentManger):
    def __init__(self, path_to_config: str, create_new: bool = True):
        super(TuningExpManager, self).__init__(path_to_config, create_new)
        self.root_dir = os.path.join(self.root_dir, "tuning")
        self.run_dir = self._get_run_dir()

    def get_tuning_config_path(self):
        return self._make_path("tuning_config.pb")

    def _copy_tuning_config_file(self, path_to_tuning_config: str):
        shutil.copyfile(path_to_tuning_config, self.get_tuning_config_path())

    def create_new_tuning_dir(self, path_to_tuning_config: str):
        _make_dir_if_needed(self.run_dir)
        self._copy_config_file()
        self._copy_tuning_config_file(path_to_tuning_config)
