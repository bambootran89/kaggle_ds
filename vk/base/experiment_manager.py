import datetime
import os
import re
import shutil

from vk.utils.config import process_config_pb


class ExperimentManger:
    """Class managing folder structure of an experiment.

    For each experiment, there will be one run_dir under _root_dir that contains
    all related information about the run, e.g. run log, config file, submission
    csv file, trained model, and a model_analysis folder. This class provides methods
    for managing all folder and file names. It also allows users to start from a
    specific run_dir and continue running the experiment, which is helpful for
    fine-tuning tasks.

    Attributes:
        run_dir: path to the run directory, will be a subdir of _root_dir.
            This run_dir string also contains time stamp.
    """

    _root_dir = "./experiments"
    _log_filename = "run.log"
    config_filename = "config.pb"
    _submission_filename = "submission.csv"
    _model_analysis_dir = "model_analysis"

    def __init__(self, path_to_config: str, should_create_new_run_dir: bool = True):
        """
        Args:
            path_to_config: path to proto config file.
            should_create_new_run_dir: create new experiment subfolder (True) or not
                (False). If not, set the experiment subfolder to the most recent run.
        """
        self._path_to_config = path_to_config
        self._config = process_config_pb(self._path_to_config)
        self._config_name = self._config.config_name
        if not self._config_name:
            self._config_name = "unnamed"
        self._should_create_new_run_dir = should_create_new_run_dir
        self.run_dir = self._get_run_dir()

    def _get_run_dir(self):
        if not self._should_create_new_run_dir:
            return self.get_most_recent_run_dir()
        return os.path.join(
            self._root_dir, self._config_name + "_" + self._get_time_stamp()
        )

    @staticmethod
    def _get_time_stamp() -> str:
        """Returns a time stamp string in format 'YYmmdd_HHMMSS'.

        Example: 200907_123344.
        """
        return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")[2:]

    def create_new_run_dir(self):
        # TODO: why some tests fail if we create self.run_dir directlly?
        _make_dir_if_needed(self.run_dir)
        self._copy_config_file()

    def _copy_config_file(self):
        shutil.copyfile(self._path_to_config, self.get_config_path())

    # TODO: depricate this method
    def create_analysis_error_dir(self):
        analysis_error_dir = os.path.join(self.run_dir, "analysis_error")
        _make_dir_if_needed(analysis_error_dir)
        return analysis_error_dir

    def get_submission_path(self):
        return self._make_path(self._submission_filename)

    def get_log_path(self):
        return self._make_path(self._log_filename)

    def get_config_path(self):
        return self._make_path(self.config_filename)

    def get_model_analysis_dir(self):
        res = self._make_path(self._model_analysis_dir)
        _make_dir_if_needed(res)
        return res

    def _make_path(self, filename: str) -> str:
        return os.path.join(self.run_dir, filename)

    def get_most_recent_run_dir(self):
        """Return the run_dir corresponding to the most recent timestamp.

        Raises:
            IOError if there is no such folder
        """
        folder = os.path.join(self._root_dir)
        subfolders = sorted(
            [
                sub
                for sub in os.listdir(folder)
                if os.path.isdir(os.path.join(folder, sub))
                and sub.startswith(self._config_name + "_")
                and bool(re.match("[0-9]{6}_[0-9]{6}", sub[-13:]))
            ],
            key=lambda x: x[-13:],  # YYmmDD_HHMMSS
        )
        if not subfolders:
            raise IOError(
                f"Could not find any experiment with config {self._path_to_config}"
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
    """Returns submission path from the most recent run with config = config_path."""
    experiment_manager = ExperimentManger(config_path, should_create_new_run_dir=False)
    return experiment_manager.get_submission_path()


def get_config_path_from_model_path(model_path: str) -> str:
    run_dir = os.path.dirname(model_path)
    config_full_path = os.path.join(run_dir, ExperimentManger.config_filename)
    assert os.path.exists(
        config_full_path
    ), f"{config_full_path} does not exists in the same directory with {model_path}"
    return config_full_path


class TuningExpManager(ExperimentManger):
    _root_dir = "./experiments/tuning"

    def __init__(self, path_to_config: str, create_new: bool = True):
        super(TuningExpManager, self).__init__(path_to_config, create_new)
        self.run_dir = self._get_run_dir()

    def get_tuning_config_path(self):
        return self._make_path("tuning_config.pb")

    def _copy_tuning_config_file(self, path_to_tuning_config: str):
        shutil.copyfile(path_to_tuning_config, self.get_tuning_config_path())

    def create_new_tuning_dir(self, path_to_tuning_config: str):
        _make_dir_if_needed(self.run_dir)
        self._copy_config_file()
        self._copy_tuning_config_file(path_to_tuning_config)
