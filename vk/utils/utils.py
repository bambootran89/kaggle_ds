import argparse
import hashlib
import os
import pickle
import random
import string
import subprocess
import typing
from datetime import datetime

import GPUtil
import numpy as np
import pandas as pd

from vk.utils.logger import logger

MODEL_DIR_ROOT = "./saved_models"


def get_args():
    argparser = argparse.ArgumentParser(description=__doc__)
    argparser.add_argument(
        "-cd",
        "--config_dir",
        dest="config",
        metavar="C",
        default=None,
        help="The Configuration file",
    )

    argparser.add_argument(
        "-e",
        "--evaluate",
        dest="evaluate",
        metavar="C",
        default=False,
        help="Option to evaluate on test data",
    )

    argparser.add_argument(
        "-s",
        "--submit",
        dest="submit",
        action="store_true",
        help="Option to submit the predictions to competition",
    )

    argparser.add_argument(
        "-t",
        "--testing",
        dest="testing",
        metavar="C",
        default=False,
        help="Option to test with tiny data first",
    )

    argparser.add_argument(
        "-sn", "--save_name", dest="save_name", default="final", help="Save model name"
    )

    argparser.add_argument(
        "-td", "--tuning_dir", dest="tuning", default=None, help="Tuning config file"
    )

    argparser.add_argument(
        "-ln", "--load_name", dest="load_name", default=None, help="Load model name"
    )

    args = argparser.parse_args()
    return args


def save_as_pickle(a, path, filename):
    """
        Save an object as a pickle file
        :param a: The python object. Can be list, dict etc.
        :param path: The path where to save.
        :param filename: The filename
        """
    if not os.path.exists(path):
        os.makedirs(path)
    file_path = os.path.join(path, filename)
    with open(file_path, "wb") as handle:
        pickle.dump(a, handle)
    logger.info(f"Save successfully at {file_path}.")


def load_pickle(path_to_obj):
    # open a file, where you stored the pickled data
    file = open(path_to_obj, "rb")
    # dump information to that file
    obj = pickle.load(file)
    # close the file
    file.close()

    return obj


def get_file_lines(file_path: str) -> int:
    return len(open(file_path).readlines())


def random_string(length: int = 10) -> str:
    """Return a random string of lowercase letters and digits with a given length.

    Args:
        length: output length

    Returns:
        a random string with length being `length`
    """
    return "".join(
        [random.choice(string.ascii_letters + string.digits) for n in range(length)]
    )


def current_time_str() -> str:
    now = datetime.now()
    return now.strftime("%y%m%d_%H%M%S")


def get_model_dir(model_name: str, exp_name: str) -> str:
    return os.path.join(MODEL_DIR_ROOT, model_name, exp_name)


def get_model_path(model_name: str, exp_name: str, file_name: str) -> str:
    return os.path.join(get_model_dir(model_name, exp_name), file_name)


def get_first_k_lines(file_path: str, k: int = -1) -> typing.List[str]:
    """Return a list of first k lines in file_path.

    Args:
        file_path: path to file
        k: number of lines. If -1, read the whole file

    Returns:
        a list of stripped strings, each is one line of the file.
    """
    assert k > -2, k
    with open(file_path, "r") as f:
        all_lines = f.read().splitlines()
        assert k <= len(
            all_lines
        ), f"File has {len(all_lines)} lines which is less than {k} required lines."
        if k == -1:
            return all_lines
        return all_lines[:k]


def reduce_df_mem_usage(
    df: pd.DataFrame,
    cols: typing.Union[typing.List[str], None] = None,
    verbose: bool = False,
) -> pd.DataFrame:
    if cols is None:
        cols = df.columns
    # make sure cols is a subset of df.columns
    invalid_cols = [col for col in cols if col not in df.columns]
    assert len(invalid_cols) == 0, f"cols that are not in df.columns: {invalid_cols}"
    numerics = ["int16", "int32", "int64", "float16", "float32", "float64"]
    start_mem = df.memory_usage().sum() / 1024 ** 2
    for col in df.columns:
        col_type = df[col].dtypes
        if col_type not in numerics:
            continue
        c_min = df[col].min()
        c_max = df[col].max()
        if str(col_type)[:3] == "int":
            if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                df[col] = df[col].astype(np.int8)
            elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                df[col] = df[col].astype(np.int16)
            elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                df[col] = df[col].astype(np.int32)
            elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                df[col] = df[col].astype(np.int64)
        else:
            if c_min > np.finfo(np.float16).min and c_max < np.finfo(np.float16).max:
                df[col] = df[col].astype(np.float16)
            elif c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                df[col] = df[col].astype(np.float32)
            else:
                df[col] = df[col].astype(np.float64)
    end_mem = df.memory_usage().sum() / 1024 ** 2
    if verbose:
        print(
            "Mem. usage decreased to {:5.2f} Mb ({:.1f}% reduction)".format(
                end_mem, 100 * (start_mem - end_mem) / start_mem
            )
        )
    return df


def is_gpu_available():
    return (
        len(
            GPUtil.getAvailable(
                order="first",
                limit=1,
                maxLoad=0.5,
                maxMemory=0.5,
                includeNan=False,
                excludeID=[],
                excludeUUID=[],
            )
        )
        > 0
    )


def preview_file(filename: str) -> None:
    logger.info("\nFirst 10 lines of {}:".format(filename))
    out = subprocess.getoutput(f"head -10 {filename}")
    logger.info(out)
    logger.info("Num lines:")
    out = subprocess.getoutput(f"wc -l {filename}")
    logger.info(out)


def hash_str(s: str, num_hash_buckets: int) -> int:
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest(), 16) % num_hash_buckets
