import os
import random

from vk.utils.logger import logger

TRAIN_DOWN_SAMPLE = "train_down_sample.csv"


class TinyDataset:
    # TODO
    def __init__(self):
        self.input_dir = "./data"
        self.output_dir = "./data_tiny"


def down_sample_train_data(folder_name: str, train_filename: str) -> None:
    down_sample_data_path = os.path.join(folder_name, TRAIN_DOWN_SAMPLE)
    downloaded_label_count = 456846
    full_train_data_length = 184903890
    select_threshold = downloaded_label_count / (
        full_train_data_length - downloaded_label_count
    )
    f_out = open(down_sample_data_path, "w")
    logger.info("Down Sampling ...")
    with open(os.path.join(folder_name, train_filename)) as f:
        f_out.write(next(f))
        for line in f:
            is_attributed = line[-2]
            if is_attributed == "1" or random.random() <= select_threshold:
                f_out.write(line)
        f_out.close()
    logger.info(f"Save successfully at {down_sample_data_path}")


if __name__ == "__main__":
    random.seed(0)
    down_sample_train_data("data_tiny", "train.csv")
