from google.protobuf import json_format, text_format
from tensorflow.keras import optimizers

from vk.utils.protos import config_pb2, stack_config_pb2, tuning_config_pb2


def process_config_pb(config_pb_file: str, is_tuning_config: bool = False):
    with open(config_pb_file, "r") as f:
        config = (
            config_pb2.Config()
            if not is_tuning_config
            else tuning_config_pb2.TuningConfig()
        )
        pb = text_format.MergeLines(f, config)
    return pb


def process_stack_config_pb(config_pb_file: str):
    with open(config_pb_file, "r") as f:
        config = stack_config_pb2.StackingModel()
        pb = text_format.MergeLines(f, config)
    return pb


def pb_to_dict(config):
    return json_format.MessageToDict(config, preserving_proto_field_name=True)


def get_keras_optimizer(model_config):
    optimizer_type = model_config.optimizer.WhichOneof("optimizer")
    if optimizer_type == "adam":
        optimizer_params = pb_to_dict(model_config.optimizer.adam)
        return optimizers.Adam(**optimizer_params)
    elif optimizer_type == "sgd":
        optimizer_params = pb_to_dict(model_config.optimizer.sgd)
        return optimizers.SGD(**optimizer_params)
    raise TypeError("Optimizer %s is not supported." % optimizer_type)
