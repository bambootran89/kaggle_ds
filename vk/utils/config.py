from dotmap import DotMap
from google.protobuf import json_format, text_format

from vk.utils.protos import config_pb2, tuning_config_pb2


def process_config_pb(config_pb_file: str, is_tuning_config: bool = False):
    with open(config_pb_file, "r") as f:
        config = (
            config_pb2.Config()
            if not is_tuning_config
            else tuning_config_pb2.TuningConfig()
        )
        pb = text_format.MergeLines(f, config)

    return DotMap(json_format.MessageToDict(pb, preserving_proto_field_name=True))
