from qcore.asserts import assert_eq

from vk.base import metrics


class test_metrics_have_unique_name:
    metric_by_name = metrics.get_instantiated_metric_dict()
    metric_names = metric_by_name.keys()
    assert_eq(len(metric_names), len(set(metric_names)))
