from qcore.asserts import AssertRaises, assert_eq

from vk.base import metrics


class TestComputeMaxF1AndThreshold:
    def test_raise_if_labels_not_binary(self):
        labels = [0, 2]
        preds = [0, 1]
        with AssertRaises(ValueError) as assert_raises:
            metrics.compute_maxf1_and_threshold(labels, preds)

        error_message = assert_raises.expected_exception_found
        assert_eq(
            True,
            error_message.args[0].startswith(
                "Input labels must be binary, got values "
            ),
        )

    def test_1(self):
        labels = [0, 0, 1, 1]
        preds = [0.1, 0.6991, 0.7009, 0.9]
        expected_max_f1 = 1
        expected_threholds_max_f1 = 0.7
        max_f1, threshold_max_1 = metrics.compute_maxf1_and_threshold(labels, preds)
        assert_eq(expected_max_f1, max_f1)
        assert_eq(expected_threholds_max_f1, threshold_max_1, tolerance=1e-8)

    def test_2(self):
        labels = [0, 0, 1, 1]
        preds = [0.9, 0.7, 0.3, 0.1]
        expected_max_f1 = 2 / 3  # pr = 1/2, recall = 1
        max_f1, _ = metrics.compute_maxf1_and_threshold(labels, preds)
        assert_eq(expected_max_f1, max_f1)


def test_metrics_have_unique_name():
    metric_by_name = metrics.get_instantiated_metric_dict()
    metric_names = metric_by_name.keys()
    assert_eq(len(metric_names), len(set(metric_names)))
