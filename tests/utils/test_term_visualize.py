from qcore.asserts import AssertRaises, assert_eq

from vk.utils import term_visualize


class TestShowFeatureImportance:
    def test_1(self):
        data = {"a": 1, "b": 10, "c": 5}
        term_visualize.show_feature_importance(data)

    def test_negative_importance(self):
        data = {"a": -1, "b": 0, "c": 1}
        with AssertRaises(ValueError) as assert_raises:
            _ = term_visualize.show_feature_importance(data)

        assertion_error = assert_raises.expected_exception_found
        assert_eq(
            True,
            assertion_error.args[0].startswith(
                "All feature importances need to be non-negative, got data = "
            ),
        )
