from qcore.asserts import AssertRaises, assert_eq

from vk.utils import term_visualize


class TestShowFeatureImportance:
    def test_1(self):
        data = {'a': 1, 'b': 10, 'c': 5}
        term_visualize.show_feature_importance(data)
