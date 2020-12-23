import random

import numpy as np
from qcore.asserts import AssertRaises, assert_eq

from vk.utils import utils


class TestRandomString:
    def test_length(self):
        length = random.randint(1, 100)
        str1 = utils.random_string(length)
        # sanity check
        assert_eq(length, len(str1))

    def test_different_each_time(self):
        str1 = utils.random_string(5)
        str2 = utils.random_string(5)
        # check two calls return differnt strings
        assert_eq(2, len(set([str1, str2])))


class TestGetFirstKLines:
    def setup_class(self):
        self.file_path = "./tests/utils/vocabs.txt"  # a b c d e

    def test_1(self):
        got = utils.get_first_k_lines(self.file_path)
        expected = ["a", "b", "c", "d", "e"]
        assert_eq(expected, got)

    def test_2(self):
        got = utils.get_first_k_lines(self.file_path, 3)
        expected = ["a", "b", "c"]
        assert_eq(expected, got)

    def test_3(self):
        got = utils.get_first_k_lines(self.file_path, 0)
        expected = []
        assert_eq(expected, got)

    def test_4(self):
        got = utils.get_first_k_lines(self.file_path, 5)
        expected = ["a", "b", "c", "d", "e"]
        assert_eq(expected, got)

    def test_5(self):
        with AssertRaises(AssertionError) as assert_raises:
            _ = utils.get_first_k_lines(self.file_path, 6)

        assertion_error = assert_raises.expected_exception_found
        assert_eq(True, assertion_error.args[0].startswith("File has"))


def test_hash_str():
    s = "hello_world"
    num_hash_buckets = 10 ** 8
    expected = 48544497
    assert_eq(expected, utils.hash_str(s, num_hash_buckets))


def test_apply_numpy_function():
    test_array = np.arange(10, dtype="float")
    test_array[2:4] = np.nan
    mean_test_array = 5.0
    assert_eq(mean_test_array, utils.apply_numpy_function(test_array, "mean"))
