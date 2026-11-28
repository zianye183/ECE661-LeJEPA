from sslbench.utils import config_diff


def test_config_diff_reports_real_changes_and_ignores_safe_keys():
    a = {"method": {"lamb": 0.05}, "data": {"num_workers": 4, "dataset": "cifar10"}, "train": {"save_every": 20}}
    b = {"method": {"lamb": 0.2}, "data": {"num_workers": 8, "dataset": "cifar10"}, "train": {"save_every": 10}}
    assert config_diff(a, b) == ["method.lamb: 0.05 -> 0.2"]
    assert config_diff(a, a) == []
