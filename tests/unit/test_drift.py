from model_monitor.drift import ks_statistic, missing_rate, psi


def test_psi_near_zero_for_same_distribution():
    values = [float(i) for i in range(100)]
    assert psi(values, values) < 0.05


def test_psi_increases_under_shift():
    expected = [float(i) for i in range(100)]
    actual = [float(i + 40) for i in range(100)]
    assert psi(expected, actual) > psi(expected, expected)


def test_missing_rate():
    rows = [{"a": 1, "b": None}, {"a": 1, "b": 2}]
    assert missing_rate(rows, ["a", "b"]) == 0.25


def test_ks():
    assert ks_statistic([1, 2, 3, 4], [1, 2, 3, 4]) == 0.0
