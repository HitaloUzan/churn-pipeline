import numpy as np

from model.policy import RetentionAssumptions, expected_value, realized_value
from model.retention import evaluate_policies


def test_expected_value_breaks_even_at_cost():
    a = RetentionAssumptions(save_rate=0.5, horizon_months=10, contact_cost=0.0, incentive_months=1.0)
    # gain = p * 0.5 * 100 * 10 = 500p ; cost = 100 -> break-even at p = 0.2
    assert np.isclose(expected_value(0.2, 100.0, a), 0.0)
    assert expected_value(0.3, 100.0, a) > 0
    assert expected_value(0.1, 100.0, a) < 0


def test_realized_value_only_counts_contacted():
    a = RetentionAssumptions(save_rate=1.0, horizon_months=1, contact_cost=0.0, incentive_months=0.0)
    value = realized_value([1, 0, 1], [10.0, 10.0, 10.0], [True, True, False], a)
    assert value == 10.0


def test_oracle_policy_is_an_upper_bound():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    raw = np.clip(y * 0.4 + rng.uniform(0, 0.6, 500), 0, 1)
    monthly = rng.uniform(20, 120, 500)
    result = evaluate_policies(raw, raw, y, monthly)
    best = max(v["value"] for k, v in result.items() if k != "oracle_churners_only")
    assert result["oracle_churners_only"]["value"] >= best
