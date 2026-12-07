"""Expected-value retention policy — pure functions, no training dependencies,
so the API image can import it (see src/model/retention.py and ADR-009)."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RetentionAssumptions:
    save_rate: float = 0.25  # share of contacted would-be churners the offer retains
    horizon_months: int = 12  # revenue horizon credited to a saved customer
    contact_cost: float = 5.0  # cost of one outreach, any outcome
    incentive_months: float = 1.0  # discount given to every contacted customer, in months of fee


def expected_value(p_churn, monthly_charges, a: RetentionAssumptions = RetentionAssumptions()):
    p_churn = np.asarray(p_churn, dtype=float)
    monthly = np.asarray(monthly_charges, dtype=float)
    gain = p_churn * a.save_rate * monthly * a.horizon_months
    cost = a.contact_cost + a.incentive_months * monthly
    return gain - cost


def realized_value(y_true, monthly_charges, contacted, a: RetentionAssumptions = RetentionAssumptions()):
    """Value of a contact list against actual outcomes (expected over the save_rate)."""
    y = np.asarray(y_true, dtype=float)
    monthly = np.asarray(monthly_charges, dtype=float)
    contacted = np.asarray(contacted, dtype=bool)
    gain = y * a.save_rate * monthly * a.horizon_months
    cost = a.contact_cost + a.incentive_months * monthly
    return float(((gain - cost) * contacted).sum())
