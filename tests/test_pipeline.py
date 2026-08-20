import pandas as pd
import pytest

from pipeline.clean import TARGET_COLUMN, clean
from pipeline.features import add_business_features


@pytest.fixture
def raw_df():
    return pd.DataFrame(
        {
            "customerID": ["A001", "A002", "A003"],
            "TotalCharges": ["100.5", " ", "250.0"],
            "tenure": [10, 0, 20],
            "MonthlyCharges": [10.0, 30.0, 12.5],
            "Churn": ["Yes", "No", "No"],
            "OnlineSecurity": ["Yes", "No", "Yes"],
            "OnlineBackup": ["No", "No", "Yes"],
            "DeviceProtection": ["No", "No", "No"],
            "TechSupport": ["No", "No", "Yes"],
            "StreamingTV": ["No", "No", "No"],
            "StreamingMovies": ["No", "No", "No"],
        }
    )


def test_clean_fills_blank_total_charges_with_zero(raw_df):
    cleaned = clean(raw_df)
    assert cleaned.loc["A002", "TotalCharges"] == 0.0


def test_clean_maps_target_to_binary(raw_df):
    cleaned = clean(raw_df)
    assert cleaned.loc["A001", TARGET_COLUMN] == 1
    assert cleaned.loc["A002", TARGET_COLUMN] == 0


def test_clean_sets_customer_id_as_index(raw_df):
    cleaned = clean(raw_df)
    assert cleaned.index.name == "customerID"
    assert "customerID" not in cleaned.columns


def test_add_business_features_avg_monthly_spend_uses_monthly_charges_when_tenure_zero(raw_df):
    cleaned = clean(raw_df)
    enriched = add_business_features(cleaned)
    assert enriched.loc["A002", "avg_monthly_spend"] == pytest.approx(30.0)


def test_add_business_features_avg_monthly_spend_divides_total_by_tenure(raw_df):
    cleaned = clean(raw_df)
    enriched = add_business_features(cleaned)
    assert enriched.loc["A001", "avg_monthly_spend"] == pytest.approx(10.05)


def test_add_business_features_counts_addon_services(raw_df):
    cleaned = clean(raw_df)
    enriched = add_business_features(cleaned)
    assert enriched.loc["A003", "num_addon_services"] == 3
    assert enriched.loc["A002", "num_addon_services"] == 0
