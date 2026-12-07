"""Pydantic request/response schemas for the churn prediction API."""

from typing import Literal

from pydantic import BaseModel, Field

YesNo = Literal["Yes", "No"]
InternetDependentService = Literal["Yes", "No", "No internet service"]


class CustomerFeatures(BaseModel):
    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1] = Field(..., description="1 if the customer is a senior citizen")
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(..., ge=0, le=100, description="Months as a customer")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: InternetDependentService
    OnlineBackup: InternetDependentService
    DeviceProtection: InternetDependentService
    TechSupport: InternetDependentService
    StreamingTV: InternetDependentService
    StreamingMovies: InternetDependentService
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Bank transfer (automatic)", "Credit card (automatic)", "Electronic check", "Mailed check"
    ]
    MonthlyCharges: float = Field(..., ge=0)
    TotalCharges: float = Field(..., ge=0)

    model_config = {
        "json_schema_extra": {
            "example": {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 1,
                "PhoneService": "No",
                "MultipleLines": "No phone service",
                "InternetService": "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 29.85,
                "TotalCharges": 29.85,
            }
        }
    }


class RetentionRecommendation(BaseModel):
    contact: bool = Field(..., description="True when the expected value of a retention offer is positive")
    expected_value: float = Field(
        ..., description="Expected value of contacting, in the same currency as MonthlyCharges"
    )
    assumptions: dict = Field(..., description="Business assumptions behind expected_value (ADR-009)")


class PredictionResponse(BaseModel):
    churn_probability: float = Field(..., description="Calibrated probability of churn (isotonic, ADR-009)")
    raw_score: float = Field(..., description="Uncalibrated model score, inflated by scale_pos_weight")
    calibrated: bool
    churn_prediction: Literal["Yes", "No"]
    risk_band: Literal["low", "medium", "high"]
    retention: RetentionRecommendation


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_loaded: bool


class MetricsResponse(BaseModel):
    model: dict
