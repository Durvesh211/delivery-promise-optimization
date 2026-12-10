from typing import Optional
from pydantic import BaseModel, Field, ConfigDict


class PredictionRequest(BaseModel):
    """Input features required for delivery prediction."""

    seller_id: str = Field(min_length=1)

    total_items: int = Field(ge=1)
    unique_products: int = Field(ge=1)
    total_weight_g: float = Field(ge=0)

    max_weight_g: Optional[float] = Field(default=None, ge=0)
    max_length_cm: Optional[float] = Field(default=None, ge=0)
    max_height_cm: Optional[float] = Field(default=None, ge=0)
    max_width_cm: Optional[float] = Field(default=None, ge=0)

    unique_categories: int = Field(ge=1)
    shipping_distance_km: Optional[float] = Field(default=None, ge=0)

    purchase_hour: int = Field(ge=0, le=23)
    purchase_month: int = Field(ge=1, le=12)
    purchase_weekday: int = Field(ge=0, le=6)
    is_weekend: int = Field(ge=0, le=1)

    hour_sin: float
    hour_cos: float
    weekday_sin: float
    weekday_cos: float


class PredictionResponse(BaseModel):

    mae_estimate_days: float
    raw_p90_days: float
    calibrated_p90_days: float
    promised_delivery_days: int


class BatchPredictionRequest(BaseModel):
    orders: list[PredictionRequest] = Field(
        min_length=1,
        max_length=500
    )


class BatchPredictionResponse(BaseModel):
    count: int
    predictions: list[PredictionResponse]