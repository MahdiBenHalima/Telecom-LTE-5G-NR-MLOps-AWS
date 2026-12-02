
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    technology: Literal["LTE", "NR"]
    base_station: str
    sector: str
    timestamp: datetime
    features: dict[str, float | None] = Field(
        description="Features sélectionnées du modèle"
    )


class ActualValueRequest(BaseModel):
    technology: Literal["LTE", "NR"]
    base_station: str
    sector: str
    timestamp: datetime
    rb_utilization: float = Field(ge=0, le=100)


class RawPredictionRequest(BaseModel):
    technology: Literal["LTE", "NR"]
    base_station: str
    sector: str
    timestamp: datetime
    rb_utilization: float = Field(ge=0, le=100)

    # Nouveau KPI nécessaire au modèle LTE
    rrc_users: float | None = Field(
        default=None,
        ge=0
    )
