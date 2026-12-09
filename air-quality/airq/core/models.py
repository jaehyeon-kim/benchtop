"""Row models of the four Iceberg tables, used to validate each row before it is written."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class _Row(BaseModel):
    """Base of every row: unknown fields are an error, so a renamed column cannot slip through."""

    model_config = ConfigDict(extra="forbid")

    station_id: str


class Observation(_Row):
    """One hour of measured weather and PM2.5 at the station."""

    ts: datetime
    temperature_2m: float = Field(ge=-20, le=55)
    wind_speed_10m: float = Field(ge=0, le=60)
    precipitation: float = Field(ge=0, le=200)
    pm2_5: float = Field(ge=0, le=500)


class WeatherForecast(_Row):
    """The forecast for one hour, as issued `lead_days` days before it."""

    ts: datetime
    lead_days: int = Field(ge=1, le=7)
    temperature_2m: float = Field(ge=-20, le=55)
    wind_speed_10m: float = Field(ge=0, le=60)
    precipitation: float = Field(ge=0, le=200)


class DailyWeather(_Row):
    """The forecast of one day at one lead, reduced to the three features the models read."""

    day: datetime
    lead_days: int = Field(ge=1, le=7)
    temperature_2m_mean: float
    wind_speed_10m_mean: float = Field(ge=0)
    wet_hours: int = Field(ge=0, le=24)


class DailyAirQuality(_Row):
    """The mean PM2.5 of one day, with the weekend flag and the previous day's mean."""

    day: datetime
    pm2_5: float = Field(ge=0)
    is_weekend: int = Field(ge=0, le=1)
    pm2_5_lag1: float = Field(ge=0)
