"""Air quality forecasting on odctl: simulated data, Feast, MLflow, Airflow and an assistant."""

# PyIceberg reads its environment variables when it is first imported, so the settings that
# define them must load before any module of this package imports PyIceberg.
from airq.core import config as config
