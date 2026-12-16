"""Settings used by more than one module. Each reads its environment variable, with a local default.

The defaults are the addresses a process on your machine uses. Airflow's container sets
`PYICEBERG_CATALOG__ODCTL__*`, `FEAST_REGISTRY` and `MLFLOW_TRACKING_URI` to its own addresses in
odctl's compose file, so a module that reads only those runs in both places.
"""

import os
from itertools import product
from pathlib import Path

# The folder that holds `ccfraud/` and `dags/`.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

NAMESPACE = "ccfraud"
FEAST_PROJECT = "ccfraud"

# The seed of the simulation. The same seed gives the same data, and so the same figures, on every run.
DEFAULT_SEED = 42
# The start of the simulation, 2026-12-01T00:00:00Z, in epoch milliseconds.
START_MS = 1_796_083_200_000
DAY_MS = 86_400_000

# The window sizes of the book's rolling aggregates, as DuckDB interval text, and their column suffix,
# and the ten features that the Flink job, the request-time path and the checks all compute.
WINDOWS = {"10m": "10 minutes", "1h": "1 hour", "1d": "1 day", "7d": "7 days"}
FEATURE_COLUMNS = [
    *[f"{kind}_{window}" for window, kind in product(WINDOWS, ("sum", "count"))],
    "time_since_last_trans",
    "distance_km",
]

# The delay period, one weekly block: a transaction's feedback is taken as incomplete for 7 days.
# 84% of disputes arrive within it (`simulation.DISPUTE_DELAY`), as the Handbook's delay is one week.
DELAY_DAYS = 7
# How long a block lasts. The issuer cancels the card and the cardholder gets a new one, so after this
# many days the card's transactions are scored again as the reissued card.
REISSUE_DAYS = 3
# The investigators' daily budget, k cards. Counted from `ground_truth` (the cards with a fraud each
# day, over `transactions`), a seeded run has 11.9 fraud cards a day on days 0 to 34 (2 to 29) and 45.9
# on days 35 to 69 (29 to 62), among 400 cards. So k = 10 is 2.5% of the cards, and about the number of
# fraud cards of the first weeks: CP@k moves with what the model finds, and a k far below the number
# of frauds would cap it.
CARDS_PER_DAY = 10
# The share of cardholders that the investigate DAG fails to reach. Their cards get no outcome that
# day and wait for a dispute.
UNREACHABLE_SHARE = 0.2
# An investigation covers each of the card's transactions of the alert's day and the two days before.
INVESTIGATION_DAYS = 3

# PyIceberg reads the catalog named `odctl` from these variables, and so do Feast's IcebergSource
# and desflow's Iceberg sink. Airflow's container already sets them.
for _name, _value in {
    "TYPE": "rest",
    "URI": "http://127.0.0.1:8181",
    "WAREHOUSE": "s3://warehouse/",
    "S3__ENDPOINT": "http://127.0.0.1:8333",
    "S3__ACCESS_KEY_ID": "user",
    "S3__SECRET_ACCESS_KEY": "password",
    "S3__PATH_STYLE_ACCESS": "true",
    "S3__REGION": "us-east-1",
}.items():
    os.environ.setdefault(f"PYICEBERG_CATALOG__ODCTL__{_name}", _value)
CATALOG_NAME = "odctl"

# Kafka as a process on your machine reaches it. Flink and the other containers use `broker-1:19092`.
KAFKA_BOOTSTRAP = os.getenv("CCFRAUD_KAFKA", "127.0.0.1:9092")
TRANSACTIONS_TOPIC = "ccfraud.transactions"

# Keep MLflow's hint about a skill and its download progress bars out of every command's output.
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5004")
MODEL_NAME = "ccfraud"
# The registry aliases of the model in service and the one in the shadow test.
CHAMPION_ALIAS = "champion"
CHALLENGER_ALIAS = "challenger"
# The Feast feature service of the model (the name that `definitions.fraud_v1` has, which a test
# checks, because that file is loaded by the feature server without this package), the column that
# holds the time to read features at, and the label column.
FEATURE_SERVICE = "fraud_v1"
EVENT_COLUMN = "event_timestamp"
LABEL = "is_fraud"
# The rules file is logged with every model version, and the client reads it for the weeks before
# there is a model.
RULES_FILE = PROJECT_ROOT / "ccfraud" / "serving" / "rules.yaml"

# The model server as your machine reaches it. It scores with the version the client names, so one
# server serves both the champion and the challenger. OTLP is where the scoring client sends its
# latency histogram.
SERVE_URL = os.getenv("CCFRAUD_SERVE_URL", "http://127.0.0.1:5003")
OTLP_ENDPOINT = os.getenv("CCFRAUD_OTLP", "http://127.0.0.1:4318")

FEAST_REGISTRY = os.getenv(
    "FEAST_REGISTRY", "postgresql+psycopg://user:password@127.0.0.1:5432/feast"
)
# The online store, Valkey, as your machine reaches it. Feast's Redis store speaks to it.
VALKEY_HOST = os.getenv("CCFRAUD_VALKEY_HOST", "127.0.0.1")
VALKEY_PORT = int(os.getenv("CCFRAUD_VALKEY_PORT", "6379"))
VALKEY_USER = os.getenv("CCFRAUD_VALKEY_USER", "user")
VALKEY_PASSWORD = os.getenv("CCFRAUD_VALKEY_PASSWORD", "password")
FEAST_ONLINE_STORE = os.getenv(
    "FEAST_ONLINE_STORE",
    f"{VALKEY_HOST}:{VALKEY_PORT},username={VALKEY_USER},password={VALKEY_PASSWORD}",
)
# The feature server as your machine reaches it, and as Flink reaches it inside the odctl network.
FEAST_SERVE_URL = os.getenv("CCFRAUD_FEAST_URL", "http://127.0.0.1:6566")
FEAST_SERVE_URL_IN_NETWORK = "http://feast-serve:6566"

# Flink's REST API as your machine reaches it, and the container that runs its SQL client.
FLINK_REST = os.getenv("CCFRAUD_FLINK_REST", "http://127.0.0.1:8082")
FLINK_CONTAINER = "flink-jobmanager"
JOB_NAME = "ccfraud-features"

# The Evidently server as your machine reaches it. Airflow reaches it at `http://evidently:8000`.
EVIDENTLY_URL = os.getenv("CCFRAUD_EVIDENTLY_URL", "http://127.0.0.1:8089")
EVIDENTLY_PROJECT = "ccfraud"

# Airflow's REST API as your machine reaches it.
AIRFLOW_URL = os.getenv("CCFRAUD_AIRFLOW_URL", "http://127.0.0.1:8085")
AIRFLOW_USER = "user"
AIRFLOW_PASSWORD = "password"

# S3 as your machine reaches it, for uploading the DAGs.
S3_ENDPOINT = os.getenv("CCFRAUD_S3_ENDPOINT", "http://127.0.0.1:8333")
S3_ACCESS_KEY = "user"
S3_SECRET_KEY = "password"
DAG_BUCKET = "airflow"
DAG_PREFIX = "dags"
