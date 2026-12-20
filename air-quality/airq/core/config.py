"""Settings used by more than one module. Each reads its environment variable, with a local default.

The defaults are the addresses a process on your machine uses. Airflow's container sets the same
variables to its own addresses in odctl's compose file, so one module runs in both places.
"""

import os
from pathlib import Path

# The folder that holds `airq/` and `dags/`.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

STATION_ID = "syd-01"
NAMESPACE = "airq"
FEAST_PROJECT = "airq"

# The last day of the data that `load --reset` chooses and stores: YYYY-MM-DD, `yesterday` to follow
# the clock, or empty for the most recent Tuesday before today. A Tuesday keeps the weekdays of the
# run, so the data, and every figure computed from it, are the same on any day.
END_DATE = os.getenv("AIRQ_END_DATE", "")

# The seed of the first backfill. Later runs read it back from the tables.
DEFAULT_SEED = 42
FORECAST_LEADS = range(1, 8)
# The share of the days, the newest ones, that a model is tested on.
TEST_SHARE = 0.2

# The buckets of odctl's storage that this project writes to.
WAREHOUSE_BUCKET = "warehouse"
MLFLOW_BUCKET = "mlflow"
S3_REGION = "us-east-1"

# odctl's S3 storage as your machine reaches it: the DAG upload and the catalog's defaults below.
S3_ENDPOINT = os.getenv("AIRQ_S3_ENDPOINT", "http://127.0.0.1:8333")
S3_ACCESS_KEY = os.getenv("AIRQ_S3_ACCESS_KEY", "user")
S3_SECRET_KEY = os.getenv("AIRQ_S3_SECRET_KEY", "password")

# PyIceberg reads the catalog named `odctl` from these variables, and so does desflow's Iceberg
# sink. Airflow's container already sets them.
for _name, _value in {
    "TYPE": "rest",
    "URI": "http://127.0.0.1:8181",
    "WAREHOUSE": f"s3://{WAREHOUSE_BUCKET}/",
    "S3__ENDPOINT": S3_ENDPOINT,
    "S3__ACCESS_KEY_ID": S3_ACCESS_KEY,
    "S3__SECRET_ACCESS_KEY": S3_SECRET_KEY,
    "S3__PATH_STYLE_ACCESS": "true",
    "S3__REGION": S3_REGION,
}.items():
    os.environ.setdefault(f"PYICEBERG_CATALOG__ODCTL__{_name}", _value)
CATALOG_NAME = "odctl"

# Feast's offline store runs its point-in-time join in odctl's Trino, as your machine and as
# Airflow's container reach it. Feast writes the times of a training set's rows in UTC without a
# zone, and Trino reads them in the client's time zone, which the Trino client takes from TZ. So
# every process that imports this module sets TZ to UTC.
TRINO_HOST = os.getenv(
    "AIRQ_TRINO_HOST", "trino" if "AIRFLOW_HOME" in os.environ else "127.0.0.1"
)
TRINO_PORT = int(os.getenv("AIRQ_TRINO_PORT", "8080"))
TRINO_USER = os.getenv("AIRQ_TRINO_USER", "user")
os.environ["TZ"] = "UTC"

# Keep MLflow's hint about a skill and its download progress bars out of every command's output.
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")

MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5004")
MODEL_NAME = "airq-pm25"
FEATURE_SET_TAG = (
    "feature_set"  # the tag of a model version that lists the views it reads
)
EXPERIMENT = "airq-pm25"
ASSISTANT_EXPERIMENT = "airq-assistant"

# The assistant. AIRQ_MODEL is a Pydantic AI model name: `ollama:<model>` for a model on the host's
# Ollama, or a hosted one such as `anthropic:<model>`.
OLLAMA_PREFIX = "ollama:"
ASSISTANT_MODEL = os.getenv("AIRQ_MODEL", "ollama:qwen3:4b-instruct")
# The judge of the evaluation, named as AIRQ_MODEL is; `judge.mlflow_name` turns it into MLflow's
# form. It holds about 5 GB, so it fits in memory beside the assistant.
JUDGE_MODEL = os.getenv("AIRQ_JUDGE_MODEL", "ollama:qwen3.5:9b-q4_K_M")
# The model that writes the aligned judge's guidelines. A local judge thinks before it answers, and
# MemAlign builds this model with thinking on, so a local judge gets the assistant's model, which
# does not think; a hosted judge writes its own.
ALIGN_MODEL = os.getenv(
    "AIRQ_ALIGN_MODEL",
    "ollama:qwen3:4b-instruct"
    if JUDGE_MODEL.startswith(OLLAMA_PREFIX)
    else JUDGE_MODEL,
)
# The name of the judge's scorer in an evaluation, and the experiment that keeps each check of the
# judge against the labelled answers, with the splits of those answers.
JUDGE_NAME = "names_day_and_value"
# The WHO's 24-hour guideline for PM2.5 in micrograms per cubic metre (WHO global air quality
# guidelines, 2021). A day's measured mean is compared with it.
WHO_PM25_24H_GUIDELINE = 15.0
JUDGE_EXPERIMENT = "airq-judge"
SPLITS = ("train", "dev", "test")
# The embedding model that MLflow's align() uses to find similar labelled answers.
EMBEDDING_MODEL = os.getenv("AIRQ_EMBEDDING_MODEL", "ollama:qwen3-embedding:0.6b")
# Ollama as the process reaches it. Airflow's container gets the host's address in LLM_BASE_URL.
OLLAMA_URL = os.getenv("LLM_BASE_URL", "http://127.0.0.1:11434/v1")
# Evaluation on one local model server: two questions at a time, and longer limits than MLflow's
# defaults (a 9b judge that waits for the 4b model otherwise times out after 300 seconds).
os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_WORKERS", "2")
os.environ.setdefault("MLFLOW_GENAI_EVAL_LLM_TIMEOUT", "120")
os.environ.setdefault("MLFLOW_GENAI_EVAL_ASYNC_TIMEOUT", "1200")
# Traces: a short command ends before an asynchronous export finishes, so export synchronously.
# Outside Airflow's container each trace also goes to `telemetry` (Tempo) over OTLP/HTTP. MLflow
# reads these variables when it is imported, so they are set here, before any import of it.
os.environ.setdefault("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")
if "AIRFLOW_HOME" not in os.environ:
    os.environ.setdefault("MLFLOW_TRACE_ENABLE_OTLP_DUAL_EXPORT", "true")
    os.environ.setdefault(
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://127.0.0.1:4318/v1/traces"
    )
    os.environ.setdefault("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", "http/protobuf")
    os.environ.setdefault("OTEL_SERVICE_NAME", "airq-assistant")
PROMPT_NAME = "airq-assistant"
PROMPT_ALIAS = "production"
DATASET_NAME = "airq-assistant-questions"

FEAST_REGISTRY = os.getenv(
    "FEAST_REGISTRY", "postgresql+psycopg://user:password@127.0.0.1:5432/feast"
)

# The Airflow assets that start the next pipeline.
ASSET_FEATURES = "airq_daily_features"  # a new day of data was loaded
ASSET_MODELS = "airq_models"  # a model was trained or promoted
ASSET_FORECASTS = "airq_forecasts"  # new forecasts were written after a model change

# The DAGs of this project, one for each pipeline.
DAG_IDS = ["airq_features", "airq_training", "airq_inference", "airq_assistant_eval"]

# Airflow's API as your machine reaches it. A task inside the container never calls it.
AIRFLOW_URL = os.getenv("AIRQ_AIRFLOW_URL", "http://127.0.0.1:8085")
AIRFLOW_USER = os.getenv("AIRQ_AIRFLOW_USER", "user")
AIRFLOW_PASSWORD = os.getenv("AIRQ_AIRFLOW_PASSWORD", "password")
AIRFLOW_TIMEOUT = 30  # seconds to wait for one call

# Where the DAGs are uploaded, in the S3 storage above.
DAG_BUCKET = "airflow"
DAG_PREFIX = "dags"
# The keys under the DAG prefix that are this project's: its `airq_` DAGs and the package. Other
# projects keep their files under the same prefix.
DAG_PROJECT_PREFIXES = (f"{DAG_PREFIX}/dags/airq_", f"{DAG_PREFIX}/airq/")
