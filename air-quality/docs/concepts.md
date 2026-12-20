# Concepts

The ideas the project is built on, each with where the code uses it. The README runs them in order. [data.md](data.md) lists every table's columns.

## Forecasting PM2.5

A station measures PM2.5, the mass of particles under 2.5 µm across in a cubic metre of air. The project predicts the station's mean PM2.5 for each of the next seven days. The only inputs are the weather forecast and the calendar, as `airq/core/world.py` generates them.

- **Lead time** is how many days before a day the forecast was issued. A forecast one day ahead has lead 1, and its error is smaller than a forecast seven days ahead. Training reads lead 1. Inference reads lead N for the day N days after its as-of date.
- **As-of date** is the day a forecast is made from. By default it is the last day that has measured features. With the data ending on its fixed date and a lag of 2, that is two days before the end. Inference fails with an error when the features of the requested date are missing, and never predicts from missing values.
- **Baseline** is the forecast that needs no model: tomorrow equals today. Here it is `pm2_5_lag1`, the previous day's mean. A model that cannot beat it has learned nothing.
- **Noise floor** is the error no model can beat, because the simulation adds randomness that nothing predicts. `world.noise_floor_mae()` gives it, so every result can be read against the best possible one.
- **Hindcast** scores forecasts that were stored earlier against the measurements that arrived later. `python -m airq.inference.infer --hindcast` does it, and the Monitoring tab shows it.

## One world, many runs

Every value in `world.py` is a function of the seed and the day's place in the run, its distance from the end date, never of when the run started. A load that runs later regenerates the values an earlier load wrote, so the daily run upserts on each table's key and a rerun changes nothing. desflow supplies the clock, the hourly publishing, the row validation and the Iceberg sink. `load --reset` chooses the end date, the last day of data, and stores it as a table property beside the seed and the first hour; every later step reads it back. The end date is the most recent Tuesday before the day of the reset, so the weekend flag falls on the same days of the run, and two runs a week apart give the same figures. `AIRQ_END_DATE` sets another day, or `yesterday` to follow the clock. The project's "today" is the day after the end date. `load --lag N` stops N days before the end date, which leaves days for the daily pipeline to add.

## A feature store keeps training and inference on the same numbers

Feast is a registry of features and a way to read them as of a point in time.

- An **entity** is what a row is about. Here it is the station and the lead.
- A **feature view** says which columns of a table are features and for how long a value stays valid (`ttl`). `weather_v1` reads `daily_weather` with a 12-hour `ttl`.
- A **point-in-time join** gives each training row the feature values that were true at its timestamp, and no later ones.
- A **transformation** turns data into a feature, and there are three kinds, by where it runs:
  - A **model-independent transformation (MIT)** runs in the feature pipeline, and its stored output serves any model. The pipeline turns each day's 24 hourly forecasts into `temperature_2m_mean`, `wind_speed_10m_mean` and `wet_hours` (`airq/feature/simulation.py`).
  - A **model-dependent transformation (MDT)** is fitted on one model's training data, then applied in both training and inference. The project has none, because XGBoost splits on raw values. A linear model would need one: scaling `temperature_2m_mean` by the training set's mean and standard deviation.
  - An **on-demand transformation (ODT)** runs each time a feature is asked for. Here it is the on-demand view `calendar_v2`, which computes `is_weekend` from the day, because inference needs it for days that have no stored row yet.

`feast plan` prints the registry diff before `apply` changes anything. For v2 it lists `calendar_v2` as added and `weather_v1` as unchanged, which shows that v1 keeps working. Feast's Iceberg source takes no snapshot, so training records the Iceberg snapshot ids before and after it reads, tags those snapshots so expiry keeps them, and logs them to MLflow. The code is in `airq/stores/feature_store.py` and `airq/training/dataset.py`.

Feast applies without checking its source against the catalog (`skip_source_validation=True`). The check calls the catalog at the address stored in the source, and the source stores none, so the check would fail. With no address in the source, one registry serves both your machine and Airflow's container, which reach the catalog at different addresses, and PyIceberg takes the address from the environment of whichever process reads the table.

## Four pipelines, each started by an asset

An Airflow asset is a named event. A pipeline that updates an asset starts every pipeline scheduled on it, so no pipeline calls another.

| Pipeline | Starts on | Updates | What it does |
|---|---|---|---|
| `airq_features` | daily at 00:00 UTC, or by hand | `airq_daily_features` | Simulates the days and writes the four feature tables |
| `airq_training` | by hand | `airq_models` | Trains one model version and gives it an alias |
| `airq_inference` | `airq_daily_features` or `airq_models` | `airq_forecasts`, after a model change | Forecasts the next seven days with every served model |
| `airq_assistant_eval` | `airq_forecasts` | | Evaluates the assistant's production prompt, and skips until the prompt and the evaluation dataset exist |

Inference runs after each new day of data and after each model change, not on a clock. After a model change it also forecasts as of the day before each date in the evaluation dataset, so the evaluation always finds forecasts from the current champion. `promote` posts the `airq_models` event through Airflow's API, because an alias moved in MLflow's UI starts nothing.

## Champion and challenger

Two model versions are served at once. The **champion** is the one the assistant quotes. The **challenger** is the one being compared with it. Inference predicts with both and stores both in `predictions`, so the Monitoring tab can score them on the same days. `promote` swaps the aliases.

## Which inputs matter

Should the model use past PM2.5 readings as an input? `python -m airq.training.sweep` answers it from the data. It adds one input at a time to the weather features, trains on the first 80% of the days, and scores the last 20%. It keeps an input only when the MAE falls by at least 5% (`_MIN_GAIN` in `airq/training/sweep.py`), and it stops keeping inputs at the first one that does not. One run after the README's steps up to version 2 (730 days, seed 42) printed:

```text
      inputs   mae  kept
     weather 3.072  True
+ is_weekend 1.233  True
+ pm2_5_lag1 1.229 False
+ pm2_5_lag2 1.153 False
+ pm2_5_lag3 1.190 False
```

- **The weekend flag** cuts the error by more than half. The simulation adds 3 µg/m³ on weekdays and removes 3 at weekends, and the weather cannot show that.
- **Yesterday's PM2.5** (`pm2_5_lag1`) lowers the error by less than 1%, so the sweep stops there. Version 2 is the weather and the weekend flag.
- **The older readings** are each scored on their own beside the weather and the weekend flag, to show what they would add, and none is kept. The reading from 2 days before scores about 6% lower. Each day's PM2.5 comes from that day's weather and weekday plus random noise, and nothing carries over from the day before (`pm25_hours` in `airq/core/world.py`). A gain from a past reading therefore has no cause in the data, and it comes from which 146 days the test happens to hold.

The second part answers a narrower question. A forecast N days ahead can use, at best, the reading from N days before its day, because the newest measured day is the as-of date. The sweep scores each lead with and without that reading:

```text
 lead_days  without_lag  with_lag
         1        1.209     1.221
         2        1.315     1.302
         3        1.451     1.401
         4        1.574     1.501
         5        1.607     1.554
         6        1.945     1.831
         7        1.890     1.798
```

The reading lowers the error by at most 0.11, at 6 days ahead, and raises it a little at 1 day ahead. Leaving past readings out keeps one model for every lead, and a missing or late reading cannot stop a forecast. The error is lowest one day ahead and higher further ahead, because the weather forecast's error grows with the lead. No model can get below 0.86, the error that the simulation's random noise leaves (`world.noise_floor_mae()`).

The sweep is also a run named `feature-sweep` in MLflow's experiment `airq-pm25`, with a chart of both parts.

## A language model with tools

The assistant is a language model that answers by calling four functions, `get_forecast`, `compare_forecast`, `get_observed` and `get_model_error`, and putting what they return into a sentence. The functions read the tables and do the arithmetic, so a wrong answer is fixed in a function or in the prompt, not by a larger model. They take days as the user wrote them (`tomorrow`, `next Saturday`) and read today's date from the agent's dependency, which lets an evaluation record fix the date. The code is in `airq/app/assistant.py`.

- The model runs on Ollama on your machine. `AIRQ_MODEL` and `AIRQ_JUDGE_MODEL` are Pydantic AI model names, so a larger local model or a hosted one is a change to one setting, and the project turns the judge's name into MLflow's form itself. Nothing calls an external service unless you set it.
- The system prompt is a registered prompt. The app loads the version that the alias `production` points at, so moving the alias changes the prompt with no code change.
- Every answer is a trace in MLflow: the model calls and the tool calls. The same trace goes to Tempo, which `telemetry` runs, over OpenTelemetry.

## Evaluation

An evaluation runs the assistant over a dataset of questions and scores each answer. The diagram shows the path a prompt takes to production: the only way to the alias `production` is through the gate, and users' feedback flows back into the dataset.

![A candidate prompt is evaluated, and only an improved one moves the alias production](../images/assistant-loop.png)

- The **dataset** holds the question, the date it is asked on and the tool a correct answer uses. It does not hold the expected value. The scorer reads that from the tables when it scores, so the dataset stays right when the champion changes.
- A **code scorer** compares the numbers in the answer with the expected ones, checks the dates it writes against the days asked about, and checks the tool span of the trace.
- A **judge** is a language model that scores what code cannot, here whether the answer names the day with each value. It is built with MLflow's `make_judge` and runs in `mlflow.genai.evaluate` with the code scorers, so each verdict is stored on the answer's trace. Its prompt states the rule, then gives the train answers of `judge_labels.json` as examples. It runs on `qwen3.5:9b-q4_K_M` with thinking off, which holds about 5 GB beside the assistant. The code is `judge` in `airq/app/judge.py`.
- A **judge check** compares the judge's verdicts with labelled answers, made by construction or taken from the assistant's traces, before its score is trusted (`airq/app/judge_check.py`). It reports the true positive rate (the share of pass answers the judge passes) and the true negative rate (the share of fail answers it fails), not accuracy, because a judge that passes every answer has an accuracy of 0.5 on a balanced set, but a true negative rate of 0. On the test answers, which the prompt work never used and which use sentence forms the train and dev answers do not, the rates are 0.964 and 1.0, above the 0.80 a check needs before it may decide anything. [Judge](judge.md) explains the labels, the split and each version of the prompt.
- A **corrected pass rate** removes the judge's known errors from its pass rate. With the true positive rate TPR and the true negative rate TNR from test, the corrected rate is (raw + TNR − 1) ÷ (TPR + TNR − 1), the Rogan-Gladen formula. `judgy` computes it and resamples the test verdicts for a 95% interval, and `run` and `report` print it.
- The **gate** compares two evaluation runs question by question and refuses a version that did not improve. `assert_improved` runs McNemar's test on the pairs of answers one version got right and the other got wrong, and needs p below 0.05. With too few questions the gate cannot accept even a better version, so the dataset has 56 questions, 7 on each of 8 dates, of 6 kinds. The gate is on `value_correct` only. `tool_called` has too few differing pairs for any version to pass: in the README's gate output it has 5 pairs all one way, and p is 0.062, not below 0.05, so gating on it would block every version. The judge passes its check, but the gate asks every gated scorer to improve, and the judge already passes every answer of version 1 (1.000 in the README's gate output), so gating on it would block version 2. The margin on `value_correct` is also small: with 5 differing pairs all one way p is 0.0625 and the gate fails, so a better prompt needs to change at least 6 answers.

A thumbs-down in the app is feedback on the answer's trace. `python -m airq.app.feedback merge` adds the rejected questions to the dataset. Each gets its kind, tool and days from the words of the question, and its expected value is read from the tables when it is scored, like every other record. A question the tables cannot answer, such as one that names no day, becomes an `unanswerable` record, and a correct answer declines to give a value.

## Where the versions are recorded

| What | Where |
|---|---|
| Model version and its alias | MLflow registry, `airq-pm25` |
| Feature set of a model version | The model version's `feature_set` tag |
| Iceberg snapshots a training run read | The run's parameters, and tags on the snapshots |
| Model version of a prediction | `predictions.model_version` |
| Prompt version | MLflow prompt registry, `airq-assistant`, with the alias `production` |
| Forecast versions an answer explains | Tags on the trace and on the logged model of the app version |
| Forecast versions an evaluation ran against | Tags on the evaluation run |

## Choices of this implementation

- The assistant's second app version is a text prompt with rules, not a typed output. The model that runs by default, `qwen3:4b-instruct`, did not return a typed answer reliably: through Pydantic AI's default output tool most runs ended with "Exceeded maximum output retries", and the other output modes made it generate until a token limit. The rules come from the questions version 1 got wrong.
- `get_forecast` ends a multi-day answer with the lowest and the highest day, because a small model picks the extreme of several values unreliably. The tool does the comparison.
- A separate `predictions` table holds what inference stored, so the feature tables stay what the simulation wrote.
- Traces get their tags after they end, through the MLflow client, because with the OpenTelemetry export on, `mlflow.update_current_trace` finds no active trace. The session id is the exception: it is set while the trace is active.
- odctl's Airflow image has everything the DAGs import, including desflow, dateparser and Pydantic AI, so the container installs nothing at start.
- The session id of an answer is written as trace metadata (`mlflow.trace.session`) with `mlflow.tracing.context`, which is where MLflow's session features read it.
