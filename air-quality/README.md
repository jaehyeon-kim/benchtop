# Air Quality Forecasting

Will the air be clean enough tomorrow for a run outside? A station in Sydney measures PM2.5, the mass of the smallest airborne particles in a cubic metre of air, and this project forecasts its daily level for the next seven days. You build the whole system on your own machine: pipelines that load the data, train two model versions and score them, and an assistant you can ask about the forecast, which is tested before every change reaches its users. The data is simulated, so your numbers match the ones below.

Built with [odctl](https://github.com/jaehyeon-kim/odctl) and [desflow](https://github.com/jaehyeon-kim/desflow), two tools by the author of this project. The batch forecasting design follows the air quality example in Jim Dowling's *Building Machine Learning Systems with a Feature Store* (O’Reilly, 2026).

## Architecture

![Three pipelines run from the terminal around the feature store, which holds Iceberg tables and Feast, and the model registry in MLflow; the assistant app uses Ollama on the host and an MLflow loop of prompts, traces and evaluation; Airflow runs the same pipelines later](images/architecture.png)

Three pipelines do the ML work: the feature pipeline loads the data, the training pipeline trains a model, and the inference pipeline forecasts. Each is a command you run from the terminal, and they share only the feature store and the model registry, never calling each other. The assistant is a separate app that reads the forecasts, runs its language model in Ollama on your machine, and keeps its prompts, traces and evaluations in MLflow. At the end, Airflow, a scheduler for data pipelines, runs the same pipelines on a schedule, as the bottom of the diagram shows, and evaluates the assistant after every model change. [The legend](images/_legend.png) explains the colours.

What you will do:

1. [Load two years of data](#load-two-years-of-data) and [register the weather features](#register-the-weather-features).
2. [Train version 1](#train-version-1), [score its forecasts](#forecast-and-score), and [load a new day](#load-a-day-and-forecast-again).
3. [Train version 2](#add-a-weekend-feature-and-train-version-2) with one more input, and [promote it](#promote-version-2).
4. [Ask the assistant](#ask-the-assistant), [evaluate it](#evaluate-prompt-version-1), and [let only a better prompt through](#gate-prompt-version-2).
5. [Turn a thumbs down into a test](#turn-a-thumbs-down-into-a-test).
6. [Run the pipelines in Airflow](#run-the-pipelines-in-airflow), which also evaluates the assistant after every model change.

To start again at any point, [Clean up](#clean-up) removes everything the project created and keeps the services running.

[Concepts](docs/concepts.md) explains the ideas and the design choices, [Data](docs/data.md) lists every table, and [Judge](docs/judge.md) says how the evaluation's judge was checked.

## Quick start

From an empty stack to the last step, this README takes about 19 minutes after `odctl up`: the ML side about 2 minutes, the AI side about 9 and the Airflow section about 8, not counting the first download of the images or of the models. Each command that runs for more than a minute says how long it takes.

You need Docker with about 9 GB of memory for the services, [uv](https://docs.astral.sh/uv/) and Python 3.12. The services took 7.7 GiB at the peak of the run here until the Airflow section, and 8.7 GiB in it. The assistant later needs [Ollama](https://ollama.com) and about 9 GB more, as its model and the judge hold 3.9 and 5.0 GB when loaded together (`tests/ollama_memory.json` keeps the reading). Run every command from this folder.

```bash
uv venv --python 3.12 .venv          # create .venv
source .venv/bin/activate            # activate it, in each new shell
uv pip install -r requirements.txt   # the project's packages and the odctl command
odctl up catalog feast mlflow airflow trino telemetry   # start the services
docker stop feast-serve feast-vector feast-registry mlflow-serve
```

`odctl up` starts the services in Docker with [odctl](https://github.com/jaehyeon-kim/odctl), each profile with the profiles it depends on. Airflow's image already has the packages the pipelines need. Grafana shows dashboards and alerts for the services. The first start downloads the images and takes several minutes. Later starts take about a minute. It ends with `All requested profiles successfully started!`. `docker stop` then stops four containers that the profiles start and this project never uses: Feast's feature server, its vector search server and its registry server, and MLflow's model server. They held 1.0 GiB here.

Log in with user / password. Open Airflow at [http://127.0.0.1:8085](http://127.0.0.1:8085), MLflow at [http://127.0.0.1:5004](http://127.0.0.1:5004), the Feast UI at [http://127.0.0.1:8890/p/airq](http://127.0.0.1:8890/p/airq) and Grafana at [http://127.0.0.1:3004](http://127.0.0.1:3004). Dates in the data are UTC, and Airflow's pages show your own time zone.

## ML side: forecasts and models

### Load two years of data

A model learns from history, so the first job is two years of it. The feature pipeline simulates the station with desflow, a Python simulation library, and writes four tables in Iceberg, a table format on object storage. Load 730 days:

```bash
python -m airq.feature.load --reset --n-days 730 --lag 2 --seed 42
```

`--reset` creates the tables, and `--seed` fixes the simulation. It also chooses the end date, the last day of data: the most recent Tuesday before today. It stores the end date with the data, and every later step reads it back. `--lag 2` stops the load 2 days before the end date, which leaves two days to load later. Every value and figure below is the same on whatever day you run it, because each day's values depend on its distance from the end date. Only the calendar dates differ.

It prints the rows written to each table:

```text
{'observations': 17520, 'weather_forecasts': 122640, 'daily_weather': 5110, 'daily_air_quality': 729}
```

That is 24 hourly readings a day, 7 forecasts of each hour, one day's weather for each of the 7 forecasts, and one daily PM2.5 per day. The daily table has 729 rows, not 730, because each row holds the day before's PM2.5 too, and the first day has no day before it.

### Look at the data with Trino

Before training on the tables, look at what they hold. Trino is a SQL query engine, and it reads the same Iceberg tables. Open its shell with:

```bash
docker exec -it trino trino --catalog iceberg --schema airq
```

`SHOW TABLES;` and `DESCRIBE observations;` show what is there. Run `exit` or `quit` to leave the shell.

<details>
<summary>Example queries on the loaded tables</summary>

The span of the load. The last hour is 23:00 two days before the end date:

```sql
SELECT count(*) AS hours, min(ts) AS first_hour, max(ts) AS last_hour
FROM observations;
```

Seven forecasts for noon on the last day, each made a different number of days ahead:

```sql
SELECT lead_days, ts, temperature_2m, wind_speed_10m, precipitation
FROM weather_forecasts
WHERE ts = (SELECT date_trunc('day', max(ts)) + INTERVAL '12' HOUR FROM observations)
ORDER BY lead_days;
```

The weekday effect, which weather cannot explain. Weekend hours average 10.9 µg/m³, and weekday hours 17.2:

```sql
SELECT day_of_week(ts) >= 6 AS weekend, round(avg(pm2_5), 1) AS pm2_5
FROM observations
GROUP BY 1;
```

The last day's daily weather at every lead, each averaged from a forecast made on a different day:

```sql
SELECT lead_days, day, temperature_2m_mean, wind_speed_10m_mean, wet_hours
FROM daily_weather
WHERE day = (SELECT max(day) FROM daily_air_quality)
ORDER BY lead_days;
```

The last week of the target, with the weekend flag and the previous day's mean:

```sql
SELECT day, pm2_5, is_weekend, pm2_5_lag1
FROM daily_air_quality
ORDER BY day DESC
LIMIT 7;
```

</details>

### Register the weather features

Training and forecasting must read the same inputs, or a model is scored on numbers it never sees in use. A feature store keeps a model's inputs in one place, so both read the same numbers. This project uses Feast.

A feature view names the columns of a table that a model reads, here `weather_v1`: the day's mean temperature, mean wind speed and hours of rain. An entity is what a row is about, here the station and the lead time, how many days ahead a weather forecast was made. `plan` shows what `apply` would change:

```bash
python -m airq.stores.feature_store plan v1
python -m airq.stores.feature_store apply v1
```

```text
Created project airq
Created entity lead
Created entity station
Created feature view weather_v1
Unchanged:
Deploying infrastructure for weather_v1
```

The list after `Unchanged:` is empty, because the project is new.

The rows training learns from, in the Trino shell: each day's PM2.5 beside the lead-1 weather and the weekend flag:

```sql
SELECT a.day, a.pm2_5, w.temperature_2m_mean, w.wind_speed_10m_mean, w.wet_hours, a.is_weekend
FROM daily_air_quality a
JOIN daily_weather w ON w.day = a.day AND w.lead_days = 1
ORDER BY a.day DESC
LIMIT 7;
```

### Train version 1

How well does the weather alone predict PM2.5? Train a model on the weather features with XGBoost, a library of gradient-boosted decision trees. Training registers it in MLflow, which keeps every run, model and prompt:

```bash
python -m airq.training.train --version v1
```

MLflow prints log lines and warnings above the result, here and in later steps; the outputs below show only the result:

```text
model version 1 is the champion
mae              2.992
rmse             3.670
r2               0.134
baseline_mae     3.680
baseline_rmse    4.818
baseline_r2     -0.493
```

The scores come from the last 20 percent of the days, which the model never saw:

- MAE is the mean absolute error in µg/m³.
- RMSE, the root mean squared error, weighs large errors more.
- R2 is the share of the day-to-day variation the model explains: 1 is perfect, and 0 is no better than always predicting the average.

The baseline is the forecast that needs no model, "tomorrow equals today". Its R2 is below 0, because yesterday's level is a worse guess than the average. Version 1 beats it, but an R2 of 0.134 means it explains little. The champion is the version users get.

### Forecast and score

The test score comes from days held back in training. In use, the model forecasts from each new day of data, and those forecasts are what users read. A forecast starts from an as-of date, the last day with measured data, and covers the seven days after it. Forecast as of the newest day, then as of each of the last 60 days, and score the past forecasts against what was measured. That score is a hindcast:

```bash
python -m airq.inference.infer
python -m airq.inference.infer --days 60
python -m airq.inference.infer --hindcast
```

```text
7 predictions for 1 as-of date(s), model versions [1]
420 predictions for 60 as-of date(s), model versions [1]
 model_version  predictions   mae  rmse
             1          392 2.949 3.649
```

Version 1 is off by about 3 µg/m³, as in its test. Only forecasts for days that have been measured count, so 392 of the 420 are scored.

### Load a day and forecast again

Each day, the feature pipeline adds the day before, and inference forecasts from it. Do that for the two days that `--lag` left out. Without `--reset`, the load continues the same simulation and replaces any day it loads again:

```bash
python -m airq.feature.load --lag 1
python -m airq.inference.infer
python -m airq.feature.load
python -m airq.inference.infer
```

Each load prints one day's rows, and each forecast seven days:

```text
{'observations': 24, 'weather_forecasts': 168, 'daily_weather': 7, 'daily_air_quality': 1}
7 predictions for 1 as-of date(s), model versions [1]
{'observations': 24, 'weather_forecasts': 168, 'daily_weather': 7, 'daily_air_quality': 1}
7 predictions for 1 as-of date(s), model versions [1]
```

The first load stops a day before the end date, and the second at the end date, the last day of data. The forecasts now run to 7 days after it.

### Add a weekend feature and train version 2

Version 1 misses something the weather cannot show: the simulated PM2.5 is higher on weekdays, from traffic. Version 2 adds a weekend flag. The flag comes from an on-demand feature view, `calendar_v2`, which Feast computes from the day each time it is asked, because forecasts need the flag for days that have no stored row. `plan` shows that version 1 keeps working, because `weather_v1` is unchanged:

```bash
python -m airq.stores.feature_store plan v2
python -m airq.stores.feature_store apply v2
```

```text
Created on demand feature view calendar_v2
Unchanged: lead, station, weather_v1
Deploying infrastructure for weather_v1
```

The Feast UI at [http://127.0.0.1:8890/p/airq](http://127.0.0.1:8890/p/airq) lists both views:

![Feast UI listing the feature views of the project airq: weather_v1 with 3 features, and calendar_v2, on demand, with 1](images/feast-ui.png)

Train version 2:

```bash
python -m airq.training.train --version v2
```

```text
model version 2 is the challenger
mae              1.223
rmse             1.448
r2               0.866
baseline_mae     3.742
baseline_rmse    4.890
baseline_r2     -0.525
```

Version 2's MAE is less than half of version 1's. Its baseline differs from version 1's, because two more days are loaded, so its test days end two days later. It is the challenger, the version compared with the champion.

### Promote version 2

Version 2 is better on its test days, but users still get version 1, the champion. Swap the two roles:

```bash
python -m airq.stores.model_registry promote
```

```text
UserWarning: The aliases are swapped, but no inference will run: Airflow did not answer, or no uploaded DAG declares the asset airq_models
{'champion': 2, 'challenger': 1}
```

`promote` also announces the `airq_models` asset, which starts a forecast in Airflow. Airflow has no pipelines yet, so the warning says that nothing ran, and you forecast with the commands below. MLflow's registry page, [http://127.0.0.1:5004/#/models/airq-pm25](http://127.0.0.1:5004/#/models/airq-pm25), shows each version's role and features:

![MLflow's registry page of airq-pm25: version 2 with the alias champion and the features weather_v1 and calendar_v2, version 1 with the alias challenger and weather_v1](images/mlflow-registry.png)

Forecast the last 60 days with both versions, and score them:

```bash
python -m airq.inference.infer --days 60
python -m airq.inference.infer --hindcast
```

```text
840 predictions for 60 as-of date(s), model versions [1, 2]
 model_version  predictions   mae  rmse
             1          392 2.973 3.674
             2          392 1.578 2.065
```

Both are scored on the same forecasts, and version 2's error is half of version 1's. Version 1's figures differ a little from the first hindcast, because the 60 days now end two days later.

### Watch it in the app

The scores so far are figures in a terminal. The app draws them by day, so a version that starts to fail shows at once. Start the app in its own terminal, and open [http://127.0.0.1:8090](http://127.0.0.1:8090):

```bash
python -m airq.app.ui
```

![The Monitoring tab: a table of the two versions, the champion's forecast against the measured PM2.5, the daily error of both versions, and the error by days ahead](images/app-monitoring.png)

The Monitoring tab shows the same scores by day and by days ahead. Leave the app running.

## AI side: the assistant

### Ask the assistant

A table of forecasts answers few of the questions people ask, such as "will the weekend be cleaner?". The assistant answers them in words. It is a small language model that answers by calling four functions over the forecast tables.

The runs here used two local models on [Ollama](https://ollama.com), a server that runs language models on your machine: `qwen3:4b-instruct` is the assistant, set by `AIRQ_MODEL`, and `qwen3.5:9b-q4_K_M` is the judge of the evaluation, set by `AIRQ_JUDGE_MODEL`. To use a cloud model instead, set either variable to the provider and the model, such as `anthropic:claude-sonnet-4-5`, and put the provider's key in its usual variable, such as `ANTHROPIC_API_KEY`. A provider other than OpenAI also needs its Pydantic AI extra, such as `uv pip install 'pydantic-ai-slim[anthropic]==2.79.0'`. The figures below are from the local models.

<details>
<summary>Run the models on your machine with Ollama</summary>

The assistant needs a context of 8192 tokens: the model reads up to that many word pieces at once, the prompt, the question and the functions' replies together. The runs here used Ollama 0.40.21. Always start Ollama with that context set. Without it, Ollama picks a context from your machine's memory: on a Mac with 64 GB it is 262,144 tokens, and `qwen3:4b-instruct` then takes 42.5 GB instead of about 4 GB. `OLLAMA_NUM_PARALLEL=1` makes Ollama answer one request at a time, which the measured times assume. Start Ollama in its own terminal and pull the two models (2.5 GB and 6.6 GB):

```bash
OLLAMA_CONTEXT_LENGTH=8192 OLLAMA_NUM_PARALLEL=1 ollama serve   # in its own terminal
ollama pull qwen3:4b-instruct              # the assistant
ollama pull qwen3.5:9b-q4_K_M              # the judge of the evaluation, later
```

</details>

Check the models. A cloud model needs no check, so only the models on Ollama are checked:

```bash
python -m airq.stores.check_models
```

```text
Ollama answers, with a context of 8192 tokens. Pulled: qwen3:4b-instruct, qwen3.5:9b-q4_K_M
```

The system prompt holds the instructions the model gets before each question, and MLflow's prompt registry keeps its versions. An alias is a name that points at one version, and the app uses the version that the alias `production` points at. Register version 1 and ask one question of each kind:

```bash
python -m airq.app.prompts register
python -m airq.app.assistant 'What is the forecast for tomorrow?'
python -m airq.app.assistant 'What was PM2.5 yesterday?'
python -m airq.app.assistant 'Will Saturday or Sunday have cleaner air?'
python -m airq.app.assistant 'Which model has been more accurate over the last 30 days?'
```

```text
prompt version 1 registered, production points at it
Tomorrow, Thursday 2026-12-17, the forecast PM2.5 is 13.0 micrograms per cubic metre.
Yesterday, PM2.5 was 17.7 micrograms per cubic metre, which exceeds the WHO's 24-hour guideline for PM2.5.
Sunday 2026-12-20 has cleaner air than Saturday 2026-12-19, with a PM2.5 level of 14.0 micrograms per cubic metre compared to 14.6.
The champion (model version 2) has been more accurate over the last 30 days, with a mean absolute error of 1.49, compared to the challenger's 2.88.
```

Each answer is followed by a `trace` line, left out here. All four answers are right, but four answers say little about a prompt. The rest of this section measures the answers over many questions and improves them.

### Read a trace

To fix a wrong answer, you need to see what the model did. Every answer is a trace in MLflow: each model call and function call, tagged with the prompt version and the model versions it explains. Print the newest one's tags:

```bash
python -m airq.app.assistant --tags last
```

```text
{'airq.challenger_version': '1', 'airq.champion_version': '2', 'airq.model': 'ollama:qwen3:4b-instruct', 'airq.prompt_version': '1'}
```

MLflow's traces page, [http://127.0.0.1:5004/#/experiments/2/traces](http://127.0.0.1:5004/#/experiments/2/traces), shows each one:

![MLflow's trace of the forecast question: the agent run, a model call, the get_forecast tool call and a second model call, with the question and the answer](images/mlflow-trace.png)

### Evaluate prompt version 1

Four questions cannot show whether a change to the prompt helps. An evaluation runs the assistant over a set of questions and scores each answer. Build the set, 56 questions on 8 dates, and evaluate version 1. It takes about 3 minutes:

```bash
python -m airq.app.evaluation build
python -m airq.app.evaluation run --prompt 1
```

```text
dataset airq-assistant-questions: 56 records
run 94528431b4934a18a481444c96bd82d5
{'tool_called': 1.0, 'value_correct': 0.893, 'dates_right': 1.0, 'names_day_and_value': 1.0, 'questions': 56, 'latency_seconds': 2.95, 'tokens': 1853}
names_day_and_value is not corrected: the judge has no check on test yet, see judge-check
```

Four scorers mark each answer:

- `value_correct`: the numbers match the tables, and a comparison names the right day.
- `tool_called`: the right function ran.
- `dates_right`: every date the answer writes is a day the question asks about, with its right weekday.
- `names_day_and_value`: a judge, a second language model, checks that each value comes with its day. A judge can misread an answer, so [Check the judge](#check-the-judge) measures how often it does before its score is used.

Version 1 gets 50 of 56 values right, calls the right function for all 56 and writes no wrong date. The latency, in seconds per answer, depends on your machine. The `run` line names the evaluation's run in MLflow, and its id differs on every run. The last line says that the judge's pass rate is not corrected for how often the judge errs, because the judge has not been checked yet; [Check the judge](#check-the-judge) does that.

### Gate prompt version 2

Version 2 adds rules for the questions version 1 got wrong. Register and evaluate it, then run the gate, which moves `production` only when the answers measurably improved:

```bash
python -m airq.app.prompts register-v2
python -m airq.app.evaluation run --prompt 2
python -m airq.app.evaluation gate --candidate 2 --baseline 1
```

```text
prompt version 2 holds the rules
run bc48f5297717462c81f5f803cc65a0ca
{'tool_called': 1.0, 'dates_right': 1.0, 'value_correct': 1.0, 'names_day_and_value': 1.0, 'questions': 56, 'latency_seconds': 4.02, 'tokens': 2203}
names_day_and_value is not corrected: the judge has no check on test yet, see judge-check
             scorer  baseline_mean  candidate_mean  changed  p_value
        dates_right          1.000             1.0        0    1.000
names_day_and_value          1.000             1.0        0    1.000
        tool_called          1.000             1.0        0    1.000
      value_correct          0.893             1.0        6    0.031
gate passed: production now points at prompt version 2
```

`value_correct` rose from 0.893 to 1.0. Six answers changed, all from wrong to right. McNemar's test, which looks only at the answers that changed, gives p = 0.031, below the 0.05 the gate needs. [Concepts](docs/concepts.md#evaluation) explains the test and why the gate looks at `value_correct` alone. Ask the third and fourth questions again:

```text
Sunday 2026-12-20 has cleaner air than Saturday 2026-12-19, with a PM2.5 level of 14.0 micrograms per cubic metre compared to 14.6 micrograms per cubic metre.
The champion (model version 2) has been more accurate over the last 30 days, with a mean absolute error of 1.49, compared to the challenger (model version 1)'s error of 2.88.
```

Both answers are still right. A small model can read "higher" as better and name the dirtier day as the cleaner one, so `compare_forecast` says which day has the cleaner air instead of leaving it to the model. A small model still makes mistakes that 56 questions do not catch, and [Turn a thumbs down into a test](#turn-a-thumbs-down-into-a-test) shows how such an answer becomes a new question in the set. Reading the answers one by one finds what the scores miss: [Error analysis](docs/error-analysis.md) groups the faults found in 117 answers and says what each changed, such as `dates_right` and the WHO guideline in `get_observed`.

Reload the app's page. The Assistant tab now uses version 2, with a thumbs up and a thumbs down on each answer:

![The Assistant tab: the question about the more accurate model and the answer naming the champion, with thumbs up and thumbs down buttons](images/app-assistant.png)

### Check the judge

The judge's score means something only when the judge agrees with known labels. `airq/app/judge_labels.json` holds 138 answers, half that pass and half that fail. Most were written to a known label: each fail answer is a pass answer with one day removed or made vague, such as "later" in place of "Saturday". 19 pass answers are the assistant's own, taken from an evaluation's traces and labelled against the judge's rule by the agent that built this project. No person who knows air quality labelled them. The judge's prompt was improved on part of them, and the other 56, the test answers, measure the judge on answers the prompt work never used. Check the judge on test. It takes about 2 minutes:

```bash
python -m airq.app.evaluation judge-check --split test
```

```text
judge check on test: TPR 0.964 on 28 passes, TNR 1.0 on 28 fails, 2.67 seconds a verdict, memory 5.0 GB, run 27c9071748834cb38da7423e8e461528
{"case": "forecast-12-pass", "label": true, "verdict": false, "answer": "The forecast for tomorrow is 12.5 micrograms per cubic metre of PM2.5.", "rationale": "The answer states a PM2.5 value (12.5) but does not specify which day it corresponds to, as 'tomorrow' in the question is not repeated in the answer."}
```

The true positive rate (TPR) is the share of pass answers the judge passes, and the true negative rate (TNR) is the share of fail answers it fails. A line follows for each answer the judge got wrong, with its reason: here it read the answer's "tomorrow" as the question's. The check is a run in MLflow's experiment `airq-judge`, and the run id differs on every run. Both rates are above 0.90, and so above 0.80, the minimum before a check may decide anything, so the judge's score can be trusted. The gate still decides on `value_correct` alone, as [Concepts](docs/concepts.md#evaluation) explains. [Judge](docs/judge.md) explains how the labels were built and how the prompt was improved.

A raw pass rate from a judge that misses some passes and some fails is off by a known amount. `run` and `report` now print the judge's pass rate corrected for its test rates, with a 95% interval:

```bash
python -m airq.app.evaluation report --prompt 2
```

```text
{'tool_called': 1.0, 'dates_right': 1.0, 'value_correct': 1.0, 'names_day_and_value': 1.0, 'questions': 56, 'latency_seconds': 4.02, 'tokens': 2203}
names_day_and_value corrected for the judge's test rates (TPR 0.964, TNR 1.0): 1.0, 95% interval 1.0 to 1.0, from 1.0 on 56 answers
```

With both test rates at 1.0 the correction changes nothing. A judge that misses some answers gets a corrected rate that differs from the raw one, with a wider interval. When a judge call fails, as a reply cut off at its token limit does, that answer has no verdict: the line then says `55 of 56 answers`, and a second line names the answers with no verdict by their trace ids.

### Turn a thumbs down into a test

Users ask questions the evaluation set does not hold, and a wrong answer to one should become a test. A thumbs down in the app is feedback on the answer's trace. The same from the command line: ask, reject the newest answer, and merge the rejected questions into the evaluation set:

```bash
python -m airq.app.assistant 'Which day in the next 5 days has the cleanest air?'
python -m airq.app.feedback send last --bad
python -m airq.app.feedback merge
```

```text
Thursday 2026-12-17 has the cleanest air with a PM2.5 level of 13.0 micrograms per cubic metre.
sent a thumbs down on tr-ca880897f636e0352b9401bfe492e304
merged 1 rejected question into airq-assistant-questions
```

This answer is right, and the thumbs down only shows the path a wrong one takes. The set now has 57 questions, and the next evaluation includes the rejected one, scored against the tables like the others. The trace id differs on every run.

## Run the pipelines in Airflow

Airflow runs the same pipelines as DAGs, its name for scheduled pipelines, so nobody types the commands each day. Four DAGs replace the commands:

| DAG | Starts | Runs |
|---|---|---|
| `airq_features` | every day at 00:00 UTC, or by hand with `n_days`, `until`, `lag`, `seed` and `reset` | `python -m airq.feature.load` |
| `airq_training` | by hand, with `version` | `python -m airq.training.train` |
| `airq_inference` | after each `airq_features` run and each model change | `python -m airq.inference.infer` |
| `airq_assistant_eval` | after the forecasts that follow a model change | `python -m airq.app.evaluation run` |

A DAG announces an asset, a named event, when it finishes, and the DAGs scheduled on that asset start, so no DAG calls another. Registering the features and promoting a version stay commands. Airflow creates a new DAG paused, so each DAG here sets `is_paused_upon_creation=False` and is on from its upload. Upload the DAGs:

```bash
python -m airq.stores.deploy_dags
```

```text
DAG files uploaded: 42
DAGs listed, with no import errors: airq_assistant_eval, airq_features, airq_inference, airq_training
```

Nothing runs yet. `airq_features` first runs at the next 00:00 UTC and loads the day before it, but never a day after the end date, the last day of data. The step below starts the other DAGs. Run `python -m airq.stores.deploy_dags` again after you change a file in `dags` or `airq`.

`airq_assistant_eval` uses the local Ollama models. odctl passes Airflow only the address of the model server on your machine, so for a cloud model run `python -m airq.stores.airflow set-model` from a shell where `AIRQ_MODEL`, `AIRQ_JUDGE_MODEL` and the provider's key are set. It stores them in the Airflow Variable `airq_model_secret`, whose value Airflow hides, and the DAG reads it before it calls a model. Airflow's image has Pydantic AI with only its OpenAI extra, so another provider's extra is added when the container starts: `_AIRFLOW_PIP_DEPS='pydantic-ai-slim[anthropic]==2.79.0' odctl recreate airflow`. Run `set-model` again from a shell with neither model set to go back to the local models.

### Evaluate after every promotion

A new champion changes the forecasts the assistant quotes, and nothing so far checks the assistant after that. `airq_assistant_eval` evaluates the assistant whenever new forecasts follow a model change, so a promotion that breaks the assistant shows up at once. Promote, which makes version 1 the champion again:

```bash
python -m airq.stores.model_registry promote
```

```text
{'champion': 1, 'challenger': 2}
```

`promote` announces `airq_models`, so `airq_inference` forecasts with the new champion and `airq_assistant_eval` follows. The evaluation takes about 3 and a half minutes and appears among the assistant's runs at [http://127.0.0.1:5004/#/experiments/2/runs](http://127.0.0.1:5004/#/experiments/2/runs). `python -m airq.app.evaluation report --prompt 2` prints its scores: `value_correct` is 1.0 on all 57 questions, the merged one included, with version 1 as the champion. Promote again to make version 2 the champion:

```bash
python -m airq.stores.model_registry promote
```

![Airflow's runs of airq_assistant_eval, both started by an asset and both successful, 3 minutes 30 seconds each](images/airflow-eval-runs.png)

Airflow's assets page, [http://127.0.0.1:8085/assets](http://127.0.0.1:8085/assets), shows each asset's last event:

![Airflow's assets page with airq_daily_features, airq_models and airq_forecasts and the time of their last events](images/airflow-assets.png)

### Run everything in Airflow from an empty stack

To run the ML side in Airflow instead of the terminal, clean up first, then start each run once the one before it has finished, because each reads what the one before it wrote:

```bash
python -m airq.stores.cleanup
python -m airq.stores.deploy_dags
docker exec airflow airflow dags trigger airq_features --conf '{"n_days": 730, "lag": 2, "seed": 42, "reset": true}'
python -m airq.stores.feature_store apply v1
docker exec airflow airflow dags trigger airq_training --conf '{"version": "v1"}'
docker exec airflow airflow dags trigger airq_features --conf '{"n_days": 2}'
python -m airq.stores.feature_store apply v2
docker exec airflow airflow dags trigger airq_training --conf '{"version": "v2"}'
python -m airq.stores.model_registry promote
```

`docker exec airflow airflow dags list-runs <dag>` shows whether a run has finished. `airq_inference` follows each load and each training run by itself. `airq_assistant_eval` skips its runs here, because the clean-up removed the prompt and the evaluation set. The backfill takes about 20 seconds:

![Airflow's list of airq_features runs, a 730-day backfill that took 20.1 seconds and a two-day load that took 2.09 seconds](images/airflow-runs.png)

## Going further

- **Which inputs matter.** `python -m airq.training.sweep` adds one input at a time and keeps it only when the error falls. The weekend flag cuts the error by more than half, and yesterday's PM2.5 lowers it by less than 1%. [Concepts](docs/concepts.md#which-inputs-matter) has its output.
- **Another judge.** To try another judge, set `AIRQ_JUDGE_MODEL` as for the assistant, a local `ollama:<tag>` after `ollama pull <tag>` or a cloud model, and check it again with `judge-check`, first on `--split dev`, then once on `--split test`.
- **Align the judge.** MLflow's `align()` improves a judge from people's labels on its traces. `python -m airq.app.evaluation judge-check --split test --align` takes the traces of the newest check on dev, puts each dev label on its trace as a person's feedback, aligns the judge on them, and checks the aligned judge on test. It needs an embedding model: `ollama pull qwen3-embedding:0.6b`, or another set in `AIRQ_EMBEDDING_MODEL`. `AIRQ_ALIGN_MODEL` sets the model that writes the judge's guidelines, by default `qwen3:4b-instruct` for a local judge and the judge itself for a hosted one. It takes about 4 minutes. Here the aligned judge passed one fail answer, a TNR of 0.952 against the judge's 1.0, so it is not used; [Judge](docs/judge.md#alignment) has the result.
- **Pipeline durations.** Grafana's Airflow dashboard at [http://127.0.0.1:3004/d/odctl-airflow](http://127.0.0.1:3004/d/odctl-airflow) shows the average duration of each pipeline's successful runs in the time range you pick. The panel adds up the increase in Airflow's run counts, so the first run of each pipeline after Airflow starts is not counted, and a pipeline with only that run shows no value.

  ![Grafana's Airflow dashboard over the last hour: airq_features averaged 2.09 seconds and airq_inference 6.53 seconds, and airq_training shows no value](images/grafana-airflow-tasks.png)

- **Traces in Tempo.** Each trace also goes to Tempo, the trace store behind Grafana, over OpenTelemetry, an open standard for sending traces. Open Grafana's Explore page at [http://127.0.0.1:3004/explore](http://127.0.0.1:3004/explore), choose the data source Tempo and the query type Trace ID, and paste the trace id of an answer without the `tr-` that the `trace` line starts with.

  ![Grafana's Explore page showing an airq-assistant trace from Tempo, with the agent run, two model requests and the get_forecast tool call](images/grafana-trace.png)

- **An alert on a failed evaluation.** The clean-up above removed the prompt and the evaluation set, so register them again, stop Ollama, and start the evaluation. The run fails at once, and Grafana's rule "Airflow DAG run failed" fires at its next check, which runs every minute, at [http://127.0.0.1:3004/alerting/list](http://127.0.0.1:3004/alerting/list).

  ```bash
  python -m airq.app.prompts register
  python -m airq.app.evaluation build
  # stop Ollama with Ctrl+C in its terminal, then:
  docker exec airflow airflow dags trigger airq_assistant_eval
  ```

  Start Ollama again as in Ask the assistant.

  ![Grafana's alert rule "Airflow DAG run failed" firing for airq_assistant_eval](images/grafana-alert.png)

Things to try: run Clean up, then follow the ML side again from Load two years of data with another `--seed`, to see whether version 2 still beats version 1; ask the assistant whether a day's level is healthy, and add a function that answers it.

## Glossary

- Alias: a name that points at one version of a model or a prompt.
- As-of date: the last day with measured data, from which a forecast starts.
- Asset: a named Airflow event that starts the pipelines scheduled on it.
- Baseline: the forecast that needs no model, "tomorrow equals today".
- Challenger: the version compared with the champion.
- Champion: the model version users get.
- DAG: an Airflow pipeline.
- Entity: what a row of a feature view is about, here the station and the lead time.
- Evaluation: a run of the assistant over a set of questions, with a score for each answer.
- Feature store: the one place where training and forecasting read a model's inputs.
- Feature view: the columns of a table that a model reads.
- Gate: the check that moves `production` only when answers measurably improved.
- Hindcast: the score of past forecasts against what was measured.
- Judge: a second language model that scores what code cannot.
- Judge check: the judge's verdicts on answers whose label is known, scored as a true positive rate and a true negative rate.
- Lead time: how many days ahead a weather forecast was made.
- MAE, RMSE and R2: the mean absolute error, the root mean squared error, and the share of variation the model explains.
- On-demand feature view: a view that Feast computes each time it is asked.
- PM2.5: the mass of the smallest airborne particles in a cubic metre of air, in µg/m³.
- Trace: the record of each model call and function call behind one answer.

## Troubleshooting

| What you see | Cause and fix |
|---|---|
| `ModuleNotFoundError: No module named 'airq'` | A command was not run from this folder. `cd` here and use `python -m`. |
| `airq.stores.deploy_dags` stops with an import error | A DAG file failed to load in Airflow. Fix the file and run `python -m airq.stores.deploy_dags` again. |
| The Monitoring tab is empty | No forecasts are stored yet. Run `python -m airq.inference.infer --days 60`. |
| The Assistant tab says the prompt is not registered | Run `python -m airq.app.prompts register`, then reload the page. |
| `The model server does not answer at ...` | Ollama is not running. Start it as in [Ask the assistant](#ask-the-assistant). |
| After `promote`, `airq_assistant_eval` did not run | It is paused. Unpause it and promote again: an event for a paused pipeline is not kept. |
| The gate says `assert_improved` failed | The new prompt did not improve `value_correct` with p below 0.05. `production` did not move. |
| An evaluation takes much longer than 3 minutes | Ollama is swapping models in and out of memory. Check `ollama ps`, or evaluate with `--no-judge`, which leaves the gate unchanged. |

## Tests

The tests need none of the services and no Ollama:

```bash
python -m pytest tests
```

```text
96 passed, 2 warnings
```

The two warnings come from MLflow and Ibis, libraries the project uses, about their own deprecated calls. The tests check, for example, that the simulation gives the same values for the same seed and day, that a forecast fails instead of predicting from missing values, that two versions are scored on the same forecasts, that the scorers pass and fail the answers they should, and that the judge check keeps every disagreement and corrects the pass rate, with a scripted judge in place of the model.

## Clean up

`python -m airq.stores.cleanup` removes everything this project has created and keeps the services running, so you can start again from [Load two years of data](#load-two-years-of-data):

- **Airflow:** this project's DAG files, keeping other projects' files in the same bucket, then the DAGs and their runs.
- **MLflow:** the registered model, the prompt, the evaluation dataset, and the runs, traces and files of both experiments. The experiments stay, empty, because MLflow does not let a deleted experiment's name be used again.
- **Feast:** the project's entities and views.
- **Iceberg:** the tables, the namespace and their files, and the namespace `feast`, where Feast writes a training set's rows, when it is empty.

```bash
python -m airq.stores.cleanup
```

Running it twice is safe: a part that is already gone is skipped.

## Tear down

Stop the app with Ctrl+C, then:

```bash
odctl down --all --volumes          # answer y; --volumes also deletes the data
deactivate
rm -rf .venv
```

Ollama and its models stay on your machine.
