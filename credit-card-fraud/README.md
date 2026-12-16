# Credit card fraud detection

A bank cannot read every card transaction, so it checks the few cards most likely to be compromised each day, blocks the ones that are, and learns from what the checkers find days or weeks later. This project builds that system on your own machine: a simulated card network of 400 cards, rules that block and score each purchase, a model trained on streaming features, investigators who check 10 cards a day, a weekly retrain that is tried in shadow before it is promoted, and monitoring that notices a new fraud pattern. At the end you will have replayed ten simulated weeks through it, and seen the model's precision fall when the fraud changes in week 6 and recover once it is retrained.

Built with [odctl](https://github.com/jaehyeon-kim/odctl) and [desflow](https://github.com/jaehyeon-kim/desflow), two tools by the author of this project. The model and the streaming features follow the fraud example in Jim Dowling's *Building Machine Learning Systems with a Feature Store* (O'Reilly, 2025). The layers of control, the fraud scenarios and the measures follow the [Fraud Detection Handbook](https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook) (Le Borgne, Siblini, Lebichot and Bontempi).

## Architecture

```mermaid
flowchart LR
    sim[desflow simulation] -->|transactions| kafka[(Kafka topic)]
    sim -->|cards, merchants, disputes| ice[(Iceberg tables)]
    kafka --> flink[Flink job: rolling windows]
    flink -->|every transaction| ice
    flink -->|push| feast[Feast online store]
    ice --> feast
    client[scoring client: blocking rules] --> model[model server in MLflow]
    ice --> client
    feast --> model
    model --> scores[(scores)]
    scores --> alerts[daily alerts: top 10 cards]
    alerts --> inv[investigators' outcomes]
    inv --> train[weekly retrain and gate]
    ice --> train
    train --> model
    scores --> drift[Evidently drift reports]
```

The simulation sends each transaction to Kafka. A Flink job turns the stream into rolling sums and counts for each card and writes them to Iceberg and to Feast. A scoring client reads each day's transactions from the Iceberg table the job fills, declines those of blocked cards, then asks the model server for a score and logs it. Each day the 10 cards with the highest risk are checked. What the investigators find, and what cardholders dispute later, becomes the labels of the next weekly retrain. Airflow runs the weekly retrain. The daily jobs are Airflow DAGs too, and the replay calls their functions in its own process.

What you will do:

1. [Start the services](#quick-start), then [load the simulated data](#load-the-simulated-data) and [start the feature job](#start-the-feature-job).
2. [Replay the first four weeks](#replay-the-first-four-weeks), which the rules score alone, and [start the model server](#start-the-model-server) once the first model exists.
3. [Replay the last six weeks](#replay-the-last-six-weeks), in which the model scores, is retrained every week, and meets a new fraud pattern on day 35.
4. [Check what the system did](#check-what-the-system-did) against what the simulation put in.

[Concepts](docs/concepts.md) explains the ideas and the design choices, and [Data](docs/data.md) lists every table.

The whole run takes about 37 minutes, not counting the first download of the images. Each command that runs for more than a minute or two says how long it takes.

## Quick start

You need Docker with about 8 GB of memory for the services, [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv venv --python 3.12 .venv          # create .venv
source .venv/bin/activate            # activate it, in each new shell
uv pip install -r requirements.txt   # the project's packages and the odctl command
odctl up kafka-lite flink-lite catalog feast mlflow airflow evidently telemetry
```

`odctl up` starts the services in Docker, each profile with the profiles it depends on. The first start downloads the images and takes several minutes. Later starts take about a minute. When it works it ends with `All requested profiles successfully started!`.

Log in with user / password. Open Airflow at [http://127.0.0.1:8085](http://127.0.0.1:8085), MLflow at [http://127.0.0.1:5004](http://127.0.0.1:5004), the Feast UI at [http://127.0.0.1:8890](http://127.0.0.1:8890), Flink at [http://127.0.0.1:8082](http://127.0.0.1:8082), Evidently at [http://127.0.0.1:8089](http://127.0.0.1:8089) and Grafana at [http://127.0.0.1:3004](http://127.0.0.1:3004). The simulated days start on 1 December 2026, in UTC.

## ML side: rules, model and monitoring

### Load the simulated data

Feast needs the feature definitions before anything is pushed to it. Register them, then load the data:

```bash
python -m ccfraud.stores.feature_store apply
python -m ccfraud.feature.load --reset
```

`load --reset` runs the desflow simulation for 70 days, with seed 42, and takes about 17 seconds. It sends 122,620 transactions to the Kafka topic `ccfraud.transactions` and writes the banks, cards, merchants, disputes and the simulation's ground truth to Iceberg tables. Ground truth says which transactions were fraud. Only the evaluation and the stand-in investigators read it; the `ccfraud_investigate` DAG reads it as the call to the cardholder. Training never does, because a real system never knows it.

### Start the feature job

```bash
python -m ccfraud.jobs.submit
```

This submits one Flink SQL job, which reads the topic and computes, for each card, the sum and count of its amounts over 10 minutes, 1 hour, 1 day and 7 days, and the distance and time since the card's last purchase. It writes every transaction to the Iceberg table `transactions`, the windows to `card_windows`, and the same windows to Feast's online store. The job needs about 8 minutes to read the whole topic. The replay waits for it, so you can look at the job in [Flink](http://127.0.0.1:8082) meanwhile.

### Give Airflow the DAGs

```bash
python -m ccfraud.stores.s3 upload-dags
```

This copies the five `ccfraud_` DAGs and the `ccfraud` package to the bucket that Airflow reads its DAGs from, and prints how many files it uploaded. Airflow lists them within a minute, at [Airflow](http://127.0.0.1:8085).

### Replay the first four weeks

The first model is trained at day 28, so for days 0 to 27 the blocking and scoring rules alone decide, and the investigators build the feedback the first model learns from. Replay those days:

```bash
python -m ccfraud.replay --first-day 0 --last-day 27 --reset
```

If the feature job is still reading, the replay waits for it and says so, up to 20 minutes. The command takes about 12 minutes in all, about 8 of them waiting for the feature job. Once it starts, the 28 days take about 2 minutes, and the first retrain, for day 28, runs after day 27. The replay runs each day in the order a real day runs: the merchant risk from the feedback that has arrived, the scoring of the day's transactions from 4 threads, the day's alerts, the investigators' outcomes and the drift report. It calls the same functions as the Airflow DAGs, so there is one path. On day 28 and every seventh day after it, the first day of each simulated week, it runs the `ccfraud_retrain` DAG in [Airflow](http://127.0.0.1:8085) instead.

It ends with `retrain of day 28 settled the last shadow week`, which is the first model being trained, and `replay took` with the minutes. Open [MLflow](http://127.0.0.1:5004) to see the registered model `ccfraud` with its first version, trained on weeks 1 to 3 with week 4 left out as the delay block, and its model card.

### Start the model server

The model server holds the model it started on. A signature that is fixed when the server starts says which inputs it accepts, so it must start again once the first model exists:

```bash
MODEL_URI=models:/ccfraud@champion odctl recreate mlflow
```

This recreates the model server with the champion's address, which `MODEL_URI` sets for this command only. It takes about 23 seconds.

### Replay the last six weeks

```bash
python -m ccfraud.replay --first-day 28 --last-day 69
```

This takes about 20 minutes, most of it the retrains of days 28, 35, 42, 49, 56 and 63 and the final retrain after day 69 that settles the last shadow week, each about 1 to 4 minutes. The model now scores every transaction that the blocking rules let through, and the week's challenger scores beside it. The replay prints `replay took` with the minutes it needed.

What the weeks do, in the simulation's settings:

- **Weeks 1 to 4 (days 0 to 27):** rules only.
- **Week 5 (days 28 to 34):** the first model scores.
- **Week 6 onwards (day 35):** copied-card fraud falls to a third of its rate, and compromised credentials start, where a third of an attacked card's online purchases are fraud at about twice the usual amount.
- **Weeks 9 and 10 (days 56 to 69):** models trained on days after the change score.
- **Every seventh day from day 28:** a retrain. Its model is the challenger for the week, and the next retrain's shadow test promotes it or not.

### Check what the system did

Each module prints its checks and exits with status 1 if one fails. The first reads the simulation's tables:

```bash
python -m ccfraud.feature.shows
python -m ccfraud.feature.verify
```

`feature.shows` compares the simulation's output with its settings: the change day, the dispute delay, the late transactions, that each fraud pattern appears at its rate, and that no compromised-credentials fraud happens before day 35. `feature.verify` takes about 14 seconds. It shows that the online features equal the ones DuckDB computes from `transactions`, that no push to Feast was lost or duplicated, and the latency of the request-time path and of Feast's server. The model server reads these features from Feast's server, so they are what it scored on.

To see the gate stop a bad model, train one on shuffled labels for the cutoff of day 49. It takes about 41 seconds, and the gate marks it failed, so it never becomes `champion`. Then check the training:

```bash
python -m ccfraud.training.train --cutoff-day 49 --worse
python -m ccfraud.training.shows
```

`training.shows` takes seconds. It shows that no feedback that arrived after a retrain's cutoff is in its training set, that an unseen merchant category is encoded as infrequent, the scores with and without the features that mutual information dropped, the prequential estimate next to the score on the following block, the champion's Brier score before and after calibration, and that a model trained on shuffled labels fails the gate.

```bash
python -m ccfraud.serving.shows
```

This takes seconds. It shows that a request with no `card_id` is refused, that rescoring a transaction's logged features gives its logged score, how many transactions each blocking rule declined, the share of alerts the rules raised alone, the model alone and both, p95 latency from Grafana, and each shadow test: the challenger's card precision at 10 (CP@k, the share of the day's top 10 cards that were compromised) and average precision, against the champion's, at the cutoff and a week later.

```bash
python -m ccfraud.monitoring.shows
```

This reports each day at the end of the day and one delay period later, so it takes about 75 seconds. It prints, by week, the card precision at 10, the average precision and the recall from the feedback and from the ground truth, and the days on which drift was flagged. It checks that no day before day 35 is flagged and that the champion's CP@k by ground truth falls by at least 0.1 in the week after the change, and that it is higher in weeks 9 and 10 than in that week. The new pattern is too small a share of a day's transactions for a daily drift test, so the fall in card precision is what shows it ([Concepts](docs/concepts.md), Drift).

The week-5 and later numbers are the point. In one run with seed 42, the card precision at 10 by ground truth was 0.529 in week 5 (model v1 scoring), 0.171 in week 6 after the change, and 0.314, 0.514, 0.386 and 0.800 in weeks 7 to 10. Recall from the feedback is higher than recall from the ground truth, because the feedback lacks the frauds that nobody checked.

## Going further

- Check the features at the edges of their rules, such as two purchases exactly 10 minutes apart or a late transaction. `python -m ccfraud.feature.trace` runs the Flink job on crafted cards and takes about 35 seconds. `python -m ccfraud.feature.point_in_time` shows that a point-in-time read returns no value from after the transaction.
- Run a day of each DAG by hand in [Airflow](http://127.0.0.1:8085): `ccfraud_features`, `ccfraud_alerts`, `ccfraud_investigate`, `ccfraud_drift` and `ccfraud_retrain`. The replay already ran each one once for the last day.
- Train a model by hand: `python -m ccfraud.training.train --cutoff-day 49`. A second run on the same training set registers nothing.

## Troubleshooting

| You see | Cause and fix |
|---|---|
| `the feature job has not read the whole topic yet`, after waiting 20 minutes | The Flink job is not running or has failed. Open [Flink](http://127.0.0.1:8082), then run `python -m ccfraud.jobs.submit` again. |
| The replay of days 28 to 69 stops and says to run `odctl recreate mlflow` with `MODEL_URI` | The model server started before a champion with the current signature existed. Run the command it names, then `python -m ccfraud.replay --first-day 28 --last-day 69` again from the day it names. |

## Tests

The tests need none of the services:

```bash
python -m pytest tests
```

## Tear down

```bash
odctl down --all --volumes          # answer y; --volumes also deletes the data
deactivate
rm -rf .venv
```
