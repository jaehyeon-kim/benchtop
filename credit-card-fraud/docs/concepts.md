# Concepts

The ideas the system is built on, and the choices made in it. Each says where the code uses it. The figures come from one run with seed 42.

## Layers of control

A transaction passes three layers, in the order of the Fraud Detection Handbook (Chapter 2). The first two are rules in `ccfraud/serving/rules.yaml`, and the third is the model.

- **Blocking rules** run in the scoring client, before the model: an amount limit, and a card that an investigator has blocked. The client declines such a transaction and never scores it (`ccfraud/serving/client.py`).
- **Scoring rules** run in the served model, on the features: each has a fixed score, such as a purchase in another continent less than two hours after the last one (`ccfraud/serving/model.py`).
- **The model** is a calibrated XGBoost score. A transaction's risk is the higher of the model score and the rule score.

For the first four weeks there is no model, so only the rules score. The first model is trained at day 28.

## Investigators and feedback

Investigators check up to 10 cards a day (`CARDS_PER_DAY` in `ccfraud/core/config.py`), the cards with the highest risk that day. A card with a risk of 0 is not checked, so the first days, which only the rules score, can have fewer. The system never sees ground truth. It sees feedback:

- An investigator's outcome for a card, for the card's transactions of the last 3 days. A fifth of cardholders cannot be reached, and their cards get no outcome that day.
- A dispute by a cardholder, for most frauds, about 4.5 days after it on average. The simulation disputes 80% of the frauds, whether or not anybody alerted on them. 84% of disputes arrive within a week.
- A transaction with no fraud feedback by the end of the delay period counts as genuine.

So the feedback undercounts fraud: the investigators label only the cards they check. The drift report shows recall from the feedback beside recall from the ground truth, which shows the gap (`ccfraud/monitoring/drift.py`).

A confirmed fraud blocks the card for 3 days (`REISSUE_DAYS`), as an issuer cancels the card and sends a new one. After that, its transactions are scored again as the reissued card. A declined transaction counts as prevented fraud only when `ground_truth` says it was fraud.

## Card precision at k

Average precision measures how well the scores rank transactions. Investigators care about something else: of the k cards they check, how many were compromised. Card precision at k (CP@k) is that share, for each day, averaged. Following the Handbook (Chapter 4), a card that was blocked is removed from the next days, so a model does not get credit for a card the investigators already know about. CP@k is the measure of the gate, the shadow test and the drift report. `ccfraud/core/metrics.py` computes it.

## Weekly blocks and the delay

The training set follows the Handbook's validation (Chapter 5): training weeks, then one delay week whose feedback is still incomplete and which is left out, then the week the model scores. A transaction's label is the feedback known at the training cutoff, never later (`ccfraud/training/blocks.py`, `dataset.py`). Prequential validation moves each fold one block into the past.

## Features

The Flink job computes the book's rolling windows for each transaction and keeps the row under the transaction's `txn_id`, so a served request reads the window as it was at that transaction, not the card's latest row (`ccfraud/jobs/01-features.sql`, `ccfraud/feature_repo/definitions.py`). Late transactions, from offline terminals, never get a row of their own, but every one is in `transactions`.

The merchant's fraud rate over 1, 7 and 30 days comes from the feedback known one delay period earlier. It is how a compromised merchant becomes visible.

The set of features used is chosen by mutual information with the label. A feature below 0.001 is dropped (`ccfraud/training/preprocess.py`). In one run with seed 42, the champion of the last cutoff keeps 28 of 34 features and reaches a CP@k of 0.843 on the gate block.

## Retraining, the gate and the shadow test

Each week from day 28 the `ccfraud_retrain` DAG trains on the newest blocks and registers a version with the alias `challenger`. The gate scores on the gate block, the newest week with feedback before the delay week. A version passes the gate when its average precision and CP@k there are each no more than 0.02 below those of the champion's settings fitted on the same training block. The champion's settings are refitted on that block because the champion's own model was trained on an earlier one. With no champion, a version must reach 0.2 on both.

The challenger scores every transaction for the week beside the champion, which alone acts. The next retrain compares their CP@k on the same days, and promotes the challenger when its CP@k and average precision are each no more than 0.02 below the champion's. One model server does both, with a `model_version` parameter, so a retrain needs no restart.

A retrain whose training set, settings and code are those of an earlier run registers nothing (`ccfraud/training/train.py`, the run key).

## Drift

A new fraud pattern starts on day 35: compromised credentials. The `ccfraud_drift` DAG compares each day's request columns (amount, card present, amount over the card's 7-day mean, night, and distance from the card's last purchase) with the champion's validation block, with Evidently (`ccfraud/monitoring/drift.py`). A day is flagged when at least a quarter of those columns drifted. These columns do not depend on how long the system has run. The window features and the merchant rates grow as the history fills, so they are in the stored report but not in the flag. The score of a day differs from the reference's out-of-fold scores on every day, so it is not in the flag either.

The credentials pattern is about 2% of a day's transactions (19 to 43 of about 1,750 a day, in one run with seed 42), at about twice the usual amount. A daily test on the request columns does not see so small a change, and no day of the 70 was flagged in that run. What the pattern changes is how the features relate to fraud, so the champion's CP@k falls once feedback arrives. The drift report stores that CP@k beside the drift share, from the feedback and from the ground truth, and `python -m ccfraud.monitoring.shows` checks the fall, and the rise from the week after the change day to the last two weeks, which models trained after the change day score.
