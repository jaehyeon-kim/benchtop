# Data

Every table is an Iceberg table in the namespace `ccfraud`. Times are UTC. A `timestamp` column is a simulated time, so it is the time a Feast view reads the row at, except in `investigations`, `blocks` and `drift_days`, where it is the real time of the write. A `_millis` column is epoch milliseconds. A day is the number of days since the start of the simulation, 1 December 2026, from 0 to 69.

## Written by the simulation

`banks`, one row for each bank.

| Column | Type | Description |
|---|---|---|
| `timestamp` | timestamp | When the row was written. |
| `bank_id` | string | The bank. |
| `credit_rating` | bigint | The bank's credit rating. |
| `days_since_bank_cr_changed` | bigint | Days since the rating changed. |

`merchants`, one row for each merchant.

| Column | Type | Description |
|---|---|---|
| `timestamp` | timestamp | When the row was written. |
| `merchant_id` | string | The merchant. |
| `category` | string | The merchant category, such as `Casino`. |
| `name` | string | The merchant's name. A few hold an instruction to a language model, for a later step. |
| `chargeback_rate_day`, `chargeback_rate_week`, `chargeback_rate_month` | double | Share of the merchant's purchases charged back, over a day, a week and a month. |

`cards`, one row for each card.

| Column | Type | Description |
|---|---|---|
| `timestamp` | timestamp | When the row was written. |
| `card_id` | string | The card. |
| `account_id` | string | The account the card belongs to. |
| `bank_id` | string | The issuing bank. |
| `home_lat`, `home_lon` | double | The cardholder's home city, in degrees. |
| `debt_end_prev_month` | double | The account's debt at the end of the previous month. |
| `credit_rating` | bigint | The account's credit rating. |
| `days_since_bank_cr_changed` | bigint | Days since the bank's rating changed. |

`ground_truth`, one row for each transaction. Only the evaluation and the stand-in investigators (the `ccfraud_investigate` DAG, which reads it as the call to the cardholder) read it. Training never does.

| Column | Type | Description |
|---|---|---|
| `timestamp` | timestamp | When the row was written. |
| `txn_id` | string | The transaction. |
| `card_id`, `merchant_id` | string | The card and the merchant. |
| `is_fraud` | bigint | 1 for a fraud, else 0. |
| `fraud_kind` | string | The pattern: `geographic`, `burst`, `merchant` (a compromised merchant), `credentials` (compromised credentials), or `none`. |
| `event_time_millis` | bigint | When the purchase happened. |

`disputes`, one row for each fraud that a cardholder disputed.

| Column | Type | Description |
|---|---|---|
| `timestamp` | timestamp | When the row was written. |
| `txn_id`, `card_id` | string | The transaction and its card. |
| `event_time_millis` | bigint | When the purchase happened. |
| `dispute_time_millis` | bigint | When the cardholder disputed it. |

`scenario_changes`, one row, for the change of the fraud rates on day 35. desflow's sink creates it from the first record, so its columns are desflow's.

## Written by the Flink job

`transactions`, one row for each transaction, late ones too.

| Column | Type | Description |
|---|---|---|
| `txn_id` | string | The transaction. |
| `card_id`, `merchant_id` | string | The card and the merchant. |
| `amount` | double | The amount, in the simulation's currency. |
| `lat`, `lon` | double | Where the purchase was made, in degrees. |
| `card_present` | boolean | True when the card was used in person. |
| `event_time` | timestamp | When the purchase happened. |
| `ingest_time` | timestamp | The simulated time the transaction reached Kafka. A late transaction has an `ingest_time` hours after its `event_time`. The scoring client takes a day's transactions by it. |

`card_windows`, one row for each transaction that was not late.

| Column | Type | Description |
|---|---|---|
| `txn_id`, `card_id` | string | The transaction and its card. |
| `event_time` | timestamp | When the purchase happened. |
| `sum_10m`, `sum_1h`, `sum_1d`, `sum_7d` | double | The card's spending over the window that ends at this transaction. |
| `count_10m`, `count_1h`, `count_1d`, `count_7d` | bigint | The card's number of transactions over the same windows. |
| `time_since_last_trans` | bigint | Seconds since the card's last transaction. |
| `distance_km` | double | Kilometres from the card's last transaction. |

## Written by serving, the DAGs and the replay

`scores`, one row for each transaction the scoring client saw.

| Column | Type | Description |
|---|---|---|
| `timestamp` | timestamp | The simulated time the transaction reached Kafka. |
| `txn_id`, `card_id`, `merchant_id` | string | The transaction, its card and its merchant. |
| `amount` | double | The amount. |
| `card_present` | boolean | True when the card was used in person. |
| `event_time_millis` | bigint | When the purchase happened. |
| `decision` | string | `scored` or `declined`. |
| `features` | string | The features the model read, as JSON. |
| `rules_version` | string | The version of `rules.yaml` that scored it. |
| `rule` | string | The scoring rule that fired, or for a declined transaction the reason: `blocked_card` or the blocking rule. |
| `rule_score` | double | The score of that rule. |
| `champion_version` | string | The model version that acted. |
| `model_score` | double | The calibrated probability from the champion. |
| `risk` | double | The higher of `model_score` and `rule_score`. |
| `driver_1`, `driver_2`, `driver_3` | string | The three features that moved the model score most. |
| `challenger_version` | string | The challenger of the week. |
| `challenger_score`, `challenger_risk` | double | The challenger's score and risk, beside the champion's. |
| `latency_ms` | double | Milliseconds the scoring call took. |

`alerts`, the cards investigators check: one row for each card for each day, up to 10 a day. A day has fewer when fewer than 10 cards have a risk above 0.

| Column | Type | Description |
|---|---|---|
| `timestamp` | timestamp | The end of the alert's day. |
| `day` | bigint | The day. |
| `rank` | bigint | 1 for the highest risk. |
| `card_id` | string | The card. |
| `txn_id` | string | The card's riskiest transaction of the day. |
| `risk`, `model_score`, `rule_score` | double | That transaction's risk and its two scores. |
| `rule` | string | The scoring rule that fired. |
| `champion_version`, `rules_version` | string | The model and rules versions. |
| `driver_1`, `driver_2`, `driver_3` | string | The features that drove the model score. |

`investigations`, one row for each transaction an investigator checked.

| Column | Type | Description |
|---|---|---|
| `timestamp` | timestamp | When the row was written. |
| `txn_id`, `card_id` | string | The transaction and its card. |
| `day` | bigint | The alert's day. |
| `investigated_at_millis` | bigint | When the investigation ended. |
| `outcome` | string | `fraud` or `genuine`. |

`blocks`, one row for each blocked card.

| Column | Type | Description |
|---|---|---|
| `timestamp` | timestamp | When the row was written. |
| `card_id` | string | The card. |
| `day` | bigint | The day of the investigation that confirmed the fraud. |
| `blocked_at_millis` | bigint | When the block started. It lasts 3 days. |

`merchant_risk`, one row for each merchant for each day.

| Column | Type | Description |
|---|---|---|
| `timestamp` | timestamp | The start of the day, and the time the feedback is known as of. |
| `merchant_id` | string | The merchant. |
| `nb_tx_1d`, `nb_tx_7d`, `nb_tx_30d` | bigint | Transactions over 1, 7 and 30 days that end one delay period earlier. |
| `risk_1d`, `risk_7d`, `risk_30d` | double | The share of those that feedback says were fraud. |

`drift_days`, one row for each day reported, and each `as_of` time.

| Column | Type | Description |
|---|---|---|
| `timestamp` | timestamp | When the row was written. |
| `day` | bigint | The day reported. |
| `as_of_millis` | bigint | The time whose feedback the quality measures use. |
| `champion_version` | string | The model that scored the day. |
| `rows` | bigint | The day's scored transactions. |
| `drifted_share` | double | The share of the stable columns that drifted. |
| `drift_flagged` | boolean | True when `drifted_share` reached 0.25. |
| `cp_at_k_feedback`, `ap_feedback` | double | Card precision at 10 and average precision from the feedback known at `as_of`. |
| `cp_at_k_truth`, `ap_truth` | double | The same from `ground_truth`. |
| `recall_feedback`, `recall_truth` | double | The share of the day's fraud cards among the 10 alerted, from each source. |
| `drift_report` | string | The id of the day's report in Evidently. |
