-- The tables of the feature job. odctl's Flink keeps table definitions only for one SQL client
-- session, so the job file runs with this file as its init file: `sql-client.sh -i 00-ddl.sql -f ...`.
-- The Kafka, Iceberg and HTTP connectors are already in odctl's Flink image.

CREATE CATALOG ice WITH (
  'type' = 'iceberg',
  'catalog-type' = 'rest',
  'uri' = 'http://catalog:8181',
  'warehouse' = 's3://warehouse',
  's3.endpoint' = 'http://seaweed:8333',
  's3.path-style-access' = 'true',
  's3.access-key-id' = 'user',
  's3.secret-access-key' = 'password'
);
CREATE DATABASE IF NOT EXISTS ice.ccfraud;

-- The transactions topic. Event time is the time the card was used. The watermark follows it by one
-- second, so transactions of one card that share a second are not late. A transaction that an
-- offline terminal sends hours after its event time arrives behind the watermark, and two rules
-- apply to it:
--   * The `LAG` level drops every row at or behind the watermark, so a late transaction gets no row
--     in `card_windows` and no push.
--   * A sum window keeps a row only when its time is after the card's last emitted time in that
--     window, and forgets that time 1.5 window sizes after the card's last row. A late transaction
--     dated after it still enters the sums of the card's later rows (the trace's `LA` card).
-- `ice.ccfraud.transactions` keeps every transaction.
CREATE TEMPORARY TABLE transactions_in (
  txn_id             STRING,
  card_id            STRING,
  merchant_id        STRING,
  amount             DOUBLE,
  lat                DOUBLE,
  lon                DOUBLE,
  card_present       BOOLEAN,
  event_time_millis  BIGINT,
  ingest_time_millis BIGINT,
  event_time AS TO_TIMESTAMP_LTZ(event_time_millis, 3),
  WATERMARK FOR event_time AS event_time - INTERVAL '1' SECOND
) WITH (
  'connector' = 'kafka',
  'topic' = 'ccfraud.transactions',
  'properties.bootstrap.servers' = 'broker-1:19092',
  'scan.startup.mode' = 'earliest-offset',
  -- A watermark after every row, not at an interval: a replay reads hundreds of rows between two
  -- intervals, and a late row among them would not yet be behind the watermark.
  'scan.watermark.emit.strategy' = 'on-event',
  'format' = 'json'
);

-- Every raw transaction, late ones included. Iceberg timestamps have microsecond precision.
CREATE TABLE IF NOT EXISTS ice.ccfraud.transactions (
  txn_id       STRING,
  card_id      STRING,
  merchant_id  STRING,
  amount       DOUBLE,
  lat          DOUBLE,
  lon          DOUBLE,
  card_present BOOLEAN,
  event_time   TIMESTAMP_LTZ(6),
  ingest_time  TIMESTAMP_LTZ(6)
);

-- The features of each transaction that the windows kept.
CREATE TABLE IF NOT EXISTS ice.ccfraud.card_windows (
  txn_id                STRING,
  card_id               STRING,
  event_time            TIMESTAMP_LTZ(6),
  sum_10m               DOUBLE,
  count_10m             BIGINT,
  sum_1h                DOUBLE,
  count_1h              BIGINT,
  sum_1d                DOUBLE,
  count_1d              BIGINT,
  sum_7d                DOUBLE,
  count_7d              BIGINT,
  time_since_last_trans BIGINT,
  distance_km           DOUBLE
);

-- Feast's `/push`. The column names are the fields of the request body, and each field of `df`
-- holds an array. Feast answers 422 without the Content-Type header. The sink does not send a
-- rejected or timed out request again: it logs `Http Sink failed to write` in the TaskManager and
-- adds the row to the writer's `numRecordsSendErrors` metric, which `verify` reads. `single` sends
-- one request for each row, because `/push` takes one JSON object and the default batch mode
-- sends an array.
CREATE TEMPORARY TABLE feast_push (
  push_source_name STRING,
  df ROW<
    txn_id                ARRAY<STRING>,
    event_time            ARRAY<TIMESTAMP_LTZ(3)>,
    sum_10m               ARRAY<DOUBLE>,
    count_10m             ARRAY<BIGINT>,
    sum_1h                ARRAY<DOUBLE>,
    count_1h              ARRAY<BIGINT>,
    sum_1d                ARRAY<DOUBLE>,
    count_1d              ARRAY<BIGINT>,
    sum_7d                ARRAY<DOUBLE>,
    count_7d              ARRAY<BIGINT>,
    time_since_last_trans ARRAY<BIGINT>,
    distance_km           ARRAY<DOUBLE>
  >,
  allow_registry_cache BOOLEAN,
  `to` STRING
) WITH (
  'connector' = 'http-async-sink',
  'url' = 'http://feast-serve:6566/push',
  'format' = 'json',
  'http.sink.writer.request.mode' = 'single',
  'http.sink.writer.thread-pool.size' = '1',
  'sink.batch.max-size' = '1',
  'sink.requests.max-inflight' = '1',
  'http.sink.header.Content-Type' = 'application/json'
);
