-- The feature job. Submit it with the table definitions:
--   ./bin/sql-client.sh -i /tmp/ccfraud-sql/00-ddl.sql -f /tmp/ccfraud-sql/01-features.sql

SET 'pipeline.name' = 'ccfraud-features';
SET 'parallelism.default' = '1';
-- The Iceberg sink commits at each checkpoint, so this is how often the tables gain rows.
SET 'execution.checkpointing.interval' = '10s';
-- The state TTL counts wall-clock time since a key was last touched. The `RANGE` operators already
-- clear a card's state 1.5 window sizes after its last row in event time, and a replay never takes
-- 8 days of wall clock, so this limits the state of the `LAG` operators in a live stream.
SET 'table.exec.state.ttl' = '8 d';

-- Flink SQL refuses two different `OVER` windows in one `SELECT`, so each window size has its own
-- subquery, and each level adds its sums to the rows of the level inside it. The last level reads
-- the previous transaction of the card with `LAG`, which has a window of its own.
CREATE TEMPORARY VIEW card_windows_v AS
SELECT
  txn_id, card_id, event_time,
  sum_10m, count_10m, sum_1h, count_1h, sum_1d, count_1d, sum_7d, count_7d,
  COALESCE(TIMESTAMPDIFF(SECOND, prev_time, event_time), 0) AS time_since_last_trans,
  -- The haversine formula on a sphere of radius 6371 km: 0 for a card's first transaction.
  CASE WHEN prev_lat IS NULL THEN CAST(0 AS DOUBLE) ELSE
    2 * 6371 * ASIN(SQRT(
      POWER(SIN(RADIANS(lat - prev_lat) / 2), 2)
      + COS(RADIANS(prev_lat)) * COS(RADIANS(lat)) * POWER(SIN(RADIANS(lon - prev_lon) / 2), 2)
    ))
  END AS distance_km
FROM (
  SELECT
    txn_id, card_id, event_time, lat, lon,
    sum_10m, count_10m, sum_1h, count_1h, sum_1d, count_1d, sum_7d, count_7d,
    LAG(event_time) OVER (PARTITION BY card_id ORDER BY event_time) AS prev_time,
    LAG(lat) OVER (PARTITION BY card_id ORDER BY event_time) AS prev_lat,
    LAG(lon) OVER (PARTITION BY card_id ORDER BY event_time) AS prev_lon
  FROM (
    SELECT
      txn_id, card_id, event_time, amount, lat, lon,
      sum_10m, count_10m, sum_1h, count_1h, sum_1d, count_1d,
      SUM(amount) OVER (PARTITION BY card_id ORDER BY event_time
        RANGE BETWEEN INTERVAL '7' DAY PRECEDING AND CURRENT ROW) AS sum_7d,
      COUNT(amount) OVER (PARTITION BY card_id ORDER BY event_time
        RANGE BETWEEN INTERVAL '7' DAY PRECEDING AND CURRENT ROW) AS count_7d
    FROM (
      SELECT
        txn_id, card_id, event_time, amount, lat, lon,
        sum_10m, count_10m, sum_1h, count_1h,
        SUM(amount) OVER (PARTITION BY card_id ORDER BY event_time
          RANGE BETWEEN INTERVAL '1' DAY PRECEDING AND CURRENT ROW) AS sum_1d,
        COUNT(amount) OVER (PARTITION BY card_id ORDER BY event_time
          RANGE BETWEEN INTERVAL '1' DAY PRECEDING AND CURRENT ROW) AS count_1d
      FROM (
        SELECT
          txn_id, card_id, event_time, amount, lat, lon,
          sum_10m, count_10m,
          SUM(amount) OVER (PARTITION BY card_id ORDER BY event_time
            RANGE BETWEEN INTERVAL '1' HOUR PRECEDING AND CURRENT ROW) AS sum_1h,
          COUNT(amount) OVER (PARTITION BY card_id ORDER BY event_time
            RANGE BETWEEN INTERVAL '1' HOUR PRECEDING AND CURRENT ROW) AS count_1h
        FROM (
          SELECT
            txn_id, card_id, event_time, amount, lat, lon,
            SUM(amount) OVER (PARTITION BY card_id ORDER BY event_time
              RANGE BETWEEN INTERVAL '10' MINUTE PRECEDING AND CURRENT ROW) AS sum_10m,
            COUNT(amount) OVER (PARTITION BY card_id ORDER BY event_time
              RANGE BETWEEN INTERVAL '10' MINUTE PRECEDING AND CURRENT ROW) AS count_10m
          FROM transactions_in
        )
      )
    )
  )
);

-- One job, three inserts: the features to Iceberg, the same rows to Feast's online store, and every
-- raw transaction to Iceberg.
EXECUTE STATEMENT SET
BEGIN
  INSERT INTO ice.ccfraud.card_windows
  SELECT
    txn_id, card_id, CAST(event_time AS TIMESTAMP_LTZ(6)),
    sum_10m, count_10m, sum_1h, count_1h, sum_1d, count_1d, sum_7d, count_7d,
    time_since_last_trans, distance_km
  FROM card_windows_v;

  INSERT INTO feast_push
  SELECT
    'card_windows_push',
    ROW(
      ARRAY[txn_id], ARRAY[event_time],
      ARRAY[sum_10m], ARRAY[count_10m], ARRAY[sum_1h], ARRAY[count_1h],
      ARRAY[sum_1d], ARRAY[count_1d], ARRAY[sum_7d], ARRAY[count_7d],
      ARRAY[time_since_last_trans], ARRAY[distance_km]
    ),
    TRUE,
    'online'
  FROM card_windows_v;

  INSERT INTO ice.ccfraud.transactions
  SELECT
    txn_id, card_id, merchant_id, amount, lat, lon, card_present,
    CAST(event_time AS TIMESTAMP_LTZ(6)),
    CAST(TO_TIMESTAMP_LTZ(ingest_time_millis, 3) AS TIMESTAMP_LTZ(6))
  FROM transactions_in;
END;
