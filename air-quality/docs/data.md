# Data

Five Iceberg tables in the `airq` namespace. The feature pipeline writes the first four, and the inference pipeline writes `predictions`. Every table holds one station, `syd-01`. All timestamps are UTC, and a daily timestamp is midnight at the start of the day.

The data is simulated by [desflow](https://github.com/jaehyeon-kim/desflow). Its value ranges come from Sydney's weather and air quality, and nothing is read from an external service. Each row is checked against a range before it is written, so a wrong value stops the run instead of reaching a table.

## observations

One row for each hour: the weather and PM2.5 the station measured. Key: `station_id`, `ts`.

| Column | Type | Unit | Description |
|---|---|---|---|
| `station_id` | string | | The station |
| `ts` | timestamp | UTC | The start of the hour |
| `temperature_2m` | double | °C | Air temperature 2 m above ground, from -20 to 55 |
| `wind_speed_10m` | double | m/s | Wind speed 10 m above ground, from 0 to 60 |
| `precipitation` | double | mm | Rain in the hour, from 0 to 200 |
| `pm2_5` | double | µg/m³ | Particles under 2.5 µm across, from 0 to 500 |

## weather_forecasts

The forecast for each hour, as issued 1 to 7 days before it (the lead). A forecast is the true weather plus an error that grows with the lead. Key: `station_id`, `ts`, `lead_days`.

| Column | Type | Unit | Description |
|---|---|---|---|
| `station_id` | string | | The station |
| `ts` | timestamp | UTC | The hour being forecast |
| `lead_days` | long | days | How many days before the hour the forecast was issued, from 1 to 7 |
| `temperature_2m` | double | °C | Forecast temperature |
| `wind_speed_10m` | double | m/s | Forecast wind speed |
| `precipitation` | double | mm | Forecast rain in the hour |

## daily_weather

The forecast of one day at one lead, reduced to the three features the models read. Feast reads this table as the view `weather_v1`. Key: `station_id`, `lead_days`, `day`.

| Column | Type | Unit | Description |
|---|---|---|---|
| `station_id` | string | | The station |
| `lead_days` | long | days | The lead of the forecast |
| `day` | timestamp | UTC | The day being forecast |
| `temperature_2m_mean` | double | °C | Mean forecast temperature of the day |
| `wind_speed_10m_mean` | double | m/s | Mean forecast wind speed of the day |
| `wet_hours` | long | hours | Hours of the day with forecast rain above 0.1 mm |

## daily_air_quality

The measured mean PM2.5 of one day. It has no row for the first day of the history, because that day has no day before it for `pm2_5_lag1`. A 730-day backfill gives 729 rows. Key: `station_id`, `day`.

| Column | Type | Unit | Description |
|---|---|---|---|
| `station_id` | string | | The station |
| `day` | timestamp | UTC | The day |
| `pm2_5` | double | µg/m³ | Mean PM2.5 of the day: the value the models predict |
| `is_weekend` | long | | 1 for Saturday and Sunday, otherwise 0 |
| `pm2_5_lag1` | double | µg/m³ | The previous day's mean PM2.5: the baseline's prediction |

## predictions

What the inference pipeline stored: for one as-of date, the forecast of each of the next seven days, from every served model version. Each run replaces the rows of its as-of date. Key: `station_id`, `as_of`, `day`, `model_version`.

| Column | Type | Unit | Description |
|---|---|---|---|
| `station_id` | string | | The station |
| `as_of` | timestamp | UTC | The last measured day when the forecast was made |
| `day` | timestamp | UTC | The day being forecast |
| `lead_days` | long | days | `day` minus `as_of`, from 1 to 7 |
| `model_version` | long | | The registered model version that predicted |
| `pm2_5_predicted` | double | µg/m³ | The predicted mean PM2.5 of the day |

## Table properties

Each feature table holds `airq.seed` and `airq.first_hour`. A load without `--reset` reads them back, so a later run generates the values the first run would have generated and upserts them on the table's key.
