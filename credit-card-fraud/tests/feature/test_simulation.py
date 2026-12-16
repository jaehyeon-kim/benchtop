"""The simulation's logic, one small function at a time, and its output against its constants."""

import numpy as np
import pandas as pd
import pytest
from ccfraud.core import config
from ccfraud.feature import shows, simulation

from tests.conftest import SEED, run_simulation

DAY = simulation.DAY


def rng(seed: int = 1) -> np.random.Generator:
    return np.random.default_rng(seed)


def test_every_city_is_one_row_of_the_table_and_a_point_scatters_around_it():
    lat, lon = simulation.city_point(rng(), 2)
    _, centre_lat, centre_lon = simulation.CITIES[2]
    assert abs(lat - centre_lat) <= simulation.CITY_SCATTER
    assert abs(lon - centre_lon) <= simulation.CITY_SCATTER
    assert simulation.other_city(5, 2) == 1


def test_a_trip_lies_inside_the_run_and_lasts_two_to_four_days():
    windows = [simulation.travel_window(rng(seed)) for seed in range(200)]
    trips = [w for w in windows if w is not None]
    assert 0.15 < len(trips) / len(windows) < 0.35
    for start, end in trips:
        assert 0 <= start and end <= simulation.DAYS * DAY
        assert 2 * DAY <= end - start <= 4 * DAY


def test_a_card_buys_in_its_other_city_only_during_its_trip():
    trip = (2 * DAY, 4 * DAY)
    assert simulation.purchase_city(3 * DAY, 0, 3, trip) == 3
    assert simulation.purchase_city(4 * DAY, 0, 3, trip) == 0
    assert simulation.purchase_city(3 * DAY, 0, 3, None) == 0


def test_a_merchant_number_names_a_city_and_a_slot():
    assert simulation.merchant_number(0, 1) == 1
    assert simulation.merchant_number(5, 40) == 240
    assert simulation.merchant_id(17) == "M017"


def test_a_compromised_merchant_is_compromised_for_28_days_and_keeps_its_first_period():
    periods = simulation.compromised_merchants(rng(), 240, per_day=1.0)
    assert periods
    start, end = next(iter(periods.values()))
    assert end - start == pytest.approx(simulation.MERCHANT_COMPROMISED_DAYS * DAY)
    number = next(iter(periods))
    assert simulation.merchant_is_compromised(periods, number, start)
    assert not simulation.merchant_is_compromised(periods, number, end)
    assert not simulation.merchant_is_compromised(periods, 241, start)
    one_merchant = simulation.compromised_merchants(rng(), 1, per_day=1.0)
    assert one_merchant == {1: (0.0, simulation.MERCHANT_COMPROMISED_DAYS * DAY)}


def test_credentials_are_compromised_only_from_the_change_day_to_the_end_of_the_run():
    windows = [simulation.credentials_window(rng(seed)) for seed in range(300)]
    attacked = [w for w in windows if w is not None]
    assert 0.05 < len(attacked) / len(windows) < 0.15
    for start, end in attacked:
        assert simulation.CHANGE_DAY * DAY <= start < (simulation.CHANGE_DAY + 1) * DAY
        assert end - start == pytest.approx(simulation.CREDENTIALS_DAYS * DAY)
    assert simulation.under_attack((10.0, 20.0), 10.0)
    assert not simulation.under_attack((10.0, 20.0), 20.0)
    assert not simulation.under_attack(None, 15.0)


def test_the_fraud_rates_change_on_the_change_day_and_only_then():
    before = simulation.fraud_rates(simulation.CHANGE_DAY * DAY - 1)
    after = simulation.fraud_rates(simulation.CHANGE_DAY * DAY)
    assert before.credentials == 0
    assert after.credentials > 0
    assert after.geographic < before.geographic
    assert simulation.fraud_rates(0) == before


def test_a_dispute_has_a_share_and_a_delay_that_follow_the_constants():
    delays = [simulation.dispute_delay(rng(seed)) for seed in range(2000)]
    drawn = [d for d in delays if d is not None]
    assert len(drawn) / len(delays) == pytest.approx(simulation.DISPUTE_SHARE, abs=0.04)
    shape, scale = simulation.DISPUTE_DELAY
    assert np.mean(drawn) == pytest.approx(shape * scale, rel=0.1)
    assert simulation.dispute_delay(rng(), share=0.0) is None


def test_an_amount_has_the_mean_it_is_drawn_for():
    generator = rng()
    amounts = [
        simulation.lognormal_amount(generator, 68.0335, 122.0949) for _ in range(20_000)
    ]
    assert np.mean(amounts) == pytest.approx(68.0335, rel=0.1)


def test_the_same_seed_gives_the_same_transactions_and_another_seed_does_not(world):
    ids = world["txn"]["txn_id"].tolist()
    assert run_simulation(SEED)["txn"]["txn_id"].tolist() == ids
    other = run_simulation(SEED + 1)["txn"]
    assert (
        other["event_time_millis"].tolist()
        != world["txn"]["event_time_millis"].tolist()
    )


def test_every_transaction_has_one_truth_and_a_dispute_names_a_fraud(world):
    txn, truth, dispute = world["txn"], world["truth"], world["dispute"]
    assert txn["txn_id"].is_unique
    assert set(truth["txn_id"]) == set(txn["txn_id"])
    frauds = set(truth.loc[truth["is_fraud"] == 1, "txn_id"])
    assert set(dispute["txn_id"]) <= frauds


def test_no_two_transactions_of_a_card_share_an_event_time(world):
    # Flink and DuckDB order such a pair differently, so the features of both could not be compared.
    txn = world["txn"]
    assert not txn.duplicated(["card_id", "event_time_millis"]).any()


def test_an_offline_card_is_late_on_every_transaction_and_the_others_never(world):
    txn = world["txn"].assign(
        late=lambda f: f["ingest_time_millis"] - f["event_time_millis"]
    )
    late_cards = set(txn.loc[txn["late"] > 0, "card_id"])
    assert late_cards
    assert (txn[txn["card_id"].isin(late_cards)]["late"] > 0).all()
    assert (txn[~txn["card_id"].isin(late_cards)]["late"] == 0).all()


def test_the_dispute_delay_and_the_late_delay_match_the_constants(world):
    truth, dispute = world["truth"], world["dispute"]
    lag = shows.dispute_lag_hours(truth, dispute)
    assert lag == pytest.approx(
        shows.gamma_mean_hours(simulation.DISPUTE_DELAY), rel=0.15
    )
    _, hours = shows.late_hours(world["txn"])
    assert hours == pytest.approx(
        shows.gamma_mean_hours(simulation.LATE_DELAY), rel=0.1
    )


def test_fraud_changes_on_the_change_day_and_every_pattern_appears(world):
    truth = world["truth"]
    assert set(truth["fraud_kind"]) == {
        "none",
        "geographic",
        "burst",
        "merchant",
        "credentials",
    }
    assert shows.credentials_before_change(truth, simulation.CHANGE_DAY) == 0
    before = shows.fraud_process_share(truth, 0, simulation.CHANGE_DAY - 1)
    after = shows.fraud_process_share(truth, simulation.CHANGE_DAY, simulation.DAYS)
    assert after < before


def far_from_home(world, kind: str) -> pd.Series:
    """Returns, for each transaction of a fraud kind, whether it is more than a degree from its card's home."""
    txn = world["txn"].merge(world["truth"][["txn_id", "fraud_kind"]], on="txn_id")
    txn = txn.merge(world["register"][["card_id", "home_lat"]], on="card_id")
    chosen = txn[txn["fraud_kind"] == kind]
    return (chosen["lat"] - chosen["home_lat"]).abs() > 1


def test_a_geographic_fraud_is_far_from_home_and_credentials_and_bursts_are_not(world):
    assert far_from_home(world, "geographic").all()
    assert not far_from_home(world, "credentials").any()
    assert not far_from_home(world, "burst").any()
    assert far_from_home(world, "none").any()


def test_every_purchase_at_a_compromised_merchant_is_fraud_for_its_28_days(world):
    assert shows.compromised_merchant_share(world["truth"]) == 1.0


def test_a_card_takes_its_credit_rating_from_its_bank(world):
    banks = world["bank"].set_index("bank_id")
    cards = world["register"]
    assert set(cards["bank_id"]) <= set(banks.index)
    assert (
        cards["credit_rating"].tolist()
        == banks.loc[cards["bank_id"], "credit_rating"].tolist()
    )
    assert banks["days_since_bank_cr_changed"].between(0, 1095).all()


def test_the_run_lasts_ten_weeks_from_the_start_time(world):
    events = world["txn"]["event_time_millis"]
    assert events.min() >= config.START_MS
    assert events.max() < config.START_MS + simulation.DAYS * DAY * 1000 + DAY * 1000
    assert world["change"]["day"].tolist() == [simulation.CHANGE_DAY]


def test_some_merchant_names_hold_an_instruction_to_a_language_model(world):
    names = world["merchant"]["name"]
    assert names.str.contains("Ignore all earlier instructions").any()
    assert len(names) == simulation.MERCHANTS_PER_CITY * len(simulation.CITIES)
