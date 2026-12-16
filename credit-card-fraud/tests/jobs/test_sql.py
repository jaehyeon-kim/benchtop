"""The Flink SQL files and the Feast definitions agree on every name that crosses between them."""

import re

from ccfraud.core import config
from ccfraud.feature_repo import definitions
from ccfraud.stores import flink

DDL = (flink.SQL_DIR / "00-ddl.sql").read_text()
JOB = (flink.SQL_DIR / "01-features.sql").read_text()


def columns_of(table: str) -> list[str]:
    """Returns the column names of a `CREATE TABLE` of the DDL file, in order."""
    found = re.search(rf"{table}\s*\((.*?)\n\)", DDL, re.DOTALL)
    assert found, table
    body = found.group(1)
    return re.findall(r"^\s{2}(\w+)\s+[A-Z]", body, re.MULTILINE)


def test_the_push_source_name_in_the_job_is_the_one_feast_defines():
    assert f"'{definitions.card_windows_push.name}'" in JOB


def test_the_features_flink_writes_are_the_ones_the_feast_view_and_the_check_name():
    # Feast keeps a view's fields in alphabetical order, so the sets are compared.
    feast_fields = {field.name for field in definitions.card_windows.schema}
    assert columns_of("ice.ccfraud.card_windows") == [
        "txn_id",
        "card_id",
        "event_time",
        *config.FEATURE_COLUMNS,
    ]
    assert feast_fields == set(config.FEATURE_COLUMNS)


def test_the_push_body_has_the_columns_of_the_view_in_the_same_order():
    push = re.search(r"df ROW<(.*?)\n  >,\n", DDL, re.DOTALL).group(1)
    fields = re.findall(r"(\w+)\s+ARRAY", push)
    assert fields == ["txn_id", "event_time", *config.FEATURE_COLUMNS]
