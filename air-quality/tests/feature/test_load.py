"""The loader against a local SQLite catalog, so no test needs the odctl stack."""

import logging
from datetime import date

import pyarrow as pa
import pyiceberg.catalog
import pytest
from pyiceberg.catalog.sql import SqlCatalog
from pyiceberg.utils.config import Config

from airq.feature.load import SINK_LOGGER, _SinkErrors, load
from airq.stores import iceberg

# The first day has no daily air quality row, which needs the day before
UNTIL = date(2024, 10, 2)


@pytest.fixture
def local_catalog(tmp_path, monkeypatch):
    """Points the `odctl` catalog, which the loader and its sink read, at SQLite.

    PyIceberg reads the variables once, at import, so its copy is read again here. A catalog that
    is not the SQLite one stops the test before it loads anything.
    """
    monkeypatch.setenv("PYICEBERG_CATALOG__ODCTL__TYPE", "sql")
    monkeypatch.setenv("PYICEBERG_CATALOG__ODCTL__URI", f"sqlite:///{tmp_path}/c.db")
    monkeypatch.setenv("PYICEBERG_CATALOG__ODCTL__WAREHOUSE", f"file://{tmp_path}")
    monkeypatch.setattr(pyiceberg.catalog, "_ENV_CONFIG", Config())
    catalog = iceberg.get_catalog()
    if not isinstance(catalog, SqlCatalog):
        pytest.fail(f"the test catalog is {type(catalog).__name__}, not SQLite")
    return catalog


def test_a_load_writes_every_table(local_catalog):
    """Verify that a load of two days writes rows to all four feature tables."""
    load(2, UNTIL, reset=True)
    for name in iceberg.FEATURE_TABLES:
        assert local_catalog.load_table(iceberg.TABLES[name].identifier).scan().count()


def test_a_table_commit_that_fails_fails_the_load(local_catalog):
    """Verify that the load fails when the sink cannot write one table."""
    load(2, UNTIL, reset=True)
    identifier = iceberg.TABLES["daily_air_quality"].identifier
    properties = local_catalog.load_table(identifier).properties
    local_catalog.drop_table(identifier)
    # a table without the sink's columns refuses every write
    local_catalog.create_table(
        identifier, schema=pa.schema([("other", pa.string())]), properties=properties
    )
    with pytest.raises(RuntimeError, match="The load is incomplete"):
        load(2, UNTIL)


def test_only_lost_rows_count_as_sink_errors():
    """Verify that a catalog that answers late is not counted, and a lost batch is."""
    errors = _SinkErrors()
    logger = logging.getLogger(SINK_LOGGER)
    logger.addHandler(errors)
    try:
        logger.error("Iceberg Writer: could not build the catalog yet: refused")
        assert errors.messages == []
        logger.error("Iceberg Writer: could not write 24 rows to airq.observations: x")
        logger.error("Iceberg Writer: batch not written: y")
    finally:
        logger.removeHandler(errors)
    assert len(errors.messages) == 2
