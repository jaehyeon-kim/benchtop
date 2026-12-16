"""Shared fixtures. None of the tests needs a running service."""

import sys
from pathlib import Path

import pandas as pd
import pytest
from desflow import InMemoryEgress

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ccfraud.feature import simulation

SEED = 42


def run_simulation(seed: int) -> dict[str, pd.DataFrame]:
    """Runs the simulation with in-memory sinks, and returns one frame for each task that writes rows."""
    sink = InMemoryEgress()
    simulation.run(simulation.build(seed, [(sink, None)], envelope=True))
    events = sink.table("events").to_pandas()
    return {
        task: frame.dropna(axis=1, how="all") for task, frame in events.groupby("task")
    }


@pytest.fixture(scope="session")
def world() -> dict[str, pd.DataFrame]:
    """Returns the simulation at seed 42: its `txn`, `truth`, `dispute`, `register` and other rows."""
    return run_simulation(SEED)
