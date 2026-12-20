"""Checks the DAG files without Airflow, by reading each `DAG(...)` call."""

import ast

from airq.core import config


def dag_calls() -> dict[str, dict[str, ast.expr]]:
    """Returns the keyword arguments of the `DAG(...)` call in each DAG file, by DAG id."""
    calls: dict[str, dict[str, ast.expr]] = {}
    for path in sorted((config.PROJECT_ROOT / "dags").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "DAG":
                arguments = {k.arg: k.value for k in node.keywords if k.arg}
                dag_id = arguments["dag_id"]
                assert isinstance(dag_id, ast.Constant) and isinstance(
                    dag_id.value, str
                )
                calls[dag_id.value] = arguments
    return calls


def test_every_dag_is_created_unpaused():
    # Airflow creates a new DAG paused, and a paused DAG never runs on its schedule or its assets.
    calls = dag_calls()
    assert sorted(calls) == sorted(config.DAG_IDS)
    for name, arguments in calls.items():
        paused = arguments.get("is_paused_upon_creation")
        assert isinstance(paused, ast.Constant) and paused.value is False, name
