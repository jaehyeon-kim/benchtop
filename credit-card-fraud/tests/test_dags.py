import ast

from ccfraud.core import config


def dag_calls() -> dict[str, dict[str | None, ast.expr]]:
    """Returns the keyword arguments of the `DAG(...)` call of each DAG file, by file name."""
    found = {}
    for path in sorted((config.PROJECT_ROOT / "dags").glob("ccfraud_*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "DAG":
                found[path.name] = {kw.arg: kw.value for kw in node.keywords}
    return found


def test_there_is_a_dag_for_each_step_of_the_replay():
    assert sorted(dag_calls()) == [
        "ccfraud_alerts.py",
        "ccfraud_drift.py",
        "ccfraud_features.py",
        "ccfraud_investigate.py",
        "ccfraud_retrain.py",
    ]


def test_no_dag_runs_on_the_real_clock_beside_the_replay():
    # The replay and a person trigger each run, because the simulated days do not follow the clock.
    for name, arguments in dag_calls().items():
        schedule = arguments["schedule"]
        assert isinstance(schedule, ast.Constant) and schedule.value is None, name
