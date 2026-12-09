import pytest

from airq import stack

ENV = """# _AIRFLOW_PIP_DEPS="scikit-learn"
_AIRFLOW_PIP_DEPS=""
LLM_BASE_URL="http://host.docker.internal:11434/v1"
"""


def test_the_active_line_gets_the_packages_and_the_example_stays():
    text = stack.set_pip_deps(ENV, ["desflow[iceberg]>=1.3.0,<2", "xgboost==3.4.1"])
    assert text.splitlines() == [
        '# _AIRFLOW_PIP_DEPS="scikit-learn"',
        '_AIRFLOW_PIP_DEPS="desflow[iceberg]>=1.3.0,<2 xgboost==3.4.1"',
        'LLM_BASE_URL="http://host.docker.internal:11434/v1"',
    ]


def test_setting_the_packages_twice_gives_the_same_file():
    once = stack.set_pip_deps(ENV, ["dateparser==1.5.1"])
    assert stack.set_pip_deps(once, ["dateparser==1.5.1"]) == once


def test_a_file_without_the_line_is_an_error():
    with pytest.raises(ValueError):
        stack.set_pip_deps('# _AIRFLOW_PIP_DEPS="x"\n', ["x"])
