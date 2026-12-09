"""The NiceGUI app: a Monitoring tab over the tables and MLflow, and an Assistant tab.

python -m airq.app.ui    # then open http://127.0.0.1:8090
"""

import uuid

from nicegui import run, ui

from airq.app import assistant, feedback, reports
from airq.core import config
from airq.stores import model_registry

PORT = 8090


def _roles() -> dict[int, str]:
    """Returns the role of each model version, such as `{2: 'champion', 1: 'challenger'}`."""
    return {version: role for role, version in model_registry.versions().items()}


def _line_chart(
    title: str, x: list[str], series: dict[str, list[float]], y_name: str
) -> dict:
    """Builds an ECharts line chart with one line for each named series."""
    return {
        "title": {"text": title, "left": "center"},
        "tooltip": {"trigger": "axis"},
        "legend": {"bottom": 0},
        "xAxis": {"type": "category", "data": x},
        "yAxis": {"type": "value", "name": y_name},
        "series": [
            {"name": name, "type": "line", "data": values}
            for name, values in series.items()
        ],
    }


def _forecast_chart(version: int, role: str) -> dict:
    """The forecast one day ahead against the measured value, for the last 30 days."""
    frame = reports.forecast_and_measured(version, lead_days=1, last_days=30)
    return _line_chart(
        f"One day ahead, {role} (model version {version})",
        [str(day.date()) for day in frame["day"]],
        {
            "measured": frame["measured"].round(2).tolist(),
            "forecast": frame["predicted"].round(2).tolist(),
        },
        "PM2.5 (µg/m³)",
    )


def _daily_error_chart(roles: dict[int, str]) -> dict:
    """The daily error of each model version, one day ahead."""
    frame = reports.daily_error(lead_days=1)
    days = sorted(frame["day"].unique())
    series = {}
    for version, role in roles.items():
        by_day = frame[frame["model_version"] == version].set_index("day")["mae"]
        series[f"{role} (version {version})"] = [
            round(float(by_day.get(day, float("nan"))), 2) for day in days
        ]
    return _line_chart(
        "Daily error, one day ahead",
        [str(day)[:10] for day in days],
        series,
        "Absolute error (µg/m³)",
    )


def _lead_chart(roles: dict[int, str]) -> dict:
    """The mean error at each number of days ahead, for each model version."""
    frame = reports.error_by_lead()
    leads = sorted(frame["lead_days"].unique())
    series = {}
    for version, role in roles.items():
        by_lead = frame[frame["model_version"] == version].set_index("lead_days")["mae"]
        series[f"{role} (version {version})"] = [
            round(float(by_lead.get(lead, float("nan"))), 2) for lead in leads
        ]
    chart = _line_chart(
        "Error by days ahead",
        [str(lead) for lead in leads],
        series,
        "Mean absolute error (µg/m³)",
    )
    chart["xAxis"]["name"] = "Days ahead"
    return chart


def monitoring_tab() -> None:
    """Fills the Monitoring tab: the forecast against the measurements, the daily error and the error by lead."""
    roles = _roles()
    if not roles or reports.scored().empty:
        ui.label(
            "No forecast has been scored yet: train a model and run the inference pipeline."
        )
        return
    summary = reports.error_by_version()
    summary["role"] = summary["model_version"].map(roles)
    ui.table(
        columns=[
            {"name": "role", "label": "Role", "field": "role"},
            {
                "name": "model_version",
                "label": "Model version",
                "field": "model_version",
            },
            {
                "name": "predictions",
                "label": "Scored predictions",
                "field": "predictions",
            },
            {"name": "mae", "label": "Mean absolute error", "field": "mae"},
        ],
        rows=summary.round(2).to_dict("records"),
    ).props("dense flat")
    champion = next(
        (version for version, role in roles.items() if role == "champion"), None
    )
    if champion is not None:
        ui.echart(_forecast_chart(champion, "champion")).classes("w-full h-80")
    ui.echart(_daily_error_chart(roles)).classes("w-full h-80")
    ui.echart(_lead_chart(roles)).classes("w-full h-80")


def assistant_tab() -> None:
    """Fills the Assistant tab: a question box, the answer, and thumbs up and down on each answer.

    Each browser tab has its own session id, set on every trace it makes.
    """
    try:
        app = assistant.Assistant()
    except LookupError as error:
        # Before the assistant is set up, the Monitoring tab still works.
        ui.label(str(error)).classes("text-sm text-gray-600")
        return
    app.session_id = uuid.uuid4().hex
    ui.label(
        f"Prompt version {app.prompt.version} ({config.PROMPT_ALIAS}), model {app.model_name}"
    ).classes("text-sm text-gray-600")
    log = ui.column().classes("w-full")

    def rate(trace_id: str, good: bool) -> None:
        feedback.send(trace_id, good)
        ui.notify("Thanks, feedback saved")

    async def ask() -> None:
        question = box.value.strip()
        if not question:
            return
        box.value = ""
        with log:
            ui.chat_message(question, sent=True)
            waiting = ui.spinner()
        reply = await run.io_bound(app.ask, question)
        waiting.delete()
        with log, ui.chat_message(reply.text, sent=False):
            if reply.trace_id:
                with ui.row():
                    for label, good in (("thumb_up", True), ("thumb_down", False)):
                        ui.button(
                            icon=label,
                            on_click=lambda _, good=good, trace=reply.trace_id: rate(
                                trace, good
                            ),
                        ).props("flat dense")

    with ui.row().classes("w-full items-center"):
        box = (
            ui.input(placeholder="Ask about the air quality forecast")
            .props("outlined dense")
            .classes("grow")
            .on("keydown.enter", ask)
        )
        ui.button("Ask", on_click=ask)


@ui.page("/")
def index() -> None:
    """Builds the page: a Monitoring tab and an Assistant tab."""
    ui.page_title("Air quality")
    with ui.tabs().classes("w-full") as tabs:
        monitoring = ui.tab("Monitoring")
        chat = ui.tab("Assistant")
    with ui.tab_panels(tabs, value=monitoring).classes("w-full"):
        with ui.tab_panel(monitoring):
            monitoring_tab()
        with ui.tab_panel(chat):
            assistant_tab()


def main() -> None:
    """Starts the app on port 8090."""
    assistant.setup()
    ui.run(port=PORT, reload=False, show=False, title="Air quality")


if __name__ in {"__main__", "__mp_main__"}:
    main()
