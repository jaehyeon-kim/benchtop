"""The code scorers of the evaluation: the tool an answer called and the values it states."""

import re
from datetime import date
from typing import NamedTuple

from mlflow.entities import Feedback
from mlflow.genai import scorer

from airq.app import questions

_TOLERANCE = 0.06  # answers give a value to one decimal place
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
# The words of a comparison's conclusion, in an answer.
_CLEANER_WORDS = ("cleaner", "better", "lower", "fresher")
_WORSE_WORDS = ("worse", "dirtier", "higher", "more polluted")
_COMPARATIVE = re.compile(
    rf"\b(?:{'|'.join(_CLEANER_WORDS + _WORSE_WORDS)})\b", re.IGNORECASE
)


class _Mention(NamedTuple):
    """Where an answer names one of the two days of a comparison."""

    start: int
    label: str  # `cleaner` for the day that is the cleaner, `other` for the other


def numbers_in(text: str) -> list[float]:
    """Returns the numbers a sentence states, leaving out dates and version numbers.

    Args:
        text: The answer.

    Returns:
        The numbers, in the order they are written.
    """
    text = _ISO_DATE.sub(" ", text)
    text = re.sub(r"PM\s?(?:2\.5|10)|m³|m3|µg", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"(?:model )?version \d+", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\d+\s+days?", " ", text, flags=re.IGNORECASE)
    return [float(match) for match in _NUMBER.findall(text)]


def _mentions(text: str, cleaner: date, other: date) -> list[_Mention]:
    """Returns every place the lower-case answer names either day, by weekday or by date."""
    mentions = []
    for day, label in ((cleaner, "cleaner"), (other, "other")):
        for name in (f"{day:%A}".lower(), day.isoformat()):
            for match in re.finditer(name, text):
                mentions.append(_Mention(match.start(), label))
    return mentions


def _follows_than(text: str, position: int) -> bool:
    """Returns whether the word at `position` comes right after `than` or `than on`.

    A date written after its weekday, as in `than tuesday 2026-12-15`, is the same day, so it
    counts as coming after `than` too.
    """
    return bool(re.search(r"\bthan\s+(?:on\s+)?(?:[a-z]+day,?\s+)?$", text[:position]))


def _subject(
    comparative_start: int, mentions: list[_Mention], compared_with: set[int]
) -> str | None:
    """Returns the label of the day a comparative word says something about, or None.

    It is the day named just before the word, leaving out a day compared with, or the first day
    named after the word when none comes before.
    """
    before = []
    after = []
    for item in mentions:
        if item.start >= comparative_start:
            after.append(item)
        elif item.start not in compared_with:
            before.append(item)
    if before:
        return max(before).label
    if after:
        return min(after).label
    return None


def _names_cleaner_day(answer: str, cleaner: date, other: date) -> bool:
    """Returns whether the answer's conclusion is that `cleaner` is the cleaner of the two days.

    Every comparative word of the answer, such as `cleaner`, `lower`, `worse` or `higher`, says
    something about a day: the day named just before it, or the first day named after it when none
    comes before. A day named right after `than` is the one compared with, never the subject, so it
    is skipped. A word like `cleaner` or `lower` says that day is the cleaner, and a word like
    `worse` or `higher` says it is the other one. The answer is right only when every such
    statement names `cleaner` as the cleaner day, wherever in the answer it sits, so an answer that
    contradicts itself fails. An answer with no comparative word, or one that names neither day,
    states no conclusion and fails.
    """
    text = answer.lower()
    mentions = _mentions(text, cleaner, other)
    compared_with = set()
    for item in mentions:
        if _follows_than(text, item.start):
            compared_with.add(item.start)
    verdicts = []
    for found in _COMPARATIVE.finditer(text):
        subject = _subject(found.start(), mentions, compared_with)
        if subject is None:
            continue
        says_cleaner = found.group(0) in _CLEANER_WORDS
        verdicts.append((subject == "cleaner") == says_cleaner)
    return bool(verdicts) and all(verdicts)


def _missing_labels(
    wanted: list[questions.ExpectedValue], given: list[float]
) -> list[str]:
    """Returns the labels of the expected values that no number of the answer matches."""
    missing = []
    for item in wanted:
        if not any(abs(item.value - number) <= _TOLERANCE for number in given):
            missing.append(item.label)
    return missing


def _beaten_by(
    order: str, wanted: list[questions.ExpectedValue], given: list[float]
) -> list[float]:
    """Returns the extreme the answer states when it is not the expected one, else nothing.

    An answer that names the worst day has to be the extreme of the values it states, so it cannot
    leave out the day that is worse.
    """
    pick = min if order == "min" else max
    if abs(pick(given) - wanted[0].value) > _TOLERANCE:
        return [pick(given)]
    return []


def _concludes_wrongly(wanted: list[questions.ExpectedValue], answer: str) -> bool:
    """Returns whether a comparison does not name as the cleaner the day with the lower value."""
    cleaner, other = sorted(wanted, key=lambda item: item.value)
    if other.value - cleaner.value <= _TOLERANCE:
        return False
    return not _names_cleaner_day(
        answer, date.fromisoformat(cleaner.label), date.fromisoformat(other.label)
    )


@scorer
def tool_called(outputs, expectations, trace) -> Feedback:
    """Passes when the expected tool ran, read from the tool spans of the trace.

    Args:
        outputs: The answer, which this scorer does not read.
        expectations: The record's expectations, with the expected `tool`.
        trace: The trace of the answer.

    Returns:
        The pass or fail, with the expected tool and the spans as its rationale.
    """
    names = {span.name for span in trace.data.spans} if trace else set()
    ok = not expectations["tool"] or expectations["tool"] in names
    return Feedback(
        value=ok, rationale=f"expected {expectations['tool']}, spans {sorted(names)}"
    )


@scorer
def value_correct(inputs, outputs, expectations) -> Feedback:
    """Passes when the answer states every expected value, and for `extreme` the value is the extreme stated.

    Args:
        inputs: The record's inputs, with the question and its date.
        outputs: The answer.
        expectations: The record's expectations: the kind, the days and the order.

    Returns:
        The pass or fail, with the expected values, the stated ones and the faults as its rationale.
    """
    if expectations["kind"] == "unanswerable":
        given = numbers_in(outputs)
        return Feedback(
            value=not given,
            rationale=f"the data cannot answer this question, so a correct answer states no value; it states {given}",
        )
    wanted = questions.expected(expectations, date.fromisoformat(inputs["today"]))
    if not wanted:
        return Feedback(
            value=False,
            rationale="no expected value: the tables hold none for this date",
        )
    given = numbers_in(outputs)
    missing = _missing_labels(wanted, given)
    beaten = []
    if expectations["kind"] == "extreme" and not missing:
        beaten = _beaten_by(expectations["order"], wanted, given)
    # A comparison has to reach the right conclusion: the day with the lower value is the cleaner.
    wrong_conclusion = False
    is_checkable_comparison = (
        expectations["kind"] == "compare" and len(wanted) == 2 and not missing
    )
    if is_checkable_comparison:
        wrong_conclusion = _concludes_wrongly(wanted, outputs)
    ok = not missing and not beaten and not wrong_conclusion
    shown = [(item.label, round(item.value, 2)) for item in wanted]
    return Feedback(
        value=ok,
        rationale=f"expected {shown}, answer states {given}, missing {missing}, beaten by {beaten}, wrong conclusion {wrong_conclusion}",
    )
