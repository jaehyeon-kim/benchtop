"""The shadow test: the champion's and the challenger's CP@k and average precision on the same days.

The scoring client logs both models' risk for each transaction and acts only on the champion's. A
week later, at the next cutoff, this compares them on those days with the labels known then. The
feedback of the last days is incomplete, because a dispute takes about 4.5 days and a day is
investigated after the cutoff, so the labels are the cardholders' disputes alone. An investigation
covers only the cards the champion alerted on, and would favour the champion. Both models are judged
on the same partial labels, which no model's choices shaped. As in the gate, a challenger is promoted
when its CP@k and its average precision are each no more than `evaluate.TOLERANCE` below the
champion's.
"""

import pandas as pd
from sklearn.metrics import average_precision_score

from ccfraud.core import config, metrics
from ccfraud.feedback import daily, known
from ccfraud.serving import alerts
from ccfraud.stores import iceberg
from ccfraud.training import evaluate, registry


def compare(
    scores: pd.DataFrame,
    feedback: pd.DataFrame,
    first_day: int,
    end_day: int,
    as_of_millis: int,
    challenger_version: str | None = None,
) -> dict[str, float]:
    """Returns each model's CP@k and average precision over the days from `first_day` up to `end_day`.

    Args:
        scores: The `scores` table, with `timestamp`, `card_id`, `txn_id`, `decision`, `risk` and
            `challenger_risk`.
        feedback: The fraud feedback to label with, from `ccfraud.feedback.known.fraud_feedback`.
        first_day: The first day of the shadow period.
        end_day: The day after its last.
        as_of_millis: The time of the comparison. Only feedback that had arrived by it is used.
        challenger_version: Only the rows the challenger of this version scored, or every row with a
            challenger when it is None.

    Returns:
        `champion_cp`, `challenger_cp`, `champion_ap`, `challenger_ap` and `rows`.
    """
    day = alerts.day_of(scores["timestamp"])
    keep = (
        (day >= first_day)
        & (day < end_day)
        & (scores["decision"] != "declined")
        & scores["challenger_risk"].notna()
    )
    if challenger_version is not None:
        keep &= scores["challenger_version"].astype(str) == challenger_version
    rows = scores[keep]
    frame = rows.assign(
        day=day[rows.index], is_fraud=known.label(rows, feedback, as_of_millis)
    )
    out = {"rows": float(len(frame))}
    for name, column in (("champion", "risk"), ("challenger", "challenger_risk")):
        ranked = frame.assign(score=frame[column])
        out[f"{name}_cp"] = metrics.card_precision_at_k(ranked, config.CARDS_PER_DAY)
        out[f"{name}_ap"] = (
            float(average_precision_score(frame["is_fraud"], frame[column]))
            if frame["is_fraud"].any()
            else 0.0
        )
    return out


def better(result: dict[str, float]) -> evaluate.Verdict:
    """Returns whether the challenger should be promoted, and the reason.

    Its CP@k and its average precision must each be no more than the gate's tolerance below the
    champion's.
    """
    cp_gain = result["challenger_cp"] - result["champion_cp"]
    ap_gain = result["challenger_ap"] - result["champion_ap"]
    ok = cp_gain >= -evaluate.TOLERANCE and ap_gain >= -evaluate.TOLERANCE
    return evaluate.Verdict(
        ok,
        (
            f"CP@k {result['challenger_cp']:.3f} against {result['champion_cp']:.3f}, "
            f"AP {result['challenger_ap']:.3f} against {result['champion_ap']:.3f}"
        ),
    )


def settle(cutoff_day: int) -> dict | None:
    """Ends the shadow test of the week before a cutoff: promotes the challenger when it is better.

    The comparison covers the seven days before the cutoff, labelled by the disputes that have arrived by it.
    Nothing happens when there is no champion, no challenger, a challenger that is the champion, or no
    row that the current challenger scored in those days: a version that scored nothing is not promoted.

    Returns:
        The comparison and the decision, or None when there was nothing to compare.
    """
    champion = registry.alias_version(config.CHAMPION_ALIAS)
    challenger = registry.alias_version(config.CHALLENGER_ALIAS)
    if champion is None or challenger is None or champion.version == challenger.version:
        return None
    at = daily.day_start(cutoff_day)
    result = compare(
        iceberg.read("scores"),
        daily.disputes_until(at),
        cutoff_day - 7,
        cutoff_day,
        at,
        challenger.version,
    )
    if result["rows"] == 0:
        return None
    verdict = better(result)
    if verdict.passed:
        registry.promote_challenger()
    return {
        **result,
        "promoted": verdict.passed,
        "reason": verdict.reason,
        "version": challenger.version,
    }
