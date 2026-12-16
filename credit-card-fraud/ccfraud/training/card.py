"""The model card: a short description of a version that goes with it in the registry."""

from ccfraud.core import config
from ccfraud.training.models import Trained


def model_card(run: Trained) -> str:
    """Returns the model card, a short description of the version that goes with it in the registry.

    Args:
        run: What the run found.
    """
    folds = ", ".join(
        f"AP {a:.3f} and CP@k {c:.3f}" for a, c in zip(run.fold_ap, run.fold_cp)
    )
    status = "passed" if run.passed else "failed"
    return "\n".join(
        [
            "# Fraud model",
            "",
            "Scores a card transaction with the probability that it is fraud. Cards are ranked by their highest score each day.",
            "",
            "## Data",
            "",
            f"- Weeks 0 to {run.last_block} with the feedback known at day {run.cutoff_day}: {run.rows} rows, {run.frauds} frauds. Week {run.last_block + 1} is the delay block.",
            f"- Feature service: {config.FEATURE_SERVICE}. Iceberg snapshots: {run.snapshots}.",
            "",
            "## Method",
            "",
            f"- Features kept by mutual information: {run.kept}. Dropped: {run.dropped or 'none'}.",
            f"- Best trial settings: {run.settings}.",
            "- Isotonic calibration on the out-of-fold scores of the validation blocks.",
            "",
            "## Results",
            "",
            f"- Prequential folds, newest first: {folds}.",
            f"- Gate block (week {run.last_block}, a model that has not seen it): AP {run.ap:.3f}, CP@k {run.cp_at_k:.3f}.",
            f"- With the dropped features kept: AP {run.ap_all_features:.3f}, CP@k {run.cp_all_features:.3f}.",
            f"- Brier score {run.brier_raw:.4f} before calibration and {run.brier_calibrated:.4f} after, on the last days of the block.",
            "",
            "## Validation",
            "",
            f"- Gate against the champion: {status}. {run.reason}",
            "",
        ]
    )
