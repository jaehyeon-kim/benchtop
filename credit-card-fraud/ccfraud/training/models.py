"""What a training run takes and returns."""

from dataclasses import dataclass

from ccfraud.training import tune


@dataclass(frozen=True)
class Spec:
    """What to train on and how: the command line's arguments.

    Attributes:
        cutoff_day: The start of the week the model will score, counted from the start of the run.
        worse: Shuffles the training labels, to make a model that must fail the gate.
        trials: How many trials the study runs.
        promote: Makes the version the champion when it passes the gate, though there is a champion
            already. Without it a passing version waits as the challenger.
    """

    cutoff_day: int
    worse: bool = False
    trials: int = tune.TRIALS
    promote: bool = False


@dataclass(frozen=True)
class AlreadyTrained:
    """A run with the same cutoff, flags, training set and feedback was registered before.

    Attributes:
        run_id: The earlier run.
    """

    run_id: str


@dataclass(frozen=True)
class Trained:
    """What a training run found, and the version it registered.

    Attributes:
        run_id: The MLflow run.
        version: The registered model version.
        cutoff_day: The start of the week the model will score.
        last_block: The newest week the model trained on.
        rows: The training rows.
        frauds: The training rows labelled as fraud.
        snapshots: The Iceberg snapshot of each table that was read.
        kept: The features kept by mutual information.
        dropped: The features dropped by it.
        settings: The best trial's settings.
        by_weighting: The best value of the study for each class weighting.
        fold_ap: The average precision of each prequential fold, newest first.
        fold_cp: The CP@k of each prequential fold, newest first.
        ap: The gate model's average precision on the newest validation block.
        cp_at_k: Its CP@k on the same block.
        ap_all_features: Its average precision with the dropped features kept.
        cp_all_features: Its CP@k with the dropped features kept.
        brier_raw: The Brier score before calibration, on the last days of the block.
        brier_calibrated: The same after calibration.
        passed: Whether the version passed the gate.
        reason: Why it failed, or empty.
    """

    run_id: str
    version: str
    cutoff_day: int
    last_block: int
    rows: int
    frauds: int
    snapshots: dict[str, int]
    kept: list[str]
    dropped: list[str]
    settings: dict
    by_weighting: dict
    fold_ap: list[float]
    fold_cp: list[float]
    ap: float
    cp_at_k: float
    ap_all_features: float
    cp_all_features: float
    brier_raw: float
    brier_calibrated: float
    passed: bool
    reason: str
