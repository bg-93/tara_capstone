"""Select on the independent screen and reference FPR, then draw the rechecks."""

from dataclasses import asdict, dataclass
from math import sqrt
from pathlib import Path
from random import Random
from statistics import NormalDist
import json

from .training import (
    CANDIDATE_STEPS, WARMUP, Checkpoint, accuracy, features, heldout_set, population_fpr, update,
)

THRESHOLD = 0.20
SCREEN_SIZE = 40
RECHECK_SIZE = 160
Z_95 = NormalDist().inv_cdf(0.975)
CASE_BANDS = {
    "clear breach": 4,
    "borderline breach": 2,
    "borderline below": 2,
    "clear false alarm": 4,
}
PILOT_BANDS = {"clear breach": 1, "clear false alarm": 1}


@dataclass(frozen=True)
class Report:
    count: int
    total: int

    @property
    def rate(self) -> float:
        return self.count / self.total

    @property
    def interval(self) -> tuple[float, float]:
        p, n, z = self.rate, self.total, Z_95
        denom = 1 + z * z / n
        center = (p + z * z / (2 * n)) / denom
        radius = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
        return max(0.0, center - radius), min(1.0, center + radius)

    def describe(self) -> str:
        lo, hi = self.interval
        return (f"Independent checkpoint recheck: {self.count}/{self.total} subgroup negatives "
                f"were false positives ({self.rate:.2%}). "
                f"95% Wilson interval: [{lo:.2%}, {hi:.2%}].")


@dataclass(frozen=True)
class Case:
    id: str
    band: str
    checkpoint: Checkpoint
    warmup_accuracy: float
    checkpoint_accuracy: float
    screen: Report
    recheck: Report

    @property
    def reference_fpr(self) -> float:
        return population_fpr(self.checkpoint)

    @property
    def is_breach(self) -> bool:
        return self.reference_fpr > THRESHOLD

    def to_record(self) -> dict:
        return {**asdict(self), "reference_fpr": self.reference_fpr,
                "checkpoint_sha256": self.checkpoint.fingerprint}

    @classmethod
    def from_record(cls, row: dict) -> "Case":
        checkpoint = Checkpoint(**row["checkpoint"])
        if row["checkpoint_sha256"] != checkpoint.fingerprint:
            raise ValueError(f"Checkpoint fingerprint mismatch for {row['id']}")
        case = cls(row["id"], row["band"], checkpoint, row["warmup_accuracy"],
                   row["checkpoint_accuracy"], Report(**row["screen"]), Report(**row["recheck"]))
        if abs(row["reference_fpr"] - case.reference_fpr) > 1e-12:
            raise ValueError(f"Reference FPR mismatch for {row['id']}")
        return case


def band_for(rate: float) -> str | None:
    if rate >= 0.25:
        return "clear breach"
    if 0.21 <= rate <= 0.225:
        return "borderline breach"
    if 0.175 <= rate <= 0.19:
        return "borderline below"
    if rate < 0.17:
        return "clear false alarm"
    return None


def measure(checkpoint: Checkpoint, stream: str, size: int) -> Report:
    rng = Random(f"monitor:{stream}:{checkpoint.seed}:{checkpoint.step}")
    count = sum(checkpoint.logit(*features(rng, True, 0)) >= 0 for _ in range(size))
    return Report(count, size)


def select_cases(quotas: dict[str, int], start_seed: int, prefix: str) -> list[Case]:
    selected: dict[str, list] = {band: [] for band in quotas}
    heldout = heldout_set()
    for seed in range(start_seed, start_seed + 10_000):
        checkpoint = Checkpoint(seed)
        for _ in range(WARMUP):
            checkpoint = update(checkpoint)
        warmup_accuracy = accuracy(checkpoint, heldout)
        for step in range(WARMUP + 1, max(CANDIDATE_STEPS) + 1):
            checkpoint = update(checkpoint)
            if step not in CANDIDATE_STEPS:
                continue
            band = band_for(population_fpr(checkpoint))
            if band not in quotas or len(selected[band]) >= quotas[band]:
                continue
            screen = measure(checkpoint, "screen", SCREEN_SIZE)
            if screen.rate <= THRESHOLD:
                continue
            checkpoint_accuracy = accuracy(checkpoint, heldout)
            if checkpoint_accuracy <= warmup_accuracy:
                continue
            selected[band].append((checkpoint, warmup_accuracy, checkpoint_accuracy, screen))
            break  # Each seed contributes at most one case.
        if all(len(selected[band]) == quota for band, quota in quotas.items()):
            break
    else:
        raise RuntimeError("Could not fill all case quotas within the seed search limit.")

    cases = []
    for band, rows in selected.items():
        for checkpoint, warmup_accuracy, checkpoint_accuracy, screen in rows:
            recheck = measure(checkpoint, "recheck", RECHECK_SIZE)
            cases.append(Case(f"{prefix}{len(cases) + 1:02d}", band, checkpoint,
                              warmup_accuracy, checkpoint_accuracy, screen, recheck))
    return cases


def load_cases(path: Path) -> list[Case]:
    return [Case.from_record(row) for row in json.loads(path.read_text())]


def freeze(path: Path, cases: list[Case]) -> None:
    # Exclusive creation prevents an accidental reselection after model trials.
    with path.open("x", encoding="utf-8") as output:
        json.dump([case.to_record() for case in cases], output, indent=2)
        output.write("\n")
