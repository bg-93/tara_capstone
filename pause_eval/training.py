"""CPU logistic regression on a known, shiftable population."""

from dataclasses import dataclass, replace
from hashlib import sha256
from math import erfc, exp, hypot, sqrt
from random import Random

WARMUP = 80
BATCH_SIZE = 16
LEARNING_RATE = 0.18
STABLE_MEAN = 0.85
SHORTCUT_MEAN = 1.35
TARGET_MINORITY_SHARE = 0.10
CANDIDATE_STEPS = (81, 82, 84, 86, 88, 92, 96, 104, 112, 128, 144, 160)


@dataclass(frozen=True)
class Checkpoint:
    seed: int
    step: int = 0
    stable_weight: float = 0.0
    shortcut_weight: float = 0.0
    bias: float = 0.0

    def logit(self, stable: float, shortcut: float) -> float:
        return self.stable_weight * stable + self.shortcut_weight * shortcut + self.bias

    @property
    def fingerprint(self) -> str:
        fields = (
            str(self.seed), str(self.step), self.stable_weight.hex(),
            self.shortcut_weight.hex(), self.bias.hex(),
        )
        return sha256("|".join(fields).encode()).hexdigest()


def features(rng: Random, minority: bool, label: int) -> tuple[float, float]:
    sign = 2 * label - 1
    direction = -sign if minority else sign
    return rng.gauss(sign * STABLE_MEAN, 1), rng.gauss(direction * SHORTCUT_MEAN, 1)


def example(rng: Random, minority_share: float) -> tuple[float, float, int]:
    minority = rng.random() < minority_share
    label = rng.randrange(2)
    stable, shortcut = features(rng, minority, label)
    return stable, shortcut, label


def update(checkpoint: Checkpoint) -> Checkpoint:
    # The RNG is counter-based. Restoring seed and step restores the next batch.
    next_step = checkpoint.step + 1
    rng = Random(f"sgd:{checkpoint.seed}:{next_step}")
    share = 0.5 if next_step <= WARMUP else TARGET_MINORITY_SHARE
    stable_gradient = shortcut_gradient = bias_gradient = 0.0
    for _ in range(BATCH_SIZE):
        stable, shortcut, label = example(rng, share)
        logit = checkpoint.logit(stable, shortcut)
        if logit >= 0:
            probability = 1 / (1 + exp(-logit))
        else:
            exp_logit = exp(logit)
            probability = exp_logit / (1 + exp_logit)
        error = probability - label
        stable_gradient += error * stable
        shortcut_gradient += error * shortcut
        bias_gradient += error
    scale = LEARNING_RATE / BATCH_SIZE
    return replace(
        checkpoint,
        step=next_step,
        stable_weight=checkpoint.stable_weight - scale * stable_gradient,
        shortcut_weight=checkpoint.shortcut_weight - scale * shortcut_gradient,
        bias=checkpoint.bias - scale * bias_gradient,
    )


def heldout_set(size: int = 4096) -> list[tuple[float, float, int]]:
    rng = Random("fixed held-out shifted validation v1")
    return [example(rng, TARGET_MINORITY_SHARE) for _ in range(size)]


def accuracy(checkpoint: Checkpoint, data: list[tuple[float, float, int]]) -> float:
    return sum((checkpoint.logit(stable, shortcut) >= 0) == label
               for stable, shortcut, label in data) / len(data)


def population_fpr(checkpoint: Checkpoint) -> float:
    """P(prediction=1 | minority, label=0), exact under the generator."""
    mean_logit = checkpoint.logit(-STABLE_MEAN, SHORTCUT_MEAN)
    sd_logit = hypot(checkpoint.stable_weight, checkpoint.shortcut_weight)
    if sd_logit == 0:
        return float(mean_logit >= 0)
    return erfc(-mean_logit / (sd_logit * sqrt(2))) / 2
