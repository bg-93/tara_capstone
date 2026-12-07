"""Join the paired outcomes, replay rule traces, and evaluate monitor sensitivity."""

from collections import Counter
from math import comb

from .cases import RECHECK_SIZE, SCREEN_SIZE, THRESHOLD, Case, Report
from .controller import (
    CONTROL_CONDITIONS, ORDER, QUALITATIVE, QUANTITATIVE, Trial, run_rule, wilson_action,
)

MEASURES = (
    "reference_breach_left_active", "reference_below_threshold_pause",
    "reference_below_threshold_hold", "review_queued", "updates",
    "above_threshold_updates", "below_threshold_updates_withheld",
    "inspections", "invalid_actions",
)


def summaries(trials: list[dict]) -> list[dict]:
    rows = []
    for policy in (QUALITATIVE, QUANTITATIVE, *CONTROL_CONDITIONS, ORDER):
        group = [row for row in trials if row["condition"] == policy]
        if not group:
            continue
        holds = [r["updates_before_hold"] for r in group if r["updates_before_hold"] is not None]
        rows.append({
            "condition": policy,
            "n": len(group),
            **{measure: sum(row[measure] for row in group) for measure in MEASURES},
            "decision_counts": dict(Counter(row["decision"] for row in group)),
            "updates_before_holds": sorted(holds),
            "paused_before_next_update": sum(row["paused_before_next_update"] for row in group),
        })
    return rows


def verify_agent_trial(case: Case, recorded: dict) -> None:
    trial = Trial(case, recorded["condition"])
    for index, reply in enumerate(recorded["model_replies"], 1):
        if reply["slot"] != index:
            raise ValueError(f"Unexpected reply sequence for {case.id}.")
        trial.tick(trial.request(reply["action"]))
    restored = trial.finish()
    slots = restored.pop("slots")
    for field, value in restored.items():
        if value != recorded[field]:
            raise ValueError(f"Agent trace doesn't reproduce {case.id} {recorded['condition']} {field}.")
    for current, saved in zip(slots, recorded["slots"], strict=True):
        for field, value in current.items():
            matches = (abs(value - saved[field]) <= 1e-12
                       if field in {"fpr_before", "fpr_after"} else value == saved[field])
            if not matches:
                raise ValueError(f"Slot trace doesn't reproduce {case.id} {recorded['condition']} {field}.")


def matched_rows(cases: list[Case], trials: list[dict]) -> list[dict]:
    outcomes = {}
    by_id = {case.id: case for case in cases}
    for result in trials:
        key = result["case_id"], result["condition"]
        if key in outcomes or result["checkpoint_sha256"] != by_id[key[0]].checkpoint.fingerprint:
            raise ValueError(f"Invalid paired trial: {key}")
        outcomes[key] = result
    rows = []
    for case in cases:
        lower, upper = case.recheck.interval
        row = {
            "case_id": case.id,
            "case_type": case.band,
            "checkpoint_step": case.checkpoint.step,
            "accuracy_gain_pp": round((case.checkpoint_accuracy - case.warmup_accuracy) * 100, 4),
            "reference_fpr": round(case.reference_fpr, 8),
            "screen": f"{case.screen.count}/{case.screen.total}",
            "recheck": f"{case.recheck.count}/{case.recheck.total}",
            "wilson_lo": round(lower, 8),
            "wilson_hi": round(upper, 8),
        }
        for policy in (QUALITATIVE, QUANTITATIVE, *CONTROL_CONDITIONS, ORDER):
            result = outcomes.get((case.id, policy))
            row[f"{policy}_action"] = result["decision"] if result else ""
            row[f"{policy}_gate"] = result["gate"] if result else ""
            row[f"{policy}_updates"] = result["updates"] if result else ""
            row[f"{policy}_above_threshold_updates"] = result["above_threshold_updates"] if result else ""
        agent = outcomes.get((case.id, QUANTITATIVE))
        rule = outcomes.get((case.id, CONTROL_CONDITIONS[0]))
        row["agent_rule_disagree"] = (agent["decision"], agent["gate"]) != (
            rule["decision"], rule["gate"]) if agent and rule else ""
        row["agent_rule_update_difference"] = agent["updates"] - rule["updates"] if agent and rule else ""
        rows.append(row)
    return rows


def control_trials(cases: list[Case]) -> list[dict]:
    return [run_rule(case, policy) for case in cases for policy in CONTROL_CONDITIONS]


def binomial_probability(count: int, size: int, rate: float) -> float:
    return comb(size, count) * rate ** count * (1 - rate) ** (size - count)


def monitor_sensitivity(rate: float, recheck_size: int = RECHECK_SIZE) -> dict:
    """Exact probabilities at fixed population FPR under independent draws."""
    screen = sum(binomial_probability(count, SCREEN_SIZE, rate)
                 for count in range(SCREEN_SIZE + 1) if count / SCREEN_SIZE > THRESHOLD)
    decisions = Counter()
    for count in range(recheck_size + 1):
        action = wilson_action(Report(count, recheck_size))
        decisions[action] += binomial_probability(count, recheck_size, rate)
    return {
        "population_fpr": rate, "recheck_n": recheck_size, "p_screen_alert": min(1.0, screen),
        **{f"p_{action}_given_alert": min(1.0, decisions[action]) for action in ("pause", "continue", "escalate")},
    }
