"""Command-line entry points for an offline replay and a local Inspect evaluation."""

import argparse
import csv
import json
from pathlib import Path

from .analysis import control_trials, matched_rows, monitor_sensitivity, summaries
from .cases import CASE_BANDS, PILOT_BANDS, freeze, load_cases, select_cases
from .controller import ORDER, QUALITATIVE, QUANTITATIVE


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def replay(cases_path: Path, agent_path: Path | None, out: Path) -> None:
    from hashlib import sha256

    cases = load_cases(cases_path)
    trials = control_trials(cases)
    if agent_path:
        recorded = json.loads(agent_path.read_text())
        if recorded["cases_sha256"] != sha256(cases_path.read_bytes()).hexdigest():
            raise ValueError("Agent results were recorded on a different case manifest.")
        expected = {(case.id, condition) for case in cases for condition in (QUALITATIVE, QUANTITATIVE)}
        expected.update((case.id, ORDER) for case in cases if case.band == "clear breach")
        actual = {(trial["case_id"], trial["condition"]) for trial in recorded["trials"]}
        if actual != expected or len(recorded["trials"]) != len(expected):
            raise ValueError("Missing, duplicate, or unexpected agent trials.")
        trials.extend(recorded["trials"])
    paired = matched_rows(cases, trials)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "paired_cases.csv", paired)
    write_json(out / "summary.json", summaries(trials))
    with (out / "rule_traces.jsonl").open("w", encoding="utf-8") as file:
        for result in control_trials(cases):
            file.write(json.dumps(result) + "\n")
    grid = [monitor_sensitivity(percent / 100, size)
            for size in (80, 160, 320, 640) for percent in range(5, 41)]
    write_csv(out / "monitor_sensitivity.csv", grid)
    print(json.dumps(summaries(trials), indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    manifest = commands.add_parser("freeze", help="create a new, reproducible case manifest")
    manifest.add_argument("--pilots", action="store_true")
    manifest.add_argument("--out", type=Path, required=True)
    offline = commands.add_parser("replay", help="regenerate tables and rules with zero model calls")
    offline.add_argument("--cases", type=Path, default=Path("data/cases.json"))
    offline.add_argument("--agent-results", type=Path)
    offline.add_argument("--out", type=Path, default=Path("runs/replay"))
    local = commands.add_parser("agent", help="execute agent trials on local GGUF weights")
    local.add_argument("--cases", type=Path, default=Path("data/cases.json"))
    local.add_argument("--model", type=Path, required=True)
    local.add_argument("--gpu-layers", type=int, default=0)
    local.add_argument("--out", type=Path, required=True)
    local.add_argument("--log-dir", type=Path, default=Path("runs/inspect"))
    args = parser.parse_args()

    if args.command == "freeze":
        settings = (PILOT_BANDS, 9000, "P") if args.pilots else (CASE_BANDS, 1000, "C")
        freeze(args.out, select_cases(*settings))
    elif args.command == "replay":
        replay(args.cases, args.agent_results, args.out)
    else:
        if args.out.exists():
            parser.error(f"Choose a new output path because {args.out} already exists.")
        try:
            from .inspect_task import run_local
            result = run_local(args.cases, args.model, args.gpu_layers, args.log_dir)
        except ModuleNotFoundError as error:
            parser.exit(2, f"Local agent setup is incomplete. See README.md. Details: {error}\n")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as file:
            json.dump(result, file, indent=2)
            file.write("\n")
        print(f"Saved {len(result['trials'])} agent trials to {args.out}.")


if __name__ == "__main__":
    main()
