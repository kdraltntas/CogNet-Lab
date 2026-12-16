"""Inspect the plan or explicitly execute selected CogNet Lab experiments."""

import argparse
import json
import subprocess
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .experiment_export import export_results
from .experiments import Experiment, execute_runs, plan_runs
from .scenarios import SCENARIO_SET_VERSION


def _source_commit() -> str | None:
    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists() or not (root / "pyproject.toml").is_file():
        return None
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="Print planned runs without executing them.")
    run = commands.add_parser("run", help="Execute the selected runs and export their results.")
    for command in (plan, run):
        command.add_argument("--experiment", choices=list(Experiment), help="Select Experiment B or C.")
        command.add_argument("--run-id", action="append", help="Select a specific run ID. Repeat as needed.")
    run.add_argument("--output", type=Path, required=True, help="New export directory.")
    args = parser.parse_args(argv)

    selected = tuple(
        row for row in plan_runs()
        if args.experiment is None or args.experiment == row.experiment
    )
    if args.run_id:
        unknown = set(args.run_id) - {row.run_id for row in selected}
        if unknown:
            parser.error(f"unknown run IDs for this selection: {', '.join(sorted(unknown))}")
        selected = tuple(row for row in selected if row.run_id in args.run_id)

    if args.command == "plan":
        print(json.dumps({
            "scenario_set_version": SCENARIO_SET_VERSION,
            "planned_runs": len(selected),
            "experiments": Counter(row.experiment for row in selected),
            "runs": [{"run_id": row.run_id, **asdict(row)} for row in selected],
        }, indent=2))
    else:
        if args.output.exists():
            parser.error(f"export directory already exists: {args.output}")
        try:
            export_results(args.output, execute_runs(selected), source_commit=_source_commit())
        except (OSError, ValueError) as error:
            parser.error(str(error))
        unit = "run" if len(selected) == 1 else "runs"
        print(f"Exported {len(selected)} {unit} to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
