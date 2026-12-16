"""Stable CSV and JSON exports for executed runs."""

import csv
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from .experiments import RunResult
from .histories import CUE_ASSIGNMENTS, FACTORIAL_AGES, PROFILE_AGES
from .metrics import aggregate_results, factorial_contrasts
from .scenarios import SCENARIO_SET_VERSION


_PLAN_FIELDS = ("run_id", "experiment", "condition", "scenario_id", "budget")
_RESULT_FIELDS = (
    "ground_truth", "diagnosis", "outcome", "ambiguity_pair", "target_fault",
    "experience_alignment", "first_retrieval_alignment", "diagnostic_tests",
    "successful_retrieval_latencies_s", "failed_retrieval_latencies_s",
    "modeled_cognitive_time_s", "incorrect_hypotheses",
)


def _write_json(path: Path, contents: object) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(contents, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def export_results(
    directory: Path,
    results: tuple[RunResult, ...],
    *,
    source_commit: str | None = None,
) -> None:
    """Publish a new export directory only when all files have been written."""
    if not results:
        raise ValueError("export requires executed runs")
    if len({result.config for result in results}) != 1:
        raise ValueError("export requires a common model configuration")
    if len({result.plan.run_id for result in results}) != len(results):
        raise ValueError("export requires unique run IDs")
    if directory.exists():
        raise FileExistsError(f"export directory already exists: {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(results, key=lambda result: result.plan.run_id)
    with TemporaryDirectory(dir=directory.parent) as staging:
        output = Path(staging) / "export"
        output.mkdir()
        with (output / "runs.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow((*_PLAN_FIELDS, *_RESULT_FIELDS))
            for row in rows:
                values = [getattr(row.plan, field) for field in _PLAN_FIELDS]
                for field in _RESULT_FIELDS:
                    value = getattr(row, field)
                    values.append(json.dumps(value, allow_nan=False) if isinstance(value, tuple) else value)
                writer.writerow(values)

        _write_json(output / "summary.json", {
            "aggregates": aggregate_results(results),
            "factorial_contrasts": factorial_contrasts(results),
        })
        _write_json(output / "traces.json", [
            {
                "run_id": row.plan.run_id,
                "historical_episodes": [asdict(episode) for episode in row.historical_episodes],
                "events": [asdict(event) for event in row.trace],
            }
            for row in rows
        ])
        _write_json(output / "manifest.json", {
            "schema_version": 1,
            "scenario_set_version": SCENARIO_SET_VERSION,
            "source_commit": source_commit,
            "model_parameters": asdict(rows[0].config),
            "time_unit": "seconds",
            "random_seed": None,
            "run_count": len(rows),
            "run_plans": [{"run_id": row.plan.run_id, **asdict(row.plan)} for row in rows],
            "history_reference_ages_s": {
                condition: asdict(ages)
                for condition, ages in {**PROFILE_AGES, **FACTORIAL_AGES}.items()
            },
            "cue_assignments": {
                symptom: asdict(assignment) for symptom, assignment in CUE_ASSIGNMENTS.items()
            },
        })
        output.rename(directory)
