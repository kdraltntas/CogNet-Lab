"""Descriptive metrics and matched factorial contrasts."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from statistics import fmean

from .experiments import ExperienceAlignment, Experiment, OutcomeCategory, RunResult
from .histories import FACTORIAL_AGES, AmbiguityPair, Condition


@dataclass(frozen=True, slots=True)
class Summary:
    runs: int
    correct: int
    incorrect: int
    unresolved: int
    diagnostic_accuracy: float
    mean_diagnostic_tests: float
    mean_modeled_cognitive_time_s: float
    mean_incorrect_hypotheses: float
    successful_retrieval_count: int | None
    failed_retrieval_count: int | None
    mean_successful_retrieval_latency_s: float | None
    mean_failed_retrieval_latency_s: float | None


def summarize(rows: list[RunResult]) -> Summary:
    """Summarize all runs; latency means use events within each status."""
    counts = Counter(row.outcome for row in rows)
    has_retrieval = any(row.successful_retrieval_latencies_s is not None for row in rows)
    successes = [latency for row in rows for latency in row.successful_retrieval_latencies_s or ()]
    failures = [latency for row in rows for latency in row.failed_retrieval_latencies_s or ()]
    return Summary(
        runs=len(rows),
        correct=counts[OutcomeCategory.CORRECT],
        incorrect=counts[OutcomeCategory.INCORRECT],
        unresolved=counts[OutcomeCategory.UNRESOLVED],
        diagnostic_accuracy=counts[OutcomeCategory.CORRECT] / len(rows),
        mean_diagnostic_tests=fmean(row.diagnostic_tests for row in rows),
        mean_modeled_cognitive_time_s=fmean(row.modeled_cognitive_time_s for row in rows),
        mean_incorrect_hypotheses=fmean(row.incorrect_hypotheses for row in rows),
        successful_retrieval_count=len(successes) if has_retrieval else None,
        failed_retrieval_count=len(failures) if has_retrieval else None,
        mean_successful_retrieval_latency_s=fmean(successes) if successes else None,
        mean_failed_retrieval_latency_s=fmean(failures) if failures else None,
    )


def aggregate_results(results: tuple[RunResult, ...]) -> list[dict]:
    """Group by condition and budget, and by ambiguity pair and alignment."""
    groups = defaultdict(list)
    for row in sorted(results, key=lambda row: row.plan.run_id):
        key = (row.plan.experiment, row.plan.condition, row.plan.budget)
        groups[(*key, None, None)].append(row)
        if row.ambiguity_pair is not None:
            groups[(*key, row.ambiguity_pair, None)].append(row)
            if row.experience_alignment is not None:
                groups[(*key, row.ambiguity_pair, row.experience_alignment)].append(row)

    return [
        {
            "experiment": experiment,
            "condition": condition,
            "budget": budget,
            "ambiguity_pair": pair,
            "experience_alignment": alignment,
            **asdict(summarize(rows)),
        }
        for (experiment, condition, budget, pair, alignment), rows in groups.items()
    ]


_CONTRAST_METRICS = (
    "diagnostic_accuracy",
    "mean_diagnostic_tests",
    "mean_modeled_cognitive_time_s",
    "mean_incorrect_hypotheses",
    "mean_successful_retrieval_latency_s",
    "mean_failed_retrieval_latency_s",
)


def factorial_contrasts(results: tuple[RunResult, ...]) -> list[dict]:
    """Compute high-minus-low differences using cases present in all four cells."""
    cells: dict[tuple[AmbiguityPair, int, ExperienceAlignment | None],
                dict[Condition, dict[str, RunResult]]] = defaultdict(lambda: defaultdict(dict))
    for row in sorted(results, key=lambda row: row.plan.run_id):
        if row.plan.experiment is not Experiment.FACTORIAL or row.ambiguity_pair is None:
            continue
        for alignment in (None, row.experience_alignment):
            cells[(row.ambiguity_pair, row.plan.budget, alignment)][row.plan.condition][
                row.plan.scenario_id
            ] = row

    contrasts = []
    for (pair, budget, alignment), conditions in cells.items():
        case_sets = [set(conditions[cell]) for cell in FACTORIAL_AGES]
        matched_cases = sorted(set.intersection(*case_sets))
        if not matched_cases:
            continue
        low_old, low_recent, high_old, high_recent = [
            asdict(summarize([conditions[cell][case_id] for case_id in matched_cases]))
            for cell in FACTORIAL_AGES
        ]
        frequency, recency = {}, {}
        for metric in _CONTRAST_METRICS:
            a, b, c, d = (summary[metric] for summary in (low_old, low_recent, high_old, high_recent))
            if None in (a, b, c, d):
                frequency[metric] = recency[metric] = None
            else:
                frequency[metric] = fmean([c - a, d - b])
                recency[metric] = fmean([b - a, d - c])
        contrasts.append({
            "ambiguity_pair": pair,
            "budget": budget,
            "experience_alignment": alignment,
            "matched_scenario_ids": matched_cases,
            "frequency_high_minus_low": frequency,
            "recency_recent_minus_old": recency,
        })
    return contrasts
