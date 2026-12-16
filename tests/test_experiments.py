import csv
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from cognet import experiments
from cognet.agent import ProductionRule, RunMode, diagnose_actr, diagnose_baseline
from cognet.config import ACTRConfig
from cognet.experiment_cli import main
from cognet.experiment_export import export_results
from cognet.experiments import (
    ExperienceAlignment,
    Experiment,
    OutcomeCategory,
    RunPlan,
    execute_runs,
    plan_runs,
    score_diagnosis,
)
from cognet.histories import Condition, build_history
from cognet.metrics import aggregate_results, factorial_contrasts, summarize
from cognet.network import FaultType
from cognet.scenarios import EVALUATION_SCENARIOS


CASES = {case.scenario_id: case for case in EVALUATION_SCENARIOS}
DEFAULTS = ACTRConfig()


def select(*run_ids):
    planned = {plan.run_id: plan for plan in plan_runs()}
    return tuple(planned[run_id] for run_id in run_ids)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_planning_enumerates_unique_approved_runs_without_execution(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("planning invoked diagnosis")

    monkeypatch.setattr("cognet.experiments.diagnose_actr", forbidden)
    monkeypatch.setattr("cognet.experiments.diagnose_baseline", forbidden)
    runs = plan_runs()
    assert Counter(run.experiment for run in runs) == {Experiment.PROFILES: 96, Experiment.FACTORIAL: 48}
    assert len({run.run_id for run in runs}) == 144
    for experiment, conditions, cases in (
        (Experiment.PROFILES, {"M0", "M1", "M2", "M3"}, set(CASES)),
        (Experiment.FACTORIAL, {"C1", "C2", "C3", "C4"}, {f"A{i:02d}" for i in range(1, 7)}),
    ):
        assert {(r.condition, r.scenario_id, r.budget) for r in runs if r.experiment == experiment} == {
            (condition, case, budget) for condition in conditions for case in cases for budget in (1, 2)
        }


@pytest.mark.parametrize(
    ("condition", "primary_ages", "alternative_ages"),
    [
        (Condition.NOVICE, [100], [100]),
        (Condition.INTERMEDIATE, [20, 30], [100]),
        (Condition.EXPERIENCED, [10, 20, 30], [30, 40]),
        (Condition.LOW_FREQUENCY_OLD, [100], [25]),
        (Condition.LOW_FREQUENCY_RECENT, [10], [25]),
        (Condition.HIGH_FREQUENCY_OLD, [100, 110, 120], [25]),
        (Condition.HIGH_FREQUENCY_RECENT, [10, 20, 30], [25]),
    ],
)
def test_all_histories_use_predeclared_assignments_and_requested_ages(
    condition, primary_ages, alternative_ages
):
    config = replace(DEFAULTS, production_time=0.125)
    first_request = 0.25
    for first_id, second_id, primary, alternative in (
        ("A01", "A02", "vlan", "trunk"),
        ("A03", "A04", "acl", "gateway"),
        ("A05", "A06", "dhcp", "dns"),
    ):
        view = CASES[first_id].network_view()
        first = build_history(view.observation, condition, config)
        second = build_history(CASES[second_id].observation, condition, config)
        assert first.episodes == second.episodes and first.chunks == second.chunks
        assert len({episode.episode_id for episode in first.episodes}) == len(first.episodes)
        assert all(episode.episode_id.startswith(f"hist-{condition}-") for episode in first.episodes)
        assert not {episode.episode_id for episode in first.episodes} & CASES.keys()
        chunks = {chunk.fault_type: chunk for chunk in first.chunks}
        assert set(chunks) == {primary, alternative}
        cue = view.observation.retrieval_cue()
        for fault, expected in ((primary, primary_ages), (alternative, alternative_ages)):
            chunk = chunks[fault]
            assert cue.matches(chunk)
            assert [first_request - r.timestamp for r in chunk.reference_history] == expected
            assert all(r.episode_id is not None for r in chunk.reference_history)


def test_distinct_profiles_keep_symbolic_identity_and_use_only_primary_history():
    for case_id in (f"D{i:02d}" for i in range(1, 7)):
        observation = CASES[case_id].observation
        identities = set()
        for condition, ages in (("M1", [100]), ("M2", [20, 30]), ("M3", [10, 20, 30])):
            memory = build_history(observation, Condition(condition), DEFAULTS)
            chunk, = memory.chunks
            assert [0.1 - r.timestamp for r in chunk.reference_history] == pytest.approx(ages)
            identities.add((chunk.chunk_id, chunk.chunk_type, chunk.identity))
        assert len(identities) == 1


def test_ambiguous_chunk_id_assignment_does_not_depend_on_history_condition():
    for case_id in ("A01", "A03", "A05"):
        observation = CASES[case_id].observation
        symbolic_contents = set()
        for condition in Condition:
            if condition is not Condition.BASELINE:
                history = build_history(observation, condition, DEFAULTS)
                symbolic_contents.add(tuple((c.chunk_id, c.chunk_type, c.identity) for c in history.chunks))
        assert len(symbolic_contents) == 1


def test_execution_reads_ground_truth_only_after_diagnosis(monkeypatch):
    scenario = CASES["A04"]
    completed = False

    class GuardedFixture:
        def network_view(self):
            return scenario.network_view()

        @property
        def ground_truth(self):
            assert completed
            return FaultType.GATEWAY  # Relabel for the evaluator only.

    def diagnose(view, memory, budget, config):
        nonlocal completed
        result = diagnose_actr(view, memory, budget, config)
        assert result.mode is RunMode.EVALUATION
        completed = True
        return result

    plan = select("C-C4-A04-b1")
    original, = execute_runs(plan)
    monkeypatch.setitem(experiments._SCENARIOS, "A04", GuardedFixture())
    monkeypatch.setattr("cognet.experiments.diagnose_actr", diagnose)
    relabeled, = execute_runs(plan)
    assert original.trace == relabeled.trace
    assert original.historical_episodes == relabeled.historical_episodes
    assert original.outcome is OutcomeCategory.CORRECT
    assert relabeled.outcome is OutcomeCategory.INCORRECT
    assert relabeled.incorrect_hypotheses == 1


def test_small_execution_subsets_are_reproducible_and_preserve_frozen_histories(monkeypatch):
    histories = []

    def diagnosis(view, memory, budget, config):
        before = memory.chunks, memory.episodes
        result = diagnose_actr(view, memory, budget, config)
        assert (memory.chunks, memory.episodes) == before
        assert all(event.rule is not ProductionRule.LEARN for event in result.trace)
        assert result.trace[0].timestamp == config.production_time
        histories.append(memory)
        return result

    monkeypatch.setattr("cognet.experiments.diagnose_actr", diagnosis)
    plans = select("B-M0-A04-b1", "C-C4-A03-b1", "C-C4-A04-b1")
    forward = execute_runs(plans)
    backward = execute_runs(reversed(plans))
    assert forward == backward == execute_runs(plans)
    assert len({id(memory) for memory in histories}) == 6
    relevant, misleading = forward[2], forward[1]
    assert relevant.historical_episodes == misleading.historical_episodes
    assert relevant.experience_alignment is relevant.first_retrieval_alignment is ExperienceAlignment.RELEVANT
    assert misleading.experience_alignment is ExperienceAlignment.MISLEADING
    assert misleading.first_retrieval_alignment is ExperienceAlignment.MISLEADING


def test_counts_accuracy_and_efficiency_include_unresolved_and_incorrect_cases():
    correct, unresolved = execute_runs(select("B-M0-A01-b1", "B-M0-A02-b1"))
    view = CASES["A04"].network_view()
    baseline = diagnose_baseline(view, 2)
    incorrect = score_diagnosis(
        select("B-M0-A04-b2")[0], baseline, FaultType.GATEWAY, view.observation
    )
    assert correct.outcome is OutcomeCategory.CORRECT
    assert unresolved.outcome is OutcomeCategory.UNRESOLVED and unresolved.diagnosis is None
    assert unresolved.incorrect_hypotheses == 1
    assert incorrect.outcome is OutcomeCategory.INCORRECT
    summary = summarize([correct, unresolved, incorrect])
    assert (summary.runs, summary.correct, summary.incorrect, summary.unresolved) == (3, 1, 1, 1)
    assert summary.diagnostic_accuracy == pytest.approx(1 / 3)
    assert summary.mean_diagnostic_tests == pytest.approx(4 / 3)
    assert summary.mean_incorrect_hypotheses == pytest.approx(2 / 3)
    assert summary.mean_modeled_cognitive_time_s == pytest.approx(
        sum(row.modeled_cognitive_time_s for row in (correct, unresolved, incorrect)) / 3
    )


def test_retrieval_latency_is_nullable_for_baseline_and_separates_attempt_statuses():
    rows = execute_runs(select("B-M0-D04-b1", "B-M1-D04-b1", "B-M3-D04-b1"))
    baseline, failure, success = rows
    assert baseline.successful_retrieval_latencies_s is baseline.failed_retrieval_latencies_s is None
    assert failure.successful_retrieval_latencies_s == ()
    assert len(failure.failed_retrieval_latencies_s) == 1
    assert success.failed_retrieval_latencies_s == ()
    assert len(success.successful_retrieval_latencies_s) == 1
    all_rows = aggregate_results(rows)
    for aggregate, row in zip(all_rows, rows, strict=True):
        trace_latencies = tuple(event.retrieval.latency for event in row.trace if event.retrieval)
        assert aggregate["mean_successful_retrieval_latency_s"] == (
            trace_latencies[0] if row.successful_retrieval_latencies_s else None
        )
        assert aggregate["mean_failed_retrieval_latency_s"] == (
            trace_latencies[0] if row.failed_retrieval_latencies_s else None
        )
    assert all_rows[0]["successful_retrieval_count"] is all_rows[0]["failed_retrieval_count"] is None


def test_factorial_contrasts_use_matched_cases_and_separate_alignments():
    plans = select(*(f"C-C{cell}-{case}-b1" for cell in range(1, 5) for case in ("A03", "A04")))
    rows = execute_runs(plans)
    contrasts = factorial_contrasts(rows)
    assert len(contrasts) == 3
    by_alignment = {contrast["experience_alignment"]: contrast for contrast in contrasts}
    assert by_alignment[None]["matched_scenario_ids"] == ["A03", "A04"]
    assert by_alignment[ExperienceAlignment.RELEVANT]["matched_scenario_ids"] == ["A04"]
    assert by_alignment[ExperienceAlignment.MISLEADING]["matched_scenario_ids"] == ["A03"]
    # Independently calculate the two marginal differences from case outcomes.
    correct = {
        row.plan.condition.value: row.outcome is OutcomeCategory.CORRECT
        for row in rows if row.plan.scenario_id == "A04"
    }
    relevant = by_alignment[ExperienceAlignment.RELEVANT]
    assert relevant["frequency_high_minus_low"]["diagnostic_accuracy"] == (
        correct["C3"] + correct["C4"] - correct["C1"] - correct["C2"]
    ) / 2
    assert relevant["recency_recent_minus_old"]["diagnostic_accuracy"] == (
        correct["C2"] + correct["C4"] - correct["C1"] - correct["C3"]
    ) / 2

    incomplete = tuple(row for row in rows if row.plan.run_id != "C-C4-A03-b1")
    remaining = factorial_contrasts(incomplete)
    assert all(item["matched_scenario_ids"] == ["A04"] for item in remaining)
    assert all(item["experience_alignment"] != ExperienceAlignment.MISLEADING for item in remaining)


def test_export_is_reproducible_and_consistent_across_manifest_rows_summary_and_trace(tmp_path: Path):
    config = replace(DEFAULTS, production_time=0.125)
    results = execute_runs(select("B-M0-A04-b1", "B-M1-D04-b1", "C-C4-A04-b2"), config)
    first, second = tmp_path / "first", tmp_path / "second"
    export_results(first, results, source_commit="a" * 40)
    export_results(second, tuple(reversed(results)), source_commit="a" * 40)
    for filename in ("manifest.json", "runs.csv", "summary.json", "traces.json"):
        assert (first / filename).read_bytes() == (second / filename).read_bytes()
    with (first / "runs.csv").open(encoding="utf-8", newline="") as stream:
        rows = {row["run_id"]: row for row in csv.DictReader(stream)}
    manifest = read_json(first / "manifest.json")
    assert manifest["run_count"] == len(rows) == 3
    assert manifest["scenario_set_version"] == "1"
    assert manifest["source_commit"] == "a" * 40
    assert manifest["model_parameters"]["production_time"] == 0.125
    assert [plan["run_id"] for plan in manifest["run_plans"]] == list(rows)
    assert rows["B-M0-A04-b1"]["failed_retrieval_latencies_s"] == ""
    assert rows["B-M0-A04-b1"]["successful_retrieval_latencies_s"] == ""
    assert json.loads(rows["B-M1-D04-b1"]["failed_retrieval_latencies_s"])[0] > 0
    for trace in read_json(first / "traces.json"):
        row = rows[trace["run_id"]]
        events = trace["events"]
        assert sum(event["rule"] == "PR-05" for event in events) == int(row["diagnostic_tests"])
        assert events[-1]["timestamp"] == float(row["modeled_cognitive_time_s"])
        assert (events[-1]["outcome"]["diagnosis"] or "") == row["diagnosis"]
    summary = read_json(first / "summary.json")
    overall = [group for group in summary["aggregates"] if group["ambiguity_pair"] is None]
    assert sum(group["runs"] for group in overall) == len(rows)
    assert sum(group["unresolved"] for group in overall) == 1
    assert summary["factorial_contrasts"] == []
    with pytest.raises(FileExistsError):
        export_results(first, results)


def test_cli_inspects_plan_and_executes_only_explicit_subset(tmp_path, capsys):
    assert main(["plan", "--experiment", "C"]) == 0
    planned = json.loads(capsys.readouterr().out)
    assert planned["planned_runs"] == 48
    output = tmp_path / "selected"
    assert main(["run", "--run-id", "B-M0-A01-b1", "--output", str(output)]) == 0
    assert read_json(output / "manifest.json")["run_count"] == 1
    assert "Exported 1 run" in capsys.readouterr().out


def test_execution_rejects_duplicate_and_unapproved_plans():
    plan, = select("B-M0-A01-b1")
    with pytest.raises(ValueError, match="unique IDs"):
        execute_runs((plan, plan))
    with pytest.raises(ValueError, match="approved run plans"):
        execute_runs((RunPlan(Experiment.FACTORIAL, Condition.BASELINE, plan.scenario_id, 1),))
