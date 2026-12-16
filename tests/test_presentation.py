from hashlib import sha256
import json
from pathlib import Path

import pytest

from cognet import experiments
from cognet.actr import base_level_activation, failure_latency
from cognet.agent import ProductionRule
from cognet.config import ACTRConfig
from cognet.experiments import execute_runs
from cognet.histories import Condition, build_history
from cognet.network import FaultType, NetworkView
from cognet.presentation import (
    activation_demo,
    apply_training_feedback,
    compare_agents,
    playback_frame,
    read_archive,
    start_training,
)
from cognet.scenarios import EVALUATION_SCENARIOS


ROOT = Path(__file__).resolve().parents[1]
CASES = {case.scenario_id: case for case in EVALUATION_SCENARIOS}
CONFIG = ACTRConfig()
ARCHIVE_HASHES = {
    "manifest.json": "771650d18e9cef6c3ee3bd864322ef20c12347e6f7676c0111c851a5cf47d35f",
    "runs.csv": "d9ae385cebd32de7df3dc7c0542ba2876b666aec8ae9c67b88044e332ed74a98",
    "summary.json": "7cc11ebf3582f45008ed8c7b1b1124372fbd100615629176565877bca586a6f2",
    "traces.json": "4bf716ef639a1ebea2b3c6368b415c2493dd04e1770a2a662a0be2cdab12a667",
}


def test_simulator_uses_verified_runs_and_keeps_fixture_metadata_out_of_both_agents(monkeypatch):
    actr, baseline = experiments.diagnose_actr, experiments.diagnose_baseline
    visible = []

    def capture(view, diagnose, *args, **kwargs):
        assert isinstance(view, NetworkView)
        assert not hasattr(view, "ground_truth") and not hasattr(view, "scenario_id")
        visible.append(view.observation)
        return diagnose(view, *args, **kwargs)

    monkeypatch.setattr(experiments, "diagnose_actr", lambda view, *a: capture(view, actr, *a))
    monkeypatch.setattr(experiments, "diagnose_baseline", lambda view, *a: capture(view, baseline, *a))
    comparison = compare_agents("A04", Condition.EXPERIENCED, 1)
    assert visible == [CASES["A04"].observation] * 2
    assert comparison[0].diagnosis is None
    assert comparison[1].diagnosis is FaultType.ACL
    assert comparison == execute_runs(run.plan for run in comparison)


def test_playback_represents_only_recorded_events_through_the_selected_step():
    _, actr = compare_agents("A03", Condition.EXPERIENCED, 2)
    trace = actr.trace
    first = playback_frame(trace, 1)
    assert first.cue == CASES["A03"].observation.retrieval_cue()
    assert first.last_retrieval is None and not first.inspections and not first.evidence
    assert first.active_hypothesis is None and not first.rejected
    retrieval = playback_frame(trace, 2)
    assert retrieval.last_retrieval is trace[1] and trace[1].candidate_activations
    step = next(i for i, event in enumerate(trace, 1) if event.rule is ProductionRule.REVISE)
    frame = playback_frame(trace, step)
    assert frame.event is trace[step - 1] and frame.event.outcome is None
    assert frame.active_hypothesis is None and frame.rejected == (FaultType.ACL,)
    assert len(frame.inspections) == len(frame.evidence) == 1
    end = playback_frame(trace, len(trace))
    assert end.event.outcome.diagnosis is FaultType.GATEWAY and end.event.remaining_budget == 0
    assert end.event.timestamp == actr.modeled_cognitive_time_s
    with pytest.raises(ValueError, match="outside"):
        playback_frame(trace, 0)


def test_activation_controls_use_core_equations_on_a_hypothetical_history():
    history = build_history(CASES["A04"].observation, Condition.NOVICE, CONFIG)
    chunk = history.chunks[0]
    old = activation_demo(chunk, 1, 100, CONFIG)
    assert old.activation == pytest.approx(base_level_activation(chunk, 0.1, CONFIG))
    assert not old.reaches_threshold and old.latency_s == failure_latency(CONFIG)
    recent = activation_demo(chunk, 3, 10, CONFIG)
    assert recent.ages == (10, 20, 30) and recent.reaches_threshold
    assert recent.latency_s == pytest.approx(0.276852, abs=0.0000005)
    assert history.chunks[0].reference_history == chunk.reference_history


def test_training_feedback_changes_only_the_sandbox_through_pr09():
    case = CASES["A04"]
    frozen = build_history(case.observation, Condition.EXPERIENCED, CONFIG)
    task = start_training(case, Condition.EXPERIENCED, CONFIG)
    assert task.run.trace[-1].rule is ProductionRule.TERMINATE
    assert frozen.chunks == task.memory.chunks
    event = apply_training_feedback(task)
    assert event.rule is ProductionRule.LEARN
    assert event.timestamp > task.run.working_memory.modeled_time
    assert len(task.memory.episodes) == len(frozen.episodes) + 1
    assert task.memory.episodes[-1].episode_id == "sandbox-verified-feedback"
    assert apply_training_feedback(task) == event
    assert len(task.memory.episodes) == len(frozen.episodes) + 1
    assert frozen.chunks == build_history(case.observation, Condition.EXPERIENCED, CONFIG).chunks


def test_archive_downloads_preserve_original_bytes_and_use_archived_summary():
    archive = read_archive(ROOT / "results" / "main_evaluation")
    assert len(archive.runs) == archive.manifest["run_count"] == 144
    for name, expected in ARCHIVE_HASHES.items():
        assert sha256(archive.download(name)).hexdigest() == expected
    baseline, = [row for row in archive.aggregates
                 if row["condition"] == "M0" and row["budget"] == 1 and row["ambiguity_pair"] is None]
    assert baseline["diagnostic_accuracy"] == 0.75
    assert baseline["mean_successful_retrieval_latency_s"] is None
    with pytest.raises(ValueError, match="unknown evaluation export"):
        archive.download("../ignored")


@pytest.fixture
def app():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=15).run()


def test_streamlit_simulator_controls_and_trace_navigation(app):
    assert not app.exception
    assert len(app.selectbox(key="sim_case").options) == 12
    assert not any("Evaluator only · Ground truth" in item.value for item in app.markdown)
    app.selectbox(key="sim_case").select("A04")
    app.selectbox(key="sim_profile").select("Experienced")
    app.radio(key="sim_budget").set_value(1)
    app.button(key="run_comparison").click().run()
    assert not app.exception
    assert [item.value for item in app.metric] == ["1", "0.577 s", "1", "0.300 s"]
    assert any("Evaluator only · Ground truth" in item.value for item in app.markdown)
    app.radio(key="page").set_value("Cognitive Trace").run()
    assert not app.exception
    assert any("PR-01" in node.value for node in app.subheader)
    assert not any("Ground truth" in item.value for item in app.caption)
    app.slider[0].set_value(2).run()
    assert not app.exception
    assert any("PR-02" in node.value for node in app.subheader)
    assert any(node.label == "Evaluator-only candidate activations" for node in app.expander)
    app.slider[0].set_value(6).run()
    assert any("Ground truth" in item.value for item in app.caption)
    app.radio(key="trace_model").set_value("Rule-based baseline").run()
    assert not app.exception
    assert any("retrieval is unavailable" in item.value for item in app.caption)
    app.radio(key="page").set_value("Troubleshooting Simulator").run()
    assert app.radio(key="sim_budget").value == 1
    assert len(app.metric) == 4
    app.selectbox(key="sim_case").select("D05")
    app.selectbox(key="sim_profile").select("Novice").run()
    assert not app.metric
    assert not any("Evaluator only · Ground truth" in item.value for item in app.markdown)
    app.button(key="run_comparison").click().run()
    assert not app.exception
    assert any("Ground truth** — DHCP failure" in item.value for item in app.markdown)


def test_streamlit_memory_controls_and_explicit_verified_feedback(app):
    app.radio(key="page").set_value("Memory Explorer").run()
    app.slider(key="demo_count").set_value(1)
    app.slider(key="demo_age").set_value(100).run()
    assert not app.exception
    assert {metric.label: metric.value for metric in app.metric}["Failure latency"] == "1.478 s"
    app.button(key="sandbox_run").click().run()
    app.button(key="learn_feedback").click().run()
    assert not app.exception
    assert app.button(key="learn_feedback").disabled
    assert any("PR-09" in item.value for item in app.success)


def test_streamlit_results_filters_match_the_archive_and_expose_downloads(app):
    app.radio(key="page").set_value("Experiment Results").run()
    assert not app.exception
    table = app.dataframe[0].value
    assert table["Accuracy"].tolist() == ["75%"] * 4
    assert table.iloc[0]["Successful retrieval (s)"] == "N/A"
    spec = json.loads(app.get("vega_lite_chart")[0].proto.spec)
    assert spec["encoding"]["x"]["scale"]["domain"] == [0, 100]
    app.radio(key="result_experiment").set_value("C")
    app.radio(key="result_budget").set_value(2)
    app.selectbox(key="result_pair").select("gateway_acl").run()
    assert not app.exception
    app.radio(key="result_alignment").set_value("misleading").run()
    assert not app.exception
    assert app.dataframe[0].value["Accuracy"].tolist() == ["100%"] * 4
    assert any("Matched factorial contrasts" in node.value for node in app.subheader)
    assert [node.proto.label for node in app.get("download_button")] == list(ARCHIVE_HASHES)
