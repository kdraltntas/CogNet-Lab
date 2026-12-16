"""Read-only presentation adapters and isolated classroom demonstrations."""

from dataclasses import dataclass, replace
import csv
import io
import json
from pathlib import Path

from .actr import base_level_activation, failure_latency, successful_retrieval_latency
from .agent import (
    DiagnosticRun,
    PostTaskFeedback,
    ProductionRule,
    RunMode,
    TraceEvent,
    diagnose_actr,
    learn_from_feedback,
)
from .config import ACTRConfig
from .experiments import Experiment, RunPlan, RunResult, execute_runs
from .histories import Condition, build_history
from .memory import EpisodicMemory, ExperienceChunk, MemoryReference, RetrievalCue
from .network import DiagnosticEvidence, EvidenceStatus, FaultType, InspectionResult
from .scenarios import ScenarioFixture


def compare_agents(scenario_id: str, profile: Condition, budget: int) -> tuple[RunResult, ...]:
    """Run both agents through the verified evaluator with equivalent inputs."""
    return execute_runs((
        RunPlan(Experiment.PROFILES, Condition.BASELINE, scenario_id, budget),
        RunPlan(Experiment.PROFILES, profile, scenario_id, budget),
    ))


@dataclass(frozen=True, slots=True)
class PlaybackFrame:
    event: TraceEvent
    cue: RetrievalCue | None
    last_retrieval: TraceEvent | None
    active_hypothesis: FaultType | None
    rejected: tuple[FaultType, ...]
    inspections: tuple[InspectionResult, ...]
    evidence: tuple[DiagnosticEvidence, ...]


def playback_frame(trace: tuple[TraceEvent, ...], step: int) -> PlaybackFrame:
    """Project a one-based prefix of recorded events into a display frame."""
    if not 1 <= step <= len(trace):
        raise ValueError("playback step is outside the recorded trace")
    cue = retrieval = active = None
    rejected = []
    inspections = []
    evidence = []
    for event in trace[:step]:
        if event.cue is not None:
            cue = event.cue
        if event.retrieval is not None:
            retrieval = event
        if event.proposed_hypothesis is not None:
            active = event.proposed_hypothesis
        if event.inspection_result is not None:
            inspections.append(event.inspection_result)
        if event.rule is ProductionRule.EVALUATE and event.evidence is not None:
            evidence.append(event.evidence)
        if event.revised_hypothesis is not None:
            active = None
            if event.evidence is not None and event.evidence.status is EvidenceStatus.RULES_OUT:
                rejected.append(event.revised_hypothesis)
    return PlaybackFrame(
        trace[step - 1], cue, retrieval, active, tuple(rejected), tuple(inspections), tuple(evidence)
    )


@dataclass(frozen=True, slots=True)
class ActivationDemo:
    ages: tuple[int, ...]
    activation: float
    reaches_threshold: bool
    latency_s: float


def activation_demo(
    chunk: ExperienceChunk, count: int, newest_age: int, config: ACTRConfig
) -> ActivationDemo:
    """Evaluate a hypothetical copy of one chunk without changing its history."""
    if count < 1:
        raise ValueError("the demonstration requires at least one reference")
    ages = tuple(newest_age + 10 * index for index in range(count))
    request_time = 2 * config.production_time
    hypothetical = replace(chunk, reference_history=tuple(
        MemoryReference(request_time - age) for age in ages
    ))
    activation = base_level_activation(hypothetical, request_time, config)
    succeeds = activation >= config.retrieval_threshold
    latency = successful_retrieval_latency(activation, config) if succeeds else failure_latency(config)
    return ActivationDemo(ages, activation, succeeds, latency)


@dataclass(frozen=True, slots=True)
class SandboxTask:
    memory: EpisodicMemory
    run: DiagnosticRun
    feedback: PostTaskFeedback


def start_training(case: ScenarioFixture, profile: Condition, config: ACTRConfig) -> SandboxTask:
    """Create a standalone training cycle and reveal evaluator feedback afterward."""
    view = case.network_view()
    sandbox = build_history(view.observation, profile, config)
    run = diagnose_actr(view, sandbox, 2, config, mode=RunMode.LEARNING)
    return SandboxTask(sandbox, run, PostTaskFeedback(
        episode_id="sandbox-verified-feedback",
        timestamp=run.working_memory.modeled_time + config.production_time,
        fault_type=case.ground_truth,
        verified=True,
    ))


def apply_training_feedback(task: SandboxTask) -> TraceEvent:
    return learn_from_feedback(task.run, task.memory, task.feedback)


ARCHIVE_FILES = ("manifest.json", "runs.csv", "summary.json", "traces.json")


@dataclass(frozen=True, slots=True)
class EvaluationArchive:
    directory: Path
    manifest: dict
    aggregates: list[dict]
    contrasts: list[dict]
    runs: list[dict[str, str]]

    def download(self, name: str) -> bytes:
        if name not in ARCHIVE_FILES:
            raise ValueError("unknown evaluation export")
        return (self.directory / name).read_bytes()


def read_archive(directory: Path) -> EvaluationArchive:
    """Read the committed evaluation and fail clearly if its archive is missing."""
    for name in ARCHIVE_FILES:
        if not (directory / name).is_file():
            raise FileNotFoundError(f"Missing evaluation export: {name}")
    manifest = json.loads((directory / "manifest.json").read_bytes())
    summary = json.loads((directory / "summary.json").read_bytes())
    runs = list(csv.DictReader(io.StringIO((directory / "runs.csv").read_text(encoding="utf-8"))))
    if manifest["schema_version"] != 1 or manifest["run_count"] != len(runs):
        raise ValueError("The evaluation archive has an unsupported schema or inconsistent run count.")
    return EvaluationArchive(directory, manifest, summary["aggregates"], summary["factorial_contrasts"], runs)
