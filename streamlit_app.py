"""CogNet Lab's classroom interface for a verified computational model."""

from collections import Counter
from html import escape
from pathlib import Path

import streamlit as st

from cognet.agent import ProductionRule
from cognet.config import ACTRConfig
from cognet.histories import Condition, build_history
from cognet.network import NetworkContext, Symptom
from cognet.presentation import (
    ARCHIVE_FILES,
    activation_demo,
    apply_training_feedback,
    compare_agents,
    playback_frame,
    read_archive,
    start_training,
)
from cognet.scenarios import EVALUATION_SCENARIOS


ROOT = Path(__file__).resolve().parent
CONFIG = ACTRConfig()
CASES = {case.scenario_id: case for case in EVALUATION_SCENARIOS}
PROFILES = {
    "Novice": Condition.NOVICE,
    "Intermediate": Condition.INTERMEDIATE,
    "Experienced": Condition.EXPERIENCED,
}
CONDITIONS = {
    "M0": "Rule-based baseline",
    **{value.value: label for label, value in PROFILES.items()},
    "C1": "C1 · Low frequency, old",
    "C2": "C2 · Low frequency, recent",
    "C3": "C3 · High frequency, old",
    "C4": "C4 · High frequency, recent",
}
FAULTS = {
    "vlan": "VLAN misconfiguration",
    "trunk": "Trunk misconfiguration",
    "gateway": "Default gateway misconfiguration",
    "acl": "ACL misconfiguration",
    "dhcp": "DHCP failure",
    "dns": "DNS failure",
}
RULES = {
    ProductionRule.OBSERVE: "Record the initial symptoms and derive the retrieval cue.",
    ProductionRule.RETRIEVE: "Request a matching prior experience from episodic memory.",
    ProductionRule.PROPOSE: "Propose a hypothesis based on the retrieved experience.",
    ProductionRule.RULE_BASED: "Select the next plausible hypothesis using the fixed diagnostic policy.",
    ProductionRule.REQUEST_TEST: "Request an unused diagnostic inspection and record its observable facts.",
    ProductionRule.EVALUATE: "Interpret those facts against the active hypothesis.",
    ProductionRule.REVISE: "Clear the active hypothesis and record a rejection if the evidence rules it out.",
    ProductionRule.TERMINATE: "Return a supported diagnosis or an unresolved outcome.",
}
TOPOLOGIES = {
    NetworkContext.SWITCHED_SEGMENT: (
        ("Client", "VLAN 20 endpoint"), ("Access switch", "Client access port"),
        ("Distribution switch", "802.1Q trunk from access"), ("Local service", "VLAN 20"),
    ),
    NetworkContext.ROUTED_SUBNET: (
        ("Client", "Local subnet"), ("Access switch", "Local link"),
        ("Gateway", "Routes traffic and applies ACL"), ("Remote service", "Off-subnet endpoint"),
    ),
    NetworkContext.CLIENT_ACCESS: (
        ("Client", "Application access"), ("Access network", "Client connectivity"),
        ("Service network", "DHCP and DNS infrastructure"), ("Application", "Named endpoint"),
    ),
}


def title(value):
    words = str(value).replace("_", " ").split()
    if not words:
        return ""
    words[0] = words[0].capitalize()
    return " ".join(
        word.upper() if word.lower() in {"acl", "dhcp", "dns", "vlan"} else word
        for word in words
    )


def fault_label(value):
    return FAULTS.get(value, "None")


def case_label(case_id):
    return f"{case_id} · {title(CASES[case_id].observation.symptom)}"


def topology(observation):
    layout = TOPOLOGIES[observation.context]
    if observation.symptom is Symptom.SAME_SWITCH_UNREACHABLE:
        layout = (("Client", "VLAN 20 endpoint"), ("Access switch", "Local forwarding"),
                  ("Local service", "VLAN 20 on the same switch"))
    nodes = "".join(
        f'<div class="topology-node"><strong>{escape(name)}</strong>'
        f'<span>{escape(detail)}</span></div>'
        for name, detail in layout
    )
    st.html(
        f'<div class="topology" style="--nodes: {len(layout)}" '
        f'aria-label="Nominal network topology">{nodes}</div>'
    )


def simulator():
    st.header("Troubleshooting Simulator")
    previous = st.session_state.get("selection", ("A04", "Experienced", 2))
    scenario_col, profile_col, budget_col = st.columns([3, 2, 2])
    case_id = scenario_col.selectbox(
        "Scenario", list(CASES), index=list(CASES).index(previous[0]), format_func=case_label,
        key="sim_case",
    )
    profile = profile_col.selectbox(
        "ACT-R history profile", list(PROFILES), index=list(PROFILES).index(previous[1]),
        key="sim_profile",
    )
    budget = budget_col.radio("Diagnostic budget", [1, 2], index=previous[2] - 1, horizontal=True,
                             key="sim_budget")
    selection = (case_id, profile, budget)
    st.session_state.selection = selection
    view = CASES[case_id].network_view()

    st.subheader("Agent-visible observations")
    st.write(f"**Symptom** {title(view.observation.symptom)}  ·  **Context** {title(view.observation.context)}")
    topology(view.observation)
    st.caption("Nominal topology for this setting. Configuration evidence comes from requested inspections.")
    if st.button("Run comparison", type="primary", key="run_comparison"):
        st.session_state.comparison = compare_agents(case_id, PROFILES[profile], budget)
        st.session_state.completed_selection = selection

    if st.session_state.get("completed_selection") != selection:
        st.info("Run the comparison to view both diagnoses and reveal ground truth.")
        return

    st.subheader("Completed diagnoses")
    baseline, actr = st.session_state.comparison
    for column, name, run in zip(
        st.columns(2), ("ACT-R", "Rule-based baseline"), (actr, baseline), strict=True
    ):
        with column.container(border=True):
            st.markdown(f"**{name}**")
            st.markdown(f"**{title(run.outcome)}** · {fault_label(run.diagnosis) if run.diagnosis else 'No diagnosis'}")
            left, right = st.columns(2)
            left.metric("Diagnostic tests", run.diagnostic_tests)
            right.metric("Modeled time", f"{run.modeled_cognitive_time_s:.3f} s")

    with st.container(border=True):
        st.markdown(f"**Evaluator only · Ground truth** — {fault_label(actr.ground_truth)}")
        st.caption("Open Cognitive Trace to compare the recorded production steps.")


def trace_page():
    st.header("Cognitive Trace")
    st.caption("Step through a completed recording. Playback does not execute or rerun the agent.")
    comparison = st.session_state.get("comparison")
    if comparison is None:
        st.info("Run a comparison in Troubleshooting Simulator to record a trace.")
        return
    baseline, actr = comparison
    st.write(
        f"**{case_label(actr.plan.scenario_id)}** · {CONDITIONS[actr.plan.condition]} · "
        f"Budget {actr.plan.budget}"
    )
    model = st.radio("Recorded model", ["ACT-R", "Rule-based baseline"], horizontal=True, key="trace_model")
    run = actr if model == "ACT-R" else baseline
    step_key = f"step_{run.plan.run_id}"
    step = st.slider("Recorded step", 1, len(run.trace), key=step_key)
    frame = playback_frame(run.trace, step)
    event = frame.event
    st.subheader(f"{event.rule.value} · Step {step} of {len(run.trace)}")
    st.write(RULES[event.rule])
    if event.retrieval_suppressed:
        st.caption("The cue and eligible set were unchanged, so this step used fallback without another retrieval.")
    clock, budget, hypothesis = st.columns([1, 1, 2])
    clock.metric("Modeled time", f"{event.timestamp:.3f} s")
    budget.metric("Remaining budget", event.remaining_budget)
    hypothesis.metric("Active hypothesis", fault_label(frame.active_hypothesis))
    st.write("**Rejected hypotheses**", ", ".join(map(fault_label, frame.rejected)) or "None")
    if frame.cue:
        st.write("**Retrieval cue**", f"`{frame.cue.chunk_type}` · {frame.cue.symptom_pattern} · {frame.cue.network_context}")

    if frame.last_retrieval is not None:
        recorded = frame.last_retrieval
        retrieval = recorded.retrieval
        st.markdown("**Recorded retrieval**")
        st.write(f"{title(retrieval.status)} · latency {retrieval.latency:.3f} s · "
                 f"requested at {recorded.retrieval_requested_at:.3f} s")
        if retrieval.chunk is not None:
            chunk = retrieval.chunk
            st.write(f"`{chunk.chunk_id}` · {fault_label(chunk.fault_type)} · {title(chunk.diagnostic_action)}")
        elif retrieval.failure_reason is not None:
            st.caption(title(retrieval.failure_reason))
        with st.expander("Evaluator-only candidate activations"):
            st.write(f"Retrieval threshold **{run.config.retrieval_threshold:.2f}**")
            if recorded.candidate_activations:
                st.table([
                    {"Chunk ID": row.chunk_id, "Activation": f"{row.activation:.6f}"}
                    for row in recorded.candidate_activations
                ])
            else:
                st.caption("No eligible candidate was recorded.")
    elif model == "Rule-based baseline":
        st.caption("Episodic retrieval is unavailable for the baseline.")

    if frame.inspections:
        st.markdown("**Requested inspections and observable evidence**")
        st.table([
            {"Inspection": title(result.action),
             "Observed facts": " · ".join(f"{key.replace('_', ' ')} = {value}" for key, value in result.facts)}
            for result in frame.inspections
        ])
    for evidence in frame.evidence:
        st.write(f"**{title(evidence.status)}** · {fault_label(evidence.hypothesis)}")
    if event.outcome is not None:
        st.success(f"{title(run.outcome)} · {fault_label(event.outcome.diagnosis) if event.outcome.diagnosis else 'No diagnosis'}")
        st.caption(f"Evaluator only · Ground truth — {fault_label(run.ground_truth)}")


def reference_rows(chunks, reference_time):
    return [
        {
            "Chunk ID": chunk.chunk_id,
            "Hypothesis": fault_label(chunk.fault_type),
            "Suggested inspection": title(chunk.diagnostic_action),
            "References": len(chunk.reference_history),
            "Ages at selected time (s)": ", ".join(
                f"{reference_time - item.timestamp:g}" for item in chunk.reference_history
            ),
        }
        for chunk in chunks
    ]


def memory_page():
    st.header("Memory Explorer")
    st.caption("Inspect frozen profile histories and try changes in a separate demonstration.")
    case_col, profile_col = st.columns([3, 2])
    case_id = case_col.selectbox("Cue scenario", list(CASES), index=list(CASES).index("A04"),
                                 format_func=case_label, key="memory_case")
    profile = profile_col.selectbox("Profile history", list(PROFILES), index=2, key="memory_profile")
    case = CASES[case_id]
    observation = case.network_view().observation
    history = build_history(observation, PROFILES[profile], CONFIG)
    st.subheader("Frozen reference histories")
    st.caption(f"Context: {observation.context}. Ages are measured at the first retrieval request.")
    st.table(reference_rows(history.chunks, 2 * CONFIG.production_time))

    st.subheader("Frequency and recency demonstration")
    chunks = {chunk.chunk_id: chunk for chunk in history.chunks}
    selected = st.selectbox(
        "Experience chunk", list(chunks), format_func=lambda key: fault_label(chunks[key].fault_type),
        key="memory_chunk",
    )
    with st.expander("Selected chunk provenance"):
        st.table([
            {"Episode ID": ref.episode_id, "Timestamp (s)": f"{ref.timestamp:g}"}
            for ref in chunks[selected].reference_history
        ])
    frequency, age = st.columns(2)
    count = frequency.slider("Frequency · number of references", 1, 8, 3, key="demo_count")
    newest = age.slider("Recency · newest reference age (s)", 1, 150, 10, key="demo_age")
    demo = activation_demo(chunks[selected], count, newest, CONFIG)
    activation, threshold, latency = st.columns(3)
    activation.metric("Base-level activation", f"{demo.activation:.3f}")
    threshold.metric("Retrieval threshold", f"{CONFIG.retrieval_threshold:.2f}")
    latency.metric("Successful latency" if demo.reaches_threshold else "Failure latency", f"{demo.latency_s:.3f} s")
    st.caption(f"Reference ages (s): {', '.join(map(str, demo.ages))}. "
               "This check uses a hypothetical copy of one chunk without competing candidates.")

    st.subheader("Verified learning sandbox")
    st.caption("Complete a separate training diagnosis, then apply its verified feedback once. "
               "Each training diagnosis starts with a fresh sandbox history.")
    selection = (case_id, profile)
    if st.button("Run training diagnosis", key="sandbox_run"):
        st.session_state.training = start_training(case, PROFILES[profile], CONFIG)
        st.session_state.training_selection = selection
        st.session_state.pop("learning_event", None)
    if st.session_state.get("training_selection") != selection:
        return
    task = st.session_state.training
    st.write(f"**Training outcome** {title(task.run.outcome.status)} · "
             f"**Verified feedback** {fault_label(task.feedback.fault_type)}")
    if st.button("Apply verified feedback", disabled="learning_event" in st.session_state,
                 key="learn_feedback"):
        st.session_state.learning_event = apply_training_feedback(task)
        st.rerun()
    event = st.session_state.get("learning_event")
    if event is not None:
        st.success(f"{event.rule.value} · Recorded verified experience in {event.learned_chunk_id}.")
        st.caption("These sandbox ages are shown at the feedback timestamp after diagnosis.")
    st.table(reference_rows(task.memory.chunks, task.feedback.timestamp if event else 2 * CONFIG.production_time))


def metric_value(value, digits=3):
    return "N/A" if value is None else f"{value:.{digits}f}"


def results_page():
    st.header("Experiment Results")
    st.caption("Deterministic synthetic simulations. These results do not establish human behavioral validity.")
    try:
        archive = read_archive(ROOT / "results" / "main_evaluation")
    except (OSError, ValueError, KeyError) as error:
        st.error(str(error))
        return
    st.write(f"**{archive.manifest['run_count']} archived runs**  ·  "
             f"Scenario set v{archive.manifest['scenario_set_version']}")
    controls = st.columns(3)
    experiment = controls[0].radio(
        "Experiment", ["B", "C"], horizontal=True, key="result_experiment",
        format_func={"B": "B · Profiles", "C": "C · Frequency × recency"}.__getitem__,
    )
    budget = controls[1].radio("Budget", [1, 2], horizontal=True, key="result_budget")
    pair = controls[2].selectbox(
        "Ambiguity pair", [None, "vlan_trunk", "gateway_acl", "dhcp_dns"], key="result_pair",
        format_func=lambda pair: pair.replace("_", " / ").upper() if pair else "All cases",
    )
    alignment = None
    if pair is not None:
        alignment = st.radio(
            "Target alignment", [None, "relevant", "misleading"], horizontal=True,
            format_func=lambda value: title(value) if value else "Combined", key="result_alignment",
        )
    aggregates = [
        row for row in archive.aggregates
        if (row["experiment"], row["budget"], row["ambiguity_pair"], row["experience_alignment"])
        == (experiment, budget, pair, alignment)
    ]
    chart_rows = [
        {"Condition": CONDITIONS[row["condition"]], "Accuracy (%)": 100 * row["diagnostic_accuracy"]}
        for row in aggregates
    ]
    st.vega_lite_chart(chart_rows, {
        "height": 160,
        "mark": {"type": "bar", "color": "#12645E"},
        "encoding": {
            "x": {"field": "Accuracy (%)", "type": "quantitative",
                  "scale": {"domain": [0, 100]}, "axis": {"values": [0, 25, 50, 75, 100]}},
            "y": {"field": "Condition", "type": "nominal", "title": None, "sort": None,
                  "axis": {"labelLimit": 200}},
            "tooltip": [
                {"field": "Condition", "type": "nominal"},
                {"field": "Accuracy (%)", "type": "quantitative"},
            ],
        },
    }, width="stretch")
    st.dataframe([
        {
            "Condition": CONDITIONS[row["condition"]],
            "Accuracy": f"{row['diagnostic_accuracy']:.0%}",
            "Correct": row["correct"],
            "Incorrect": row["incorrect"],
            "Unresolved": row["unresolved"],
            "Mean tests": metric_value(row["mean_diagnostic_tests"], 2),
            "Successful retrieval (s)": metric_value(row["mean_successful_retrieval_latency_s"]),
            "Failed retrieval (s)": metric_value(row["mean_failed_retrieval_latency_s"]),
            "Modeled time (s)": metric_value(row["mean_modeled_cognitive_time_s"]),
            "Mean incorrect hypotheses": metric_value(row["mean_incorrect_hypotheses"], 2),
        }
        for row in aggregates
    ], hide_index=True)
    if alignment and experiment == "B":
        st.caption("Baseline has no target alignment.")

    if pair is not None:
        st.subheader("Actual first retrieval")
        first = Counter(
            (row["condition"], row["first_retrieval_alignment"] or "unavailable")
            for row in archive.runs
            if (row["experiment"], int(row["budget"]), row["ambiguity_pair"]) == (experiment, budget, pair)
            and (alignment is None or row["experience_alignment"] == alignment)
        )
        st.table([
            {"Condition": CONDITIONS[row["condition"]],
             **{title(label): first[row["condition"], label] for label in ("relevant", "misleading", "unavailable")}}
            for row in aggregates
        ])

    if experiment == "C" and pair is not None:
        st.subheader("Matched factorial contrasts")
        contrast, = [
            row for row in archive.contrasts
            if (row["budget"], row["ambiguity_pair"], row["experience_alignment"]) == (budget, pair, alignment)
        ]
        labels = {
            "diagnostic_accuracy": "Accuracy (percentage points)",
            "mean_diagnostic_tests": "Mean tests",
            "mean_modeled_cognitive_time_s": "Modeled time (s)",
            "mean_incorrect_hypotheses": "Mean incorrect hypotheses",
            "mean_successful_retrieval_latency_s": "Successful retrieval (s)",
            "mean_failed_retrieval_latency_s": "Failed retrieval (s)",
        }

        def contrast_value(values, key):
            value = values[key]
            return metric_value(value * 100 if value is not None and key == "diagnostic_accuracy" else value)

        st.table([
            {"Metric": label,
             "Frequency · high minus low": contrast_value(contrast["frequency_high_minus_low"], key),
             "Recency · recent minus old": contrast_value(contrast["recency_recent_minus_old"], key)}
            for key, label in labels.items()
        ])

    with st.expander("Hypothesis evaluation and limitations"):
        report = (ROOT / "research" / "EXPERIMENTAL_RESULTS.md").read_text(encoding="utf-8")
        mechanism = report.split("**H1 and H2 are supported at the mechanism level.**", 1)[1].split("\n\n", 1)[0]
        st.markdown("**H1 and H2 are supported at the mechanism level.**" + mechanism)
        st.markdown(report.split("## Interpretation and limitations", 1)[1])

    st.subheader("Original evaluation exports")
    for column, filename in zip(st.columns(4), ARCHIVE_FILES, strict=True):
        column.download_button(
            filename, archive.download(filename), file_name=filename,
            mime="text/csv" if filename.endswith(".csv") else "application/json",
            on_click="ignore",
        )


st.set_page_config(page_title="CogNet Lab", layout="wide")
st.html("""
<style>
    .lab-intro { background: #16363c; color: #f7fbf9; padding: 1.5rem 1.8rem; border-radius: .85rem;
                 margin-bottom: .6rem; border-left: 5px solid #68cbb7; }
    .lab-intro h1 {color: inherit; padding: 0; margin: 0 0 .2rem; font-size: 2.25rem;}
    .lab-intro p { color: #d3ece6; margin: 0; }
    .topology { display: grid; grid-template-columns: repeat(var(--nodes),minmax(0,1fr)); gap: 1.5rem; }
    .topology-node { position: relative; border: 1px solid #b6d0ca; border-radius: .55rem;
                     border-top: 3px solid #12645e; background: #ffffff; color: #172b32;
                     padding: .75rem; min-height: 5rem; }
    .topology-node span { display: block; color: #496166; font-size: .85rem; padding-top: .25rem; }
    .topology-node:not(:last-child)::after { content: "→"; position: absolute; left: calc(100% + .32rem);
                                           top: 34%; color: #12645e; font-weight: 700; }
    @media (max-width: 650px) {
        .topology {grid-template-columns: minmax(0,1fr); gap: 1.2rem;}
        .topology-node:not(:last-child)::after {content: "↓"; top: 100%; left: 50%;}
    }
</style>
<div class="lab-intro">
    <h1>CogNet Lab</h1>
    <p>Experience-based cognitive modeling for network troubleshooting</p>
</div>
""")
pages = {
    "Troubleshooting Simulator": simulator,
    "Cognitive Trace": trace_page,
    "Memory Explorer": memory_page,
    "Experiment Results": results_page,
}
page = st.radio("CogNet Lab sections", list(pages), horizontal=True, label_visibility="collapsed", key="page")
pages[page]()
