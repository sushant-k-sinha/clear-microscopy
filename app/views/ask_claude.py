import os
import re

import streamlit as st
from dotenv import load_dotenv

from clear_microscopy.agent.session import Session, SessionError, list_runs, load_run
from clear_microscopy.data import PROJECT
from common import MODEL_NAMES, header

header(
    "Ask Claude",
    "Ask in plain words; Claude plans with the analysis tools and asks before every AFM tile.",
    "Plain-language requests, answered with the same analysis tools as the other pages",
    label="assistant",
)

RUN_TITLES = {
    "brass_roughness": "The roughness request on brass",
    "polymer_domains": "Polymer domains above a height threshold",
    "wire_tantalum": "Is there tantalum in the wire?",
    "brass_dark_spots": "Dark spots in the brass BSD image",
    "wire_bsd_height": "A request the data cannot answer",
}
EXAMPLES = [
    "Find Cu-rich regions with notable surface relief and recommend where to measure roughness. I want the top 5.",
    "Which Nb-rich regions of the wire stand most proud of the copper? Measure the top 3.",
    "How much can I trust the AFM to SEM alignment on the polymer?",
    "What is the surface height at stage position (528, -256) µm on the brass, and how sure are you?",
]


def call_text(event) -> str:
    args = ", ".join(f"{k}={v!r}" for k, v in event["input"].items())
    return f"`{event['tool']}({args})`"


def smaller_headings(text: str) -> str:
    """Claude's answers use Markdown headings; keep them below the page's own."""
    return re.sub(r"^(#{1,3}) ", lambda m: "#" * (len(m.group(1)) + 3) + " ", text, flags=re.MULTILINE)


def steps(events):
    """Group consecutive tool calls, results and approvals into one step, and consecutive reasoning into one."""
    group = []
    for event in events:
        kind = "tools" if event["type"] in ("tool_call", "tool_result", "approval", "tool_error") else event["type"]
        if group and group[0] == kind and kind in ("tools", "thinking"):
            group[1].append(event)
            continue
        if group:
            yield group
        group = [kind, [event]]
    if group:
        yield group


def render_tools(events) -> None:
    calls = [e for e in events if e["type"] == "tool_call"]
    results = {e["id"]: e for e in events if e["type"] in ("tool_result", "tool_error")}
    approved = [e["input"].get("tile_id") for e in events if e["type"] == "approval" and e["approved"]]
    names = ", ".join(dict.fromkeys(c["tool"] for c in calls))
    label = f"{len(calls)} tool call{'s' if len(calls) > 1 else ''}: {names}"
    with st.expander(label, icon=":material/build:"):
        for call in calls:
            st.markdown(call_text(call))
            outcome = results.get(call["id"])
            if outcome and outcome["type"] == "tool_result":
                st.json(outcome["output"], expanded=False)
            elif outcome:
                st.caption(outcome["error"])
    if approved:
        auto = any(e.get("auto") for e in events if e["type"] == "approval")
        tiles = ", ".join(str(t) for t in approved)
        st.caption(f"AFM tiles approved: {tiles}" + (" (automatically, for this recording)" if auto else ""))


def render(events) -> None:
    block = None
    for kind, group in steps(events):
        if kind == "user":
            st.chat_message("user", avatar=":material/person:").markdown(group[0]["text"])
            block = None
            continue
        if block is None:
            block = st.chat_message("assistant", avatar=":material/neurology:")
        with block:
            if kind == "text":
                st.markdown(smaller_headings(group[0]["text"]))
            elif kind == "thinking":
                with st.expander("Reasoning summary", icon=":material/psychology:"):
                    st.markdown("\n\n".join(e["text"] for e in group))
            elif kind == "tools":
                render_tools(group)
            else:
                st.caption(group[0].get("text") or group[0].get("error", ""))


mode = st.segmented_control("Mode", ["Replay", "Live"], default="Replay", required=True)

if mode == "Replay":
    runs = {path.stem: path for path in list_runs()}
    names = [name for name in RUN_TITLES if name in runs] + [name for name in runs if name not in RUN_TITLES]
    if not names:
        st.info("No saved conversations in results/agent_runs.")
        st.stop()

    def title(name: str) -> str:
        if name.startswith("campaign_"):
            _, sample, run = name.split("_")
            return f"Open campaign on the {sample}, run {int(run) + 1}"
        return RUN_TITLES.get(name, name)

    choice = st.selectbox("Saved conversation", names, format_func=title)
    record = load_run(runs[choice])
    st.caption(
        f"{MODEL_NAMES.get(record['model'], record['model'])}, {record['effort']} effort; "
        f"{record['usage']['requests']} requests; "
        f"{record['instrument_minutes']:.1f} min of replayed AFM time."
    )
    render(record["events"])
    st.stop()

load_dotenv(PROJECT / ".env")
if not os.environ.get("ANTHROPIC_API_KEY"):
    st.info(
        "Live mode needs a Claude API key. Copy `.env.example` to `.env`, set `ANTHROPIC_API_KEY`, and restart the "
        "app. The replays above need no key.",
        icon=":material/key:",
    )
    st.stop()

model = st.selectbox(
    "Model",
    ["claude-opus-5-5", "claude-sonnet-5-5"],
    format_func=MODEL_NAMES.get,
    disabled="session" in st.session_state,
)
if "session" not in st.session_state:
    st.session_state.session = Session(model=model)
session = st.session_state.session
render(session.events)

if session.status == "awaiting_approval":
    calls = [c for c in session.pending["calls"] if c["id"] not in session.pending["results"]]
    with st.container(border=True):
        st.markdown("**Claude asks to measure:**")
        for call in calls:
            st.markdown(f"- {call_text({'tool': call['name'], 'input': call['input']})}")
        approve, decline = st.columns(2)
        if approve.button("Approve", type="primary", width="stretch"):
            with st.spinner("Measuring and planning"):
                session.decide({c["id"]: True for c in calls})
            st.rerun()
        if decline.button("Decline", width="stretch"):
            with st.spinner("Replanning"):
                session.decide({c["id"]: False for c in calls})
            st.rerun()
else:
    if not session.events:
        st.caption("Try one of these, or write your own.")
        for k, text in enumerate(EXAMPLES):
            if st.button(text, key=f"example-{k}"):
                st.session_state.prompt = text
                st.rerun()
    prompt = st.chat_input("Ask about the brass, polymer or wire") or st.session_state.pop("prompt", None)
    if prompt:
        with st.spinner("Claude is working"):
            try:
                session.send(prompt)
            except SessionError as exc:
                st.error(str(exc))
        st.rerun()

left, right = st.columns(2)
if session.events and left.button("Save this conversation"):
    st.success(f"Saved as {session.save().name}")
if right.button("Start over"):
    del st.session_state.session
    st.rerun()
