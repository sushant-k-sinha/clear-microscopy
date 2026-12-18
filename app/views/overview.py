import streamlit as st

from clear_microscopy.data import PROJECT
from common import SAMPLES, done_steps, stack, stretch

st.markdown("<h1 class='clear-wordmark'>CLEAR</h1>", unsafe_allow_html=True)
st.markdown(
    "#### A workbench for correlative SEM, EDS and AFM: check the data, align the channels, explain the contrast, "
    "anchor heights, and decide what to measure next"
)

st.subheader("1 · Choose a sample")
current = st.session_state.get("sample_choice", "brass")
columns = st.columns(4)
for column, (key, label) in zip(columns, SAMPLES.items(), strict=False):
    s = stack(key)
    channel = "SE" if "SE" in s.electron else next(iter(s.electron))
    column.image(stretch(s.electron[channel]), width="stretch", clamp=True)
    chosen = key == current
    if column.button(label, key=f"pick_{key}", type="primary" if chosen else "secondary", width="stretch"):
        st.session_state["sample_choice"] = key
        st.rerun()
with columns[3]:
    described = sorted((PROJECT / "samples").glob("*.json"))
    st.markdown(
        "<div class='clear-tile clear-tile-add'><div class='clear-word'>Your own sample</div>"
        "<div class='clear-question'>Describe its files once in a short form, then run the same steps on it.</div>"
        f"<div class='clear-status'>{len(described)} described so far</div></div>",
        unsafe_allow_html=True,
    )
    st.page_link("views/samples.py", label="Add a sample", icon=":material/add_circle:")

short = {"brass": "brass", "polymer": "the polymer blend", "wire": "the Nb₃Sn wire"}[current]
done = done_steps(current)
steps = [
    ("C", "Check", "Is each element map real?", "Test every map against its own spectrum", "views/check.py"),
    ("L", "Link", "Where is each channel?", "Compare stored and registered positions", "views/check.py"),
    ("E", "Explain", "Composition or relief?", "Pick a feature; see it in every channel", "views/explain.py"),
    ("A", "Anchor", "How high, and how sure?", "Spend AFM tiles; read the height anywhere", "views/measure.py"),
    ("R", "Recommend", "What should be measured next?", "Run a measurement session tile by tile",
     "views/recommend.py"),
]  # fmt: skip
st.subheader(f"2 · Work through the steps on {short}")
for column, (letter, word, question, action, page) in zip(st.columns(5), steps, strict=True):
    status = "<div class='clear-status'>Explored</div>" if letter in done else ""
    column.markdown(
        f"<div class='clear-tile'><div class='clear-letter'>{letter}</div><div class='clear-word'>{word}</div>"
        f"<div class='clear-question'>{question}</div><div class='clear-action'>{action}</div>{status}</div>",
        unsafe_allow_html=True,
    )
    column.page_link(page, label=f"Open {word.lower()}", icon=":material/arrow_forward:")

left, _ = st.columns([1, 3])
label = f"Start with {short}" if not done else "Continue"
if left.button(label, type="primary", icon=":material/play_arrow:", width="stretch"):
    target = next((page for letter, *_, page in steps if letter not in done), "views/ask_claude.py")
    st.switch_page(target)
st.caption(
    "Every step opens on this sample's data and can be re-run with your settings. Ask Claude answers plain-language "
    "requests with the same tools. Benchmarks and validation are in the report and the repository README."
)
