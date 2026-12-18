"""CLEAR, the correlative microscopy workbench. Run from the repository root: streamlit run app/streamlit_app.py"""

import streamlit as st

from common import SAMPLES, STYLE, progress_html

st.set_page_config(page_title="CLEAR", page_icon=":material/biotech:", layout="wide")
st.markdown(STYLE, unsafe_allow_html=True)

PER_SAMPLE = ("Home", "Check and link", "Explain", "Anchor heights", "Recommend")
pages = [
    st.Page("views/overview.py", title="Home", icon=":material/home:", default=True),
    st.Page("views/check.py", title="Check and link", icon=":material/fact_check:"),
    st.Page("views/explain.py", title="Explain", icon=":material/contrast:"),
    st.Page("views/measure.py", title="Anchor heights", icon=":material/straighten:"),
    st.Page("views/recommend.py", title="Recommend", icon=":material/travel_explore:"),
    st.Page("views/ask_claude.py", title="Ask Claude", icon=":material/forum:"),
    st.Page("views/samples.py", title="Add a sample", icon=":material/add_circle:"),
]
page = st.navigation(pages)

with st.sidebar:
    if page.title in PER_SAMPLE:
        names = list(SAMPLES)
        choice = st.selectbox(
            "Sample",
            names,
            index=names.index(st.session_state.get("sample_choice", "brass")),
            format_func=SAMPLES.get,
        )
        st.session_state["sample_choice"] = choice

page.run()

with st.sidebar:
    current = st.session_state.get("sample_choice", "brass")
    st.markdown(f"**Session · {SAMPLES[current].split(' (')[0]}**")
    st.markdown(progress_html(current), unsafe_allow_html=True)
    st.caption(
        "CLEAR 1.0 · open source. The repository README lists the data, the methods and how to reproduce every "
        "number shown here."
    )
