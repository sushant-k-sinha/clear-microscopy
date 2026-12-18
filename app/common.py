"""Loading and display helpers shared by the app pages."""

import contextlib
import json
import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from clear_microscopy import stacks  # noqa: E402
from clear_microscopy.data import FIGURES, PROCESSED, RESULTS  # noqa: E402

SAMPLES = {"brass": "Brass (Cu–Zn)", "polymer": "Polymer (PS/LDPE on Si)", "wire": "Nb₃Sn wire"}
MODEL_NAMES = {"claude-opus-5-5": "Opus 5.5", "claude-sonnet-5-5": "Sonnet 5.5", "claude-haiku-5-5": "Haiku 5.5"}
PAPER, INK, CLAY = "#FCFBF8", "#1F2430", "#A0634A"
STATUS = {"good": "#4F7A52", "caution": "#8A6A1F", "bad": "#9B3B2E", "neutral": "#5A6270"}
STYLE = """<style>
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li {max-width: 78ch;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {color: #4d4d4d; font-size: 0.9rem;}
[data-testid="stMetricLabel"] {color: #5A6270;}
[data-testid="stImage"] img {border: 1px solid #E6E0D4; border-radius: 2px;}
.clear-eyebrow {font-family: "STIX Two Text", serif; letter-spacing: 0.34em; font-size: 1.12rem; color: #C9C2B6;
                margin: 0 0 -0.9rem 0.1rem;}
.clear-eyebrow b {color: #A0634A; font-weight: 700;}
.clear-eyebrow span {letter-spacing: 0.06em; font-family: inherit; font-size: 0.82rem; color: #8A8173;
                     margin-left: 0.5rem;}
.clear-wordmark {font-family: "STIX Two Text", serif; letter-spacing: 0.14em; font-weight: 600; color: #1F2430;
                 display: inline-block; border-bottom: 3px solid #A0634A; padding-bottom: 0.15rem;}
.clear-tile {background: #F2EFE8; border: 1px solid #DDD8CE; border-radius: 6px; padding: 0.9rem 1rem 0.8rem 1rem;
              min-height: 12.5rem; margin-bottom: 0.4rem;}
.clear-tile-add {background: #FCFBF8; border-style: dashed; min-height: 9rem;}
.clear-letter {font-family: "STIX Two Text", serif; font-size: 3.1rem; line-height: 1; color: #A0634A;
               font-weight: 600;}
.clear-word {font-family: "STIX Two Text", serif; font-size: 1.3rem; font-weight: 600; margin-top: 0.2rem;}
.clear-question {color: #4d4d4d; font-size: 0.93rem; margin: 0.35rem 0 0.7rem 0; line-height: 1.35;}
.clear-status {color: #4F7A52; font-size: 0.86rem; font-weight: 600; line-height: 1.35; margin-top: 0.4rem;}
.clear-action {color: #1F2430; font-size: 0.9rem; line-height: 1.35; border-top: 1px solid #DDD8CE;
               padding-top: 0.5rem;}
.clear-progress {font-family: "STIX Two Text", serif; font-size: 1.5rem; letter-spacing: 0.3em;
                 margin: 0.2rem 0 0.1rem;}
.clear-progress b {color: #D3CCBF; font-weight: 600;}
.clear-progress b.done {color: #A0634A;}
.clear-progress span {display: block; font-family: inherit; letter-spacing: 0.02em; font-size: 0.8rem; color: #5A6270;}
.clear-finding {background: #EEF2F8; border-left: 3px solid #1f4e9c; border-radius: 0 4px 4px 0; max-width: 78ch;
                padding: 0.65rem 0.95rem; margin: 0.3rem 0 1rem 0; font-size: 1.04rem; line-height: 1.5;}
.clear-finding b {font-weight: 600;}
.clear-limits {background: #F6F0E6; border-left: 3px solid #A0634A; border-radius: 0 4px 4px 0; max-width: 78ch;
               padding: 0.65rem 0.95rem; margin-top: 1.6rem; color: #3F3A33; font-size: 0.93rem;}
.clear-limits b {color: #A0634A;}
</style>"""


def sample() -> str:
    return st.session_state.get("sample_choice", "brass")


STEPS = {
    "C": ("Check", "views/check.py"),
    "L": ("Link", "views/check.py"),
    "E": ("Explain", "views/explain.py"),
    "A": ("Anchor", "views/measure.py"),
    "R": ("Recommend", "views/recommend.py"),
}


def mark_done(letters: str) -> None:
    """Record that the user has worked through these steps on the current sample in this session."""
    st.session_state.setdefault("done", {}).setdefault(sample(), set()).update(letters)


def done_steps(name: str | None = None) -> set:
    return st.session_state.get("done", {}).get(name or sample(), set())


def progress_html(name: str) -> str:
    """The CLEAR letters with the steps done in this session filled in."""
    done = done_steps(name)
    letters = "".join(f"<b class='done'>{c}</b>" if c in done else f"<b>{c}</b>" for c in "CLEAR")
    return f"<div class='clear-progress'>{letters}<span>{len(done)} of 5 steps explored</span></div>"


def next_step(word: str, page: str) -> None:
    """A link to the next step at the end of a page."""
    # A page run on its own, outside the app's navigation (as in the tests), has no pages to link to.
    with contextlib.suppress(st.errors.StreamlitPageNotFoundError):
        st.page_link(page, label=f"Next: {word}", icon=":material/arrow_forward:")


def header(title: str, question: str, serves: str, active: str = "", label: str = "") -> None:
    """Page heading: the CLEAR letters with the page's own step in clay, the title, its question and purpose."""
    letters = "".join(f"<b>{c}</b>" if c in active else c for c in "CLEAR")
    tag = f"<span>{label}</span>" if label else ""
    st.markdown(f"<div class='clear-eyebrow'>{letters}{tag}</div>", unsafe_allow_html=True)
    st.title(title)
    st.markdown(f"{question}  \n<span style='color:#4d4d4d'>{serves}</span>", unsafe_allow_html=True)
    st.divider()


def finding(text: str) -> None:
    """The page's main result in one sentence, shown first."""
    st.markdown(f"<p class='clear-finding'><b>{text}</b></p>", unsafe_allow_html=True)


def limitations(text: str) -> None:
    """What the page cannot tell the reader, shown last."""
    st.markdown(f"<p class='clear-limits'><b>What this page cannot tell you.</b> {text}</p>", unsafe_allow_html=True)


def um(text: str) -> str:
    """Micrometre symbol in text that comes from the data or the analysis code."""
    return re.sub(r"(?<=[\d ])um\b", "µm", str(text))


@st.cache_data
def result(name: str):
    return json.loads((RESULTS / f"{name}.json").read_text())


@st.cache_data
def csv(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / f"{name}.csv")


@st.cache_resource
def stack(name: str):
    return stacks.load_processed(name)[0]


@st.cache_data
def heights(name: str) -> dict:
    with np.load(PROCESSED / f"height_{name}.npz") as z:
        return {key: z[key] for key in z.files}


def figure(name: str, caption: str | None = None) -> None:
    st.image(str(FIGURES / f"{name}.png"), caption=caption, width="stretch")


def show(fig) -> None:
    fig.patch.set_facecolor(PAPER)  # figures sit on the page background, not on white cards
    for ax in fig.axes:
        if not ax.images:
            ax.set_facecolor(PAPER)
    st.pyplot(fig, width="stretch")  # rendered at 200 dpi by default
    plt.close(fig)


def status_colours(frame: pd.DataFrame, column: str, levels: dict):
    """A styled table whose ``column`` is coloured by status; ``levels`` maps a value's first word to a status."""

    def colour(value) -> str:
        status = levels.get(str(value).split(" ")[0].strip("(),"), "neutral")
        return f"color: {STATUS[status]}; font-weight: 600"

    return frame.style.map(colour, subset=[column])


def stretch(image, low: float = 1, high: float = 99):
    lo, hi = np.nanpercentile(image, [low, high])
    return np.nan_to_num(np.clip((image - lo) / (hi - lo + 1e-12), 0, 1))
