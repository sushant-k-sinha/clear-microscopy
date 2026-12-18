import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.patches import Rectangle

from clear_microscopy import planner, workbench
from clear_microscopy.data import world_to_pixel
from clear_microscopy.figures import POLICY_NAMES
from clear_microscopy.plotting import BLUE, NEUTRAL, image_axes, scale_bar, use_style
from common import CLAY, csv, finding, header, limitations, mark_done, next_step, result, sample, show, stack, um

header(
    "Recommend",
    "Where are the features the user asked for, and which measurement should come next?",
    "A live measurement session: the planner proposes a tile, you measure it, and the answer updates until it is "
    "safe to stop",
    active="R",
    label="step 5 of 5",
)
K = 5
name = sample()
universe = workbench.load_request(name)
candidates = universe.candidates
key = f"session_{name}"
measured = st.session_state.get(key, {})
suggested, answer, status = planner.recommend(universe, measured, k=K, n_next=5)
if measured:
    mark_done("R")

st.markdown(f"**Request.** {universe.request}")
st.caption(
    f"Measured property: {um(universe.target)}. {len(candidates)} candidates; one AFM tile takes "
    f"{universe.cost_s / 60:.1f} min. Measuring replays the recorded AFM of that tile, so the session behaves as it "
    "would on the instrument."
)
one, five, again, _ = st.columns([1.25, 1.2, 0.9, 2.6])
if one.button("Measure the suggested tile", type="primary", disabled=suggested.empty):
    st.session_state[key] = workbench.measure(universe, measured, suggested.index[0])
    st.rerun()
if five.button("Measure the next five", disabled=suggested.empty):
    for row in suggested.index[:5]:
        measured = workbench.measure(universe, measured, row)
    st.session_state[key] = measured
    st.rerun()
if again.button("Start over"):
    st.session_state[key] = {}
    st.rerun()

a, b, c, d = st.columns(4)
a.metric("Tiles measured", status["measured"])
b.metric("AFM time", f"{status['minutes_spent']:.0f} min")
c.metric("Planner says", "stop" if status["stop"] else "keep measuring")
misses = status.get("expected_misses", np.inf)
d.metric(
    "Expected better tiles left",
    f"{misses:.2f}" if np.isfinite(misses) else "–",
    help=f"Expected number of unmeasured candidates that would beat the current {K}th best",
)
if status["stop"]:
    found = len(set(measured) & workbench.true_top(universe, K))
    finding(
        f"The stopping rule says stop after {status['measured']} tiles ({status['minutes_spent']:.0f} min of AFM). "
        f"The answer holds {found} of the true top {K}, which a replay can check against the recorded AFM."
    )
elif status.get("note"):
    st.caption(status["note"].capitalize() + ".")

left, right = st.columns([5, 6])
with left:
    s = stack(name)
    channel = next(n for n in s.electron if n.startswith("SE"))
    image = s.electron[channel]
    use_style()
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    lo, hi = np.nanpercentile(image, [1, 99])
    ax.imshow(image, cmap="gray", vmin=lo, vmax=hi)
    side = universe.tile_um / s.pixel_um
    rows, cols = world_to_pixel(s.extent, image.shape, candidates.x_um.to_numpy(), candidates.y_um.to_numpy())
    top = set(answer.index[:K]) if len(measured) else set()
    order = {row: n + 1 for n, row in enumerate(suggested.index)}
    for row, (r, col) in enumerate(zip(rows, cols, strict=True)):
        if row in measured:
            style = {"ec": BLUE if row in top else "#1F2430", "fc": BLUE if row in top else "none", "alpha": 0.9}
        elif row in order:
            style = {"ec": CLAY, "fc": "none", "alpha": 1.0}
        else:
            style = {"ec": "#C9C2B6", "fc": "none", "alpha": 0.7}
        ax.add_patch(Rectangle((col - side / 2, r - side / 2), side, side, lw=1.1, **style))
        if row in order:
            ax.text(col, r, str(order[row]), color=CLAY, ha="center", va="center", fontsize=7, weight="bold")
    image_axes(ax)
    scale_bar(ax, s.pixel_um, 5)
    show(fig)
    st.caption("Clay: the planner's next suggestions, in order. Blue: measured and in the answer. Dark: measured.")
with right:
    st.markdown("**Suggested next**")
    shown = suggested.copy()
    if "action" in shown:
        shown["action"] = shown["action"].map(um)
    if "estimate" in shown:
        shown["interval"] = [
            f"{lo_:.1f}–{hi_:.1f}" for lo_, hi_ in zip(shown.estimate_low, shown.estimate_high, strict=True)
        ]
    columns = {
        "id": "tile",
        "estimate": "predicted",
        "interval": "90% interval",
        "p_beats_kth": f"P(beats {K}th)",
        "action": "measurement",
        "minutes": "min",
    }
    st.dataframe(
        shown[[c for c in columns if c in shown]].rename(columns=columns).round(2),
        hide_index=True,
    )
    st.markdown(f"**Answer so far** (top {K} measured)")
    if len(measured):
        st.dataframe(
            answer.head(K)[["id", "x_um", "y_um", "measured"]]
            .rename(columns={"id": "tile", "x_um": "x (µm)", "y_um": "y (µm)", "measured": "measured value"})
            .round(2),
            hide_index=True,
        )
    else:
        st.caption("Nothing measured yet. The first suggestions spread over the field to fix the value scale.")

recommend = result("recommend")
replay = pd.DataFrame(recommend["request_replay"])
replay = replay[replay["sample"] == name].set_index("policy")
ours = replay.loc["ours"]
with st.expander("Saved comparison: the same request replayed 20 times against baselines"):
    st.subheader("Instrument time against baselines")
    order = ["random", "raster", "spatial_gp", "greedy_proxy", "greedy_oracle_proxy", "ours"]
    left, right = st.columns([3, 2])
    with left:
        use_style()
        fig, ax = plt.subplots(figsize=(5.2, 2.6))
        minutes = replay.loc[order, "minutes_to_all_top_k"]
        ax.barh(range(len(order)), minutes, color=[BLUE if p == "ours" else NEUTRAL for p in order], height=0.6)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([POLICY_NAMES[p] for p in order], fontsize=9)
        ax.invert_yaxis()
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("AFM minutes to find the top 5")
        show(fig)
    right.metric("Stop rule fires after", f"{ours.ours_stop_tiles:.0f} tiles")
    right.metric("Top 5 found when it stops", f"{ours.recall_when_ours_stops:.0%}")
    right.caption(
        "Mean over 20 replays from random starts. “Best channel, hindsight” ranks by the single channel that turned "
        "out best, which no user could choose in advance."
    )

    if name == "brass":
        st.subheader("Choosing between an EDS spot and an AFM tile")
        instrument = csv("recommend_instrument_replay")
        left, right = st.columns([3, 2])
        with left:
            fig, ax = plt.subplots(figsize=(5.2, 2.8))
            for policy, color, label in (
                ("eds_first", "black", "EDS survey first"),
                ("voi", BLUE, "Value of information"),
            ):
                rows = instrument[instrument.policy == policy].groupby("dose").stop_minutes
                median = rows.median()
                ax.fill_between(median.index, rows.quantile(0.25), rows.quantile(0.75), color=color, alpha=0.12, lw=0)
                ax.plot(
                    median.index,
                    median,
                    "-o",
                    color=color,
                    ms=4,
                    mfc="white" if policy == "eds_first" else color,
                    label=label,
                )
            ax.set_xscale("log")
            ax.set_xticks([0.01, 0.1, 1])
            ax.set_xticklabels(["0.01", "0.1", "1"])
            ax.set_ylim(0, 75)
            ax.set_xlabel("EDS survey dose (fraction of the recorded counts)")
            ax.set_ylabel("Minutes to a confident answer")
            ax.legend(loc="upper right", fontsize=8)
            show(fig)
        right.caption(
            "Median and interquartile range over 10 seeds. Confirming composition with an EDS spot only where it "
            "changes the answer matters most when the survey is fast and noisy; at the full dose the survey settles "
            "composition and the two policies meet."
        )

        st.subheader("Zoomed scans")
        zoom = pd.DataFrame(recommend["zoom_replay"])
        zoom = zoom[zoom.zoom_s == 10].set_index("arm")
        order = [
            "native survey",
            "survey 8x coarser",
            "survey 8x coarser + zoom",
            "survey 36x coarser",
            "survey 36x coarser + zoom",
        ]
        names = {
            "native survey": "Native survey",
            "survey 8x coarser": "0.45 µm survey",
            "survey 8x coarser + zoom": "0.45 µm survey, zooms allowed",
            "survey 36x coarser": "2 µm survey",
            "survey 36x coarser + zoom": "2 µm survey, zooms allowed",
        }
        table = zoom.loc[order, ["value_ratio", "stop_minutes", "zooms"]].rename(index=names)
        left, right = st.columns([3, 2])
        left.dataframe(
            table,
            column_config={
                "value_ratio": st.column_config.NumberColumn("value of the top 5", format="%.3f"),
                "stop_minutes": st.column_config.NumberColumn("minutes", format="%.1f"),
                "zooms": st.column_config.NumberColumn("zooms per run", format="%.2f"),
            },
        )
        right.caption(
            "The third action is a 10 s zoomed SE/BSD frame of one candidate. On brass it is offered but not "
            "needed: with a 2 µm survey the planner asks for about one zoom per run and the answer does not change "
            "(value difference −0.002, 95% interval −0.016 to 0.007); with a 0.45 µm survey it never asks. The "
            "0.45 µm survey itself beats the native one (+0.05), because the brass phases only emerge after averaging "
            "over about half a micrometre. 30 replays per arm."
        )
limitations(
    "These are replays of recorded AFM, not live acquisition. The stopping rule is a useful heuristic, not a "
    "calibrated guarantee: on brass and polymer it can stop with one near-tie of the top five unmeasured. When one "
    "cheap channel already predicts the property, ranking by it is as fast or faster (see the report)."
)
next_step("Ask Claude", "views/ask_claude.py")
