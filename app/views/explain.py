import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from matplotlib.patches import Circle

from clear_microscopy import workbench
from clear_microscopy.data import world_to_pixel
from clear_microscopy.figures import LABEL_STYLE, _micrograph
from clear_microscopy.plotting import BLUE, NEUTRAL, RED, image_axes, use_style
from common import CLAY, csv, header, limitations, mark_done, next_step, result, sample, show, stack, stretch

header(
    "Explain",
    "Is each bright or dark feature caused by composition, by surface relief, or by both?",
    "Pick a feature and see it in every channel, with the probability of each cause",
    active="E",
    label="step 3 of 5",
)
name = sample()
mark_done("E")
runs = [c for c in result("contrast")["channels"] if c["sample"] == name]
c1, c2, c3 = st.columns([3, 1.4, 0.8], vertical_alignment="bottom")
channel = c1.segmented_control("Channel", [c["channel"] for c in runs], default=runs[0]["channel"], required=True)
mode = c2.segmented_control(
    "Analysis",
    ["Saved", "Run now"],
    default="Saved",
    required=True,
    help="Saved shows the analysis stored in results/. Run now re-runs it on the shipped arrays with your settings.",
)
run = next(c for c in runs if c["channel"] == channel)


@st.cache_data(show_spinner="Explaining the contrast of every feature…")
def live(sample_name: str, channel_name: str, draws: int, seed: int, sigma_um: float):
    result_ = workbench.explain_live(sample_name, channel_name, draws, seed, sigma_um)
    return result_["features"], result_["evidence_weights"]


if mode == "Run now":
    with c3.popover("Settings", icon=":material/tune:"):
        draws = st.select_slider("Uncertainty draws per feature", [6, 12, 24, 48], value=24)
        sigma = st.select_slider(
            "Common resolution (µm)",
            [0.15, 0.25, 0.4, 0.6],
            value=0.25,
            help="Every map is blurred to this resolution before the causes are compared; 0.25 µm is the default.",
        )
        seed = int(st.number_input("Seed", min_value=0, max_value=999, value=0))
    features, evidence = live(name, channel, draws, seed, sigma)
else:
    features = csv("contrast_features")
    features = features[(features["sample"] == name) & (features["channel"] == channel)]
    evidence = run["evidence_weights"]
features = features.reset_index(drop=True)
s = stack(name)
image = s.electron[channel]
rows, cols = world_to_pixel(s.extent, image.shape, features.x_um.to_numpy(), features.y_um.to_numpy())

# Features with evidence, least certain first: these are the ones worth a look.
judged = features[features.label != "missing evidence"].sort_values("p_label", na_position="last")
options = judged.index.tolist()
if not options:
    st.warning("No feature in this channel lies inside the AFM and EDS coverage.")
    st.stop()


def describe(i: int) -> str:
    f = features.loc[i]
    return f"Feature {f.id} · {f.label} · P = {f.p_label:.2f}"


left, right = st.columns([1.15, 1], gap="large")
with right:
    pick = st.selectbox(
        "Inspect a feature",
        options,
        format_func=describe,
        help="Features inside the AFM and EDS coverage, least certain first.",
    )
    f = features.loc[pick]
    probs = {
        "composition": f.p_composition,
        "relief": f.p_relief,
        "both": f.p_both,
        "unexplained": f.p_unexplained,
    }
    use_style()
    fig, ax = plt.subplots(figsize=(3.6, 1.45))
    colours = [BLUE, RED, "black", NEUTRAL]
    ax.barh(range(4), list(probs.values()), color=colours, height=0.55)
    ax.set_yticks(range(4))
    ax.set_yticklabels([k.capitalize() for k in probs])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Probability of the cause")
    show(fig)
    shares = {
        cause: "none" if not np.isfinite(v) or v < 0.005 else f"{v:.0%}"
        for cause, v in (("composition", f.composition_share), ("relief", f.relief_share))
    }
    st.markdown(
        f"A {f.polarity} feature of {f.area_um2:.2f} µm² at ({f.x_um:.1f}, {f.y_um:.1f}) µm. Share of its contrast "
        f"explained by composition: {shares['composition']}; by relief: {shares['relief']}."
    )

    # The same spot in each channel: what the label is based on.
    r0, c0 = int(round(rows[pick])), int(round(cols[pick]))
    half = int(np.clip(2.5 * np.sqrt(f.area_um2) / s.pixel_um, 25, 90))
    window = (slice(max(r0 - half, 0), r0 + half), slice(max(c0 - half, 0), c0 + half))
    material_key = next(iter(s.material))
    crops = {channel: image, material_key: s.material[material_key], "AFM height": s.height_um}
    fig, axes = plt.subplots(1, 3, figsize=(5.4, 2.0))
    for ax, (title, layer) in zip(axes, crops.items(), strict=True):
        crop = layer[window]
        ax.imshow(stretch(crop) if np.isfinite(crop).any() else np.zeros_like(crop), cmap="gray", interpolation="none")
        ax.add_patch(Circle((c0 - window[1].start, r0 - window[0].start), half * 0.45, fill=False, ec=CLAY, lw=1.2))
        ax.set_title(title, fontsize=8)
        image_axes(ax)
    show(fig)
    st.caption(f"The same {2 * half * s.pixel_um:.1f} µm window in the electron image and the two kinds of evidence.")

with left:
    use_style()
    fig, ax = plt.subplots(figsize=(5, 5.2))
    _micrograph(ax, image, s.pixel_um, 5 if name == "brass" else 10)
    for label, style in LABEL_STYLE.items():
        chosen = (features.label == label).to_numpy()
        face = "none" if style.get("hollow") else style["color"]
        ax.scatter(
            cols[chosen],
            rows[chosen],
            s=20,
            marker=style["marker"],
            facecolors=face,
            edgecolors=style["color"],
            lw=0.9,
            label=label.capitalize(),
        )
    ax.scatter([cols[pick]], [rows[pick]], s=260, facecolors="none", edgecolors=CLAY, lw=2.0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=4, fontsize=8, handletextpad=0.2)
    show(fig)

counts = features.label.value_counts()
st.markdown(f"**{channel}: {len(features)} features**")
k = st.columns(5)
for col, (label, title) in zip(
    k,
    [
        ("relief", "Relief"),
        ("composition", "Composition"),
        ("both", "Both"),
        ("unexplained", "Unexplained"),
        ("missing evidence", "No evidence"),
    ],
    strict=True,
):
    col.metric(title, int(counts.get(label, 0)))
if mode == "Run now":
    st.caption(
        "Re-run on the shipped arrays. The saved analysis also redraws the registration from its uncertainty, which "
        "a re-run here does not, so a few labels can differ from it."
    )

with st.expander("What drives this channel overall"):
    weights = {k: v for k, v in evidence.items() if k != "total R2"}
    names = {
        "material": "composition",
        "material x relief": "composition × relief",
        "relief: shape": "relief: shape",
        "relief: slope": "relief: slope",
    }
    colors = {"material": BLUE, "material x relief": NEUTRAL, "relief: shape": RED, "relief: slope": RED}
    keys = [k for k in names if k in weights]
    fig, ax = plt.subplots(figsize=(4.2, 1.6))
    ax.barh(range(len(keys)), [weights[k] for k in keys], color=[colors[k] for k in keys], height=0.55)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([names[k] for k in keys])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(f"Share of variance (Shapley R²; out-of-sample R² = {evidence.get('total R2', np.nan):.2f})")
    show(fig)
    notes = {
        "brass": "The α and β phases differ by 0.35% in backscatter yield, so pixel by pixel the BSD channels on "
        "brass are dominated by relief; the phases emerge only after averaging over about half a micrometre. EDS "
        "gives composition directly (Zn ratio 0.29 against 0.36).",
        "polymer": "Polyethylene and polystyrene differ by 8% in backscatter yield, so the BSD sum carries the phase "
        "contrast. EDS sees only the silicon under the film; FIRE stiffness and adhesion stand in for composition.",
        "wire": "Nb₃Sn is harder than copper, so polishing leaves the Nb-rich bundles standing proud and composition "
        "and relief coincide: after registration the bundles stand 121 nm (115–125 nm) above the copper, r = 0.66; "
        "with the package's stored coordinates the relation disappears. There are no BSD quadrants in the wire "
        "package.",
    }
    st.markdown(notes[name])

with st.expander("All features as a table"):
    st.dataframe(
        features.sort_values("p_label", na_position="last")[
            ["id", "polarity", "area_um2", "x_um", "y_um", "label", "p_label", "composition_share", "relief_share"]
        ],
        hide_index=True,
        column_config={
            "area_um2": st.column_config.NumberColumn("area (µm²)", format="%.2f"),
            "x_um": st.column_config.NumberColumn("x (µm)", format="%.2f"),
            "y_um": st.column_config.NumberColumn("y (µm)", format="%.2f"),
            "p_label": st.column_config.NumberColumn("P(label)", format="%.2f", help="Probability of the label"),
            "composition_share": st.column_config.NumberColumn(
                "composition share",
                format="%.2f",
                help="Share of the feature's contrast explained by composition; a value slightly below zero means "
                "that cause works a little against the observed contrast.",
            ),
            "relief_share": st.column_config.NumberColumn("relief share", format="%.2f"),
        },
    )

limitations(
    "Labels are only as good as the alignment and the evidence maps: a registration error of one standard deviation "
    "changes 2–10% of them, mostly those reported with probability below 0.8. Features smaller than the EDS "
    "footprint, or outside the AFM and EDS coverage, are left unexplained rather than guessed."
)
next_step("Anchor heights", "views/measure.py")
