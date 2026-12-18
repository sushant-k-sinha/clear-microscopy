import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import ndimage

from clear_microscopy import eds, stacks
from clear_microscopy.data import RESULTS
from clear_microscopy.plotting import use_style
from common import (
    CLAY,
    STATUS,
    header,
    limitations,
    mark_done,
    next_step,
    result,
    sample,
    show,
    stack,
    status_colours,
    stretch,
    um,
)

header(
    "Check and link",
    "Where is each channel, and is each element map real?",
    "Place every channel on one grid, see what the stored coordinates get wrong, and audit the element maps",
    active="CL",
    label="steps 1 and 2 of 5",
)
name = sample()
mark_done("CL")
TRUST = {"high": "good", "medium": "caution", "low": "bad"}
LAYERS = {
    "brass": [
        ("AFM height", "height", "brass: AFM height -> BSD height"),
        ("EDS Zn/(Cu+Zn)", "EDS Zn/(Cu+Zn)", "brass: EDS counts -> BSD height"),
    ],
    "polymer": [
        ("FIRE stiffness", "FIRE log-stiffness", "polymer: FIRE stiffness -> BSD composition"),
        ("AFM topography", "height", "polymer: FIRE stiffness -> BSD composition"),
    ],
    "wire": [
        ("AFM height", "height", "wire: AFM 20 um -> SE 60 um"),
        ("EDS Nb", "EDS Nb", "wire: EDS Nb 60 um -> SE 60 um"),
    ],
}


@st.cache_data
def extras(sample_name: str) -> dict:
    return stacks.load_processed(sample_name)[1]


def stored_view(layer, extent, shift_um):
    """The registered layer moved back to where the stored coordinates put it (translation only, for display)."""
    x0, x1, y0, y1 = extent
    ny, nx = layer.shape
    pixels = (shift_um[1] / ((y1 - y0) / (ny - 1)), shift_um[0] / ((x1 - x0) / (nx - 1)))
    finite = np.isfinite(layer)
    moved = ndimage.shift(np.where(finite, layer, 0.0), pixels, order=1, cval=0.0)
    inside = ndimage.shift(finite.astype(float), pixels, order=0, cval=0.0) > 0.5
    return np.where(inside, moved, np.nan)


s = stack(name)
registrations = {r["pair"]: r for r in result("registration")[name]}
st.subheader("Link: place each channel on the electron image")
c1, c2, c3 = st.columns([1.5, 1.7, 1.4])
names = [layer[0] for layer in LAYERS[name]]
choice = c1.segmented_control("Channel", names, default=names[0], required=True)
placement = c2.segmented_control(
    "Placed by", ["stored coordinates", "our registration"], default="stored coordinates", required=True
)
opacity = c3.slider("Overlay opacity", 0.0, 1.0, 0.55)
_, key, pair = next(layer for layer in LAYERS[name] if layer[0] == choice)
row = registrations[pair]
layer = s.height_um if key == "height" else s.material[key]
if placement == "stored coordinates":
    layer = stored_view(layer, s.extent, row["transform"]["shift_um"])
channel = next(n for n in s.electron if n.startswith("SE"))
base = np.repeat(stretch(s.electron[channel])[..., None], 3, axis=2)
valid = np.isfinite(layer)
overlay = base.copy()
if valid.any():
    colour = plt.cm.viridis(stretch(np.where(valid, layer, np.nan), 2, 98))[..., :3]
    overlay[valid] = (1 - opacity) * base[valid] + opacity * colour[valid]
left, right = st.columns([3, 2])
left.image(
    np.clip(overlay, 0, 1),
    caption=f"{choice} over the {channel} image, placed by {placement}. Switch the placement and watch the features.",
    width="stretch",
)
with right:
    dx, dy = row["offset_um"]
    st.metric("Correction found by registration", f"{np.hypot(dx, dy):.1f} µm", help=f"({dx:+.2f}, {dy:+.2f}) µm")
    st.metric("Its uncertainty (one standard deviation)", f"{max(row['sigma_um']):.2f} µm")
    st.markdown(
        f"Trust: <b style='color:{STATUS[TRUST.get(row['trust'], 'neutral')]}'>{row['trust']}</b>",
        unsafe_allow_html=True,
    )
    if name == "brass" and key == "height":
        r = result("link")["brass_bsd_height_vs_afm_r"]
        st.markdown("**Agreement of BSD height with AFM on this field**")
        a, b = st.columns(2)
        a.metric("Stored coordinates", f"r = {r['sidecar coordinates']:.2f}")
        b.metric("Our registration", f"r = {r['our registration']:.2f}")
    st.caption(
        "The stored view moves the registered map back by the correction (translation only). Registration also fits "
        "scale and rotation where the data support it."
    )

st.subheader("Check: is each element map real?")
audit = pd.DataFrame(result("eds_audit")[name]["rows"])
left, right = st.columns([1, 3])
element = left.radio("Element map", audit.element.tolist(), index=0)
verdict = audit.set_index("element").loc[element]
level = {"real": "good", "uncertain": "caution", "misidentified": "bad", "not": "bad"}.get(
    str(verdict.verdict).split(" ")[0], "neutral"
)
left.markdown(f"<b style='color:{STATUS[level]}'>{verdict.verdict}</b>", unsafe_allow_html=True)
left.caption(
    f"Peak strength {verdict.z_raw:.1f} σ alone, {verdict.z_after_artifacts:.1f} σ after overlaps and artifacts."
)
with right:
    spectrum = extras(name)
    if "EDS summed spectrum" in spectrum:
        energy = np.asarray(spectrum["EDS energy eV"]) / 1000
        counts = np.asarray(spectrum["EDS summed spectrum"])
        use_style()
        fig, ax = plt.subplots(figsize=(6.4, 2.5))
        ax.semilogy(energy, np.maximum(counts, 1), color="#1F2430", lw=0.8)
        top = np.nanmax(counts)
        for line, (e_kev, weight) in eds.xray_lines().get(element, {}).items():
            if weight >= 0.05 and energy.min() < e_kev < min(10.0, energy.max()):
                ax.axvline(e_kev, color=CLAY, lw=1.0, alpha=0.9)
                ax.text(e_kev, top * 1.3, f"{element} {line}", color=CLAY, fontsize=7, rotation=90, va="bottom")
        ax.set_xlim(0.1, min(10.0, energy.max()))
        ax.set_ylim(1, top * 30)
        ax.set_xlabel("Energy (keV)")
        ax.set_ylabel("Counts")
        show(fig)
        st.caption(
            f"Summed spectrum of the sample with the lines {element} would emit. The verdict tests each line against "
            "overlaps, escape and sum peaks, and a confirming line."
        )
    else:
        st.caption(
            "The wire's spectrum image is not part of the processed arrays; the verdict comes from the saved audit."
        )
    if name == "wire" and element == "Ta":
        ta = result("ta_escape")
        st.markdown(
            f"**The tantalum map is an escape peak.** Sn Lα (3.444 keV) minus Si Kα (1.740 keV) lands at 1.704 keV, "
            f"on Ta Mα (1.710 keV). Apparent Ta Mα counts are {ta['free_fit']['ta_m_over_sn_l']:.2%} of Sn Lα, and "
            f"the predicted escape fraction is {ta['reed_ware_escape_fraction']['Sn L-alpha 3.444 keV']:.2%}; with "
            "the escape fixed at that fraction no Ta Mα remains, and the Ta L lines are absent."
        )

checks = next(c for c in result("checks") if c["sample"] == name)
with st.expander(
    f"Data checks on every file: {checks['summary']['error']} errors, {checks['summary']['warn']} warnings, "
    f"{checks['summary']['info']} notes"
):
    findings = pd.DataFrame(checks["checks"])
    findings = findings[findings.severity.isin(["error", "warn"])][["severity", "target", "message"]]
    findings["message"] = findings["message"].map(um)
    findings["target"] = findings["target"].str.replace(" -> ", " → ", regex=False)
    st.dataframe(
        status_colours(findings, "severity", {"error": "bad", "warn": "caution"}),
        hide_index=True,
        column_config={"message": st.column_config.TextColumn("Finding", width="large")},
    )
    st.download_button(
        "Download the full check report", (RESULTS / "checks.md").read_text(), "clear_checks.md", "text/markdown"
    )

limitations(
    "Registration was tested on known offsets (median error about 25 nm), and its stated uncertainty is slightly too "
    "narrow on three of the nine channel pairs. The data checks find structural problems such as empty arrays, wrong "
    "scan sizes and element maps that are only noise; they cannot detect swapped or unbalanced BSD quadrants."
)
next_step("Explain", "views/explain.py")
