import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from clear_microscopy import queries, workbench
from clear_microscopy.data import pixel_to_world, world_to_pixel
from clear_microscopy.plotting import BLUE, GREY, image_axes, scale_bar, use_style
from common import CLAY, header, heights, limitations, mark_done, next_step, result, sample, show

header(
    "Anchor heights",
    "How high is the surface, in nanometres, and how sure are we, away from the AFM?",
    "Choose where to spend AFM time; the four BSD quadrants carry its height across the whole field",
    active="A",
    label="step 4 of 5",
)
name = sample()
mark_done("A")
if name == "wire":
    st.info(
        "The wire package has no BSD quadrant images, so there is no BSD height to anchor. Choose brass or polymer "
        "in the sidebar. Wire heights come from the AFM directly (see Recommend).",
        icon=":material/info:",
    )
    next_step("Recommend", "views/recommend.py")
    st.stop()

st.subheader("Spend your AFM time")
st.caption(
    "Choose how many 4 µm AFM tiles to measure and where. The model learns from those tiles only and is scored on the "
    "rest of the AFM field, beside the shape-from-shading baseline scaled on the same tiles."
)


@st.cache_data(show_spinner="Anchoring the BSD height to your tiles (about ten seconds)…")
def anchor(sample_name: str, n_tiles: int, where: str, seed_: int):
    return workbench.anchor_run(sample_name, n_tiles, where, seed_)


c1, c2, c3 = st.columns([1.3, 1.3, 0.8])
n_tiles = c1.select_slider("AFM tiles", [1, 2, 4, 8], value=4)
where = c2.segmented_control(
    "Placement",
    ["relief", "random"],
    default="relief",
    format_func={"relief": "at high relief", "random": "at random"}.get,
    required=True,
)
seed = int(c3.number_input("Seed", min_value=0, max_value=99, value=0))
run = anchor(name, n_tiles, where, seed)
if run is None:
    st.warning("These tiles do not leave enough AFM to score against; choose fewer tiles.")
else:
    line_um, line_hz = queries.AFM_LINE[name]
    tile_min = (np.ceil(workbench.TILE_UM / line_um) / line_hz + queries.OVERHEAD_S) / 60
    m = run["metrics"]
    e, f, g = st.columns(3)
    e.metric("Height error, ours", f"{m['fused_abs_rmse_nm']:.1f} nm")
    f.metric("Baseline: shape from shading", f"{m['sfs_abs_abs_rmse_nm']:.1f} nm")
    g.metric("AFM time", f"{n_tiles * tile_min:.0f} min")
    ref = run["reference"]
    rr, cc = np.where(np.isfinite(ref))
    box = (slice(rr.min(), rr.max() + 1), slice(cc.min(), cc.max() + 1))
    centre = np.nanmedian(ref)
    vmin, vmax = np.nanpercentile((ref - centre) * 1e3, [3, 99.7])
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.4))
    panels = (
        (ref, "AFM; your tiles outlined"),
        (run["ours"], "Ours (rest of the field)"),
        (run["baseline"], "Baseline: shape from shading"),
    )
    for ax, (z, title) in zip(axes, panels, strict=True):
        img = ax.imshow(((z - centre) * 1e3)[box], cmap="viridis", vmin=vmin, vmax=vmax, interpolation="none")
        image_axes(ax)
        scale_bar(ax, run["pixel_um"], 5)
        ax.set_title(title, fontsize=10)
    axes[0].contour(run["train"][box], levels=[0.5], colors=[CLAY], linewidths=1.4)
    fig.colorbar(img, ax=axes, orientation="horizontal", fraction=0.05, pad=0.04, label="Height (nm)")
    show(fig)

st.subheader("Read the height anywhere")
st.caption(
    "Height and its 95% interval at any point of the BSD field, from the model anchored to the whole AFM field. "
    "The interval widens with distance from the AFM and with local relief."
)
h = heights(name)
level = np.nanmedian(h["afm_um"])
extent = h["extent"]
x0, x1, y0, y1 = (float(v) for v in extent)
left, right = st.columns([2, 3])
with left:
    rows_i, cols_i = np.indices(h["height_um"].shape)
    ny, nx = h["height_um"].shape
    interior = (rows_i > 0.15 * ny) & (rows_i < 0.85 * ny) & (cols_i > 0.15 * nx) & (cols_i < 0.85 * nx)
    outside = ~h["afm_measured"].astype(bool) & ~h["novel"].astype(bool) & np.isfinite(h["height_um"]) & interior
    x_start, y_start = (x0 + x1) / 2, (y0 + y1) / 2
    if outside.any():  # start a few micrometres outside the AFM, where the interval matters
        target = np.where(outside, np.abs(h["distance_um"] - 3.0), np.inf)
        r0, c0 = np.unravel_index(np.argmin(target), target.shape)
        x_start, y_start = (float(v) for v in pixel_to_world(extent, h["height_um"].shape, r0, c0))
    x = st.slider("x (µm)", x0, x1, round(x_start, 2), 0.05)
    y = st.slider("y (µm)", y0, y1, round(y_start, 2), 0.05)
    r, c = world_to_pixel(extent, h["height_um"].shape, np.array([x]), np.array([y]))
    r, c = int(np.clip(r[0], 0, h["height_um"].shape[0] - 1)), int(np.clip(c[0], 0, h["height_um"].shape[1] - 1))
    value = (h["height_um"][r, c] - level) * 1e3
    if h["novel"][r, c]:
        st.warning("This point's BSD features lie outside the training range: the height is an extrapolation.")
    source = (
        "measured by AFM" if h["afm_measured"][r, c] else f"{h['distance_um'][r, c]:.1f} µm from the nearest AFM pixel"
    )
    st.metric("Height", f"{value:.0f} ± {h['halfwidth_nm'][r, c]:.0f} nm", help="95% interval")
    st.caption(f"Relative to the median AFM height; {source}.")
with right:
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    image = ax.imshow(h["halfwidth_nm"], cmap="cividis", vmin=0, vmax=np.nanpercentile(h["halfwidth_nm"], 99))
    ax.imshow(np.where(h["afm_measured"], 1.0, np.nan), cmap="gray", vmin=0, vmax=1.4)
    ax.plot(c, r, "+", color="white", ms=12, mew=1.6)
    image_axes(ax)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03, label="95% half-width (nm)")
    show(fig)

geometry = result("geometry")[name]
afm = h["afm_um"]
cover = {c["level"]: c["coverage"] for c in geometry["coverage"]["distance and local relief"]}
with st.expander("Saved comparison: every AFM quadrant held out in turn"):
    a, b, c, d = st.columns(4)
    a.metric("Held-out error, ours", f"{geometry['mean']['fused_abs_rmse_nm']:.1f} nm")
    b.metric(
        "Baseline: shape from shading",
        f"{geometry['mean']['sfs_abs_abs_rmse_nm']:.1f} nm",
        help="Scale fitted on the same training AFM",
    )
    c.metric(
        "Shape r, ours vs baseline",
        f"{geometry['mean']['stacked_shape_r']:.2f} vs {geometry['mean']['sfs_abs_shape_r']:.2f}",
    )
    d.metric("95% interval coverage", f"{cover[0.95]:.0%}", help="Held-out pixels inside the 95% interval")

    st.caption(
        "Each quadrant of the AFM field is predicted by a model trained on the other three. Seams at the quadrant "
        "boundaries show where a held-out map disagrees with its neighbours."
    )
    rows, cols = np.where(np.isfinite(afm))
    crop = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
    low, high = np.nanpercentile((afm - level) * 1e3, [3, 99.7])
    use_style()
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.4))
    for ax, key, title in zip(
        axes,
        ("afm_um", "held_out_um", "held_out_sfs_um"),
        ("AFM (reference)", "Ours (held out)", "Baseline: shape from shading"),
        strict=True,
    ):
        z = np.where(np.isfinite(afm), (h[key] - level) * 1e3, np.nan)[crop]
        image = ax.imshow(z, cmap="viridis", vmin=low, vmax=high, interpolation="none")
        image_axes(ax)
        scale_bar(ax, float(h["pixel_um"]), 5)
        ax.set_title(title, fontsize=10)
    fig.colorbar(image, ax=axes, orientation="horizontal", fraction=0.05, pad=0.04, label="Height (nm)")
    show(fig)


with st.expander("Why the slope scale differs between samples"):
    k = result("geometry")["k_by_band"]["summary_r_above_0.8"]
    mc = pd.DataFrame(result("monte_carlo_thin_film")["k_ratio_by_thickness"])
    left, right = st.columns([2, 3])
    left.markdown(
        f"Fitted against AFM, the slope constant is **k = {k['brass']['median']:.1f}** on brass and "
        f"**{k['polymer']['median']:.0f}** on the polymer. On a thin polymer film over silicon, many backscattered "
        "electrons come from the substrate and carry little of the film's tilt, so a larger k is needed. A Monte Carlo "
        "of the detector reproduces the direction of the effect but not its full size (ratio about 3 against 4.4)."
    )
    with right:
        fig, ax = plt.subplots(figsize=(4.8, 2.8))
        ax.errorbar(
            mc.thickness_nm, mc.k_ratio, yerr=mc.k_ratio_err, fmt="-o", color=BLUE, mfc="white", ms=4, capsize=2
        )
        ax.axhline(k["polymer"]["median"] / k["brass"]["median"], color=GREY, ls="--", lw=0.9, label="measured")
        ax.set_xlabel("Polymer film thickness (nm)")
        ax.set_ylabel("k ratio, polymer / brass")
        ax.set_ylim(0, 6)
        ax.legend(loc="lower left", fontsize=8)
        show(fig)

if name == "polymer":
    with st.expander("What contact AFM cannot see"):
        dp = result("geometry")["domain_protrusion"]
        domains = pd.DataFrame(dp["domains"])
        left, right = st.columns([2, 3])
        force = result("geometry")["fire_load"]["setpoint_force_nn"]
        summary = dp["summary"]
        low_nm, high_nm = summary["ci95_nm"]
        left.markdown(
            f"The AFM presses on the soft LDPE domains at about {force:.0f} nN. "
            f"Across {summary['n_domains']} domains, BSD finds them **{summary['mean_difference_nm']:.1f} nm** "
            f"higher than AFM (95% interval {low_nm:.1f}–{high_nm:.1f} nm), consistent with compression under the tip."
        )
        with right:
            fig, ax = plt.subplots(figsize=(4.2, 3.2))
            lim = (
                domains[["afm_protrusion_nm", "bsd_protrusion_nm"]].min().min() - 3,
                domains[["afm_protrusion_nm", "bsd_protrusion_nm"]].max().max() + 3,
            )
            ax.plot(lim, lim, color=GREY, ls="--", lw=0.9)
            ax.plot(domains.afm_protrusion_nm, domains.bsd_protrusion_nm, "o", mfc="white", mec=BLUE, ms=4)
            ax.set_xlabel("AFM protrusion (nm)")
            ax.set_ylabel("BSD protrusion (nm)")
            show(fig)

limitations(
    "Away from the AFM the height is an extrapolation: the interval widens with distance and local relief, and "
    "pixels whose BSD features lie outside the training range are flagged. The shape of the map is no better than "
    "the baseline's (r 0.81 against 0.80 on brass); the gain is in absolute height, which comes from the AFM anchor."
)
next_step("Recommend", "views/recommend.py")
