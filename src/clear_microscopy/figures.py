"""Figures shared by the notebooks, the reports and the app, all in the house style of :mod:`plotting`."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

from .plotting import BAND, BAND_LIGHT, BLUE, FULL_WIDTH_IN, GREY, NEUTRAL, RED, use_style

STEPS = (
    ("C", "Check", "data check", "Is each element\nmap real?", "audit against\ndetector physics"),
    ("L", "Link", "data check", "Where is each\nchannel?", "registration with\nuncertainty"),
    ("E", "Explain", "Task 1", "Composition\nor relief?", "evidence weights\nfrom every channel"),
    ("A", "Anchor", "Task 2", "How high,\nin nanometres?", "BSD slopes\ncalibrated to AFM"),
    ("R", "Recommend", "Task 3", "What to\nmeasure next?", "EDS spot, AFM tile\nor zoom; when to stop"),
)
INPUTS = "Inputs:  SE image,  four BSD quadrants,  EDS spectrum image,  AFM and FIRE maps"


def pipeline_figure(public: list[str], in_situ: list[str], path=None):
    """Figure 1: the five CLEAR steps, the question each answers, and how each is tested.

    Parameters
    ----------
    public : per step, up to three short lines naming its isolated benchmark and result ("" if none)
    in_situ : per step, up to three short lines with its result on the challenge data
    """
    use_style()
    fig = plt.figure(figsize=(FULL_WIDTH_IN, 3.3))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 48)
    ax.axis("off")

    x0, width, gap = 10.6, 16.4, 1.35
    right = x0 + 5 * width + 4 * gap
    ax.text((x0 + right) / 2, 46.3, INPUTS, ha="center", va="center", fontsize=7.6, style="italic", color="#333333")
    ax.plot([x0, right], [44.6, 44.6], color=GREY, lw=0.5)
    for k, (letter, word, task, question, how) in enumerate(STEPS):
        x = x0 + k * (width + gap)
        ax.add_patch(Rectangle((x, 23.5), width, 19.5, fill=False, lw=0.9, ec="black"))
        ax.text(x + 0.9, 40.6, letter, ha="left", va="center", fontsize=14, fontweight="bold")
        ax.text(x + 3.7, 40.5, word, ha="left", va="center", fontsize=9.5)
        ax.text(x + 3.7, 37.6, task, ha="left", va="center", fontsize=7, color=GREY, style="italic")
        ax.text(x + width / 2, 32.4, question, ha="center", va="center", fontsize=7.6, linespacing=1.2)
        ax.text(x + width / 2, 26.9, how, ha="center", va="center", fontsize=7, color="#333333", linespacing=1.2)
        if k < len(STEPS) - 1:
            arrow = FancyArrowPatch(
                (x + width + 0.1, 33.2),
                (x + width + gap - 0.1, 33.2),
                arrowstyle="-|>",
                mutation_scale=7,
                lw=0.8,
                color="black",
            )
            ax.add_patch(arrow)
        ax.plot([x + width / 2, x + width / 2], [23.5, 21.6], color=GREY, lw=0.6)
        text, color = (public[k], BLUE) if public[k] else ("in-situ checks only", GREY)
        ax.text(x + width / 2, 20.8, text, ha="center", va="top", fontsize=7, color=color, linespacing=1.2)
        ax.text(x + width / 2, 11.6, in_situ[k], ha="center", va="top", fontsize=7, color="#333333", linespacing=1.2)
    ax.text(x0 - 0.8, 18.4, "Isolated\nbenchmark", ha="right", va="center", fontsize=7, color=BLUE, style="italic")
    ax.text(
        x0 - 0.8, 9.2, "On the\nchallenge data", ha="right", va="center", fontsize=7, color="#333333", style="italic"
    )
    ax.add_patch(Rectangle((x0, 0.8), right - x0, 2.2, fc="#f2f2f2", ec="none"))
    ax.text(
        (x0 + right) / 2,
        1.9,
        "Every step runs on brass, polymer and wire wherever the data allow (Task 4)",
        ha="center",
        va="center",
        fontsize=7.2,
        color="#333333",
    )
    if path:
        from .plotting import save

        save(fig, path)
    return fig


LABEL_STYLE = {
    "composition": {"marker": "o", "color": BLUE},
    "relief": {"marker": "^", "color": RED},
    "both": {"marker": "D", "color": "black"},
    "unexplained": {"marker": "o", "color": NEUTRAL, "hollow": True},
}


def _interval(ax, x, y, low, high, color, horizontal=True, cap=0.12):
    if horizontal:
        ax.plot([low, high], [y, y], color=color, lw=0.9, zorder=2)
        for end in (low, high):
            ax.plot([end, end], [y - cap, y + cap], color=color, lw=0.8, zorder=2)
    else:
        ax.plot([x, x], [low, high], color=color, lw=0.9, zorder=2)
        for end in (low, high):
            ax.plot([x - cap, x + cap], [end, end], color=color, lw=0.8, zorder=2)


def _micrograph(ax, image, pixel_um, bar_um):
    from .plotting import image_axes, scale_bar

    low, high = np.nanpercentile(image, [1, 99])
    ax.imshow(image, cmap="gray", vmin=low, vmax=high, interpolation="none")
    image_axes(ax)
    scale_bar(ax, pixel_um, bar_um)


def check_figure(segmentation, link, spectrum, audit_rows, ta_escape, certified, path=None):
    """Figure 2: alignment matters (a) and element maps need checking (b-d)."""
    from .plotting import panel_label

    use_style()
    fig, axes = plt.subplots(2, 2, figsize=(FULL_WIDTH_IN, 5.4), gridspec_kw={"hspace": 0.45, "wspace": 0.42})
    ax = axes[0, 0]
    rows = [
        ("polymer", "LDPE domains from BSD sum", "Polymer LDPE, BSD"),
        ("wire", "Nb bundles from SE", "Wire Nb bundles, SE"),
        ("brass", "alpha phase from BSD sum, 2 um", "Brass α phase, BSD"),
        ("brass", "steep relief from SE edges", "Brass relief, SE edges"),
    ]
    for k, (sample, task, _) in enumerate(rows):
        r = next(x for x in segmentation if x["sample"] == sample and x["task"] == task and x["metric"] == "auc")
        y = len(rows) - 1 - k
        ax.plot([r["as_shipped"], r["registered"]], [y, y], color=BAND, lw=1.6, zorder=1)
        ax.plot(r["as_shipped"], y, "o", ms=5, mfc="white", mec=NEUTRAL, mew=1.0, zorder=3)
        _interval(ax, None, y, *r["ci95"], BLUE)
        ax.plot(r["registered"], y, "o", ms=5, color=BLUE, zorder=4)
    ax.axvline(0.5, color=GREY, lw=0.8, ls=":")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[2] for r in rows][::-1], fontsize=8)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0.3, 1.0)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("AUC against an independent channel")
    ax.plot([], [], "o", mfc="white", mec=NEUTRAL, label="package coordinates")
    ax.plot([], [], "o", color=BLUE, label="our registration")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, fontsize=7.5, handletextpad=0.3)
    panel_label(ax, "a", x=-0.42)

    ax = axes[0, 1]
    energy_kev, counts = spectrum
    use = (energy_kev > 0.2) & (energy_kev < 10)
    ax.semilogy(energy_kev[use], np.maximum(counts[use], 1), color="black", lw=0.7)
    top = counts[use].max()
    energies = [r for r in sorted(audit_rows, key=lambda r: r.get("main_line_kev") or 0) if r.get("main_line_kev")]
    for k, row in enumerate(r for r in energies if r["main_line_kev"] <= 10):
        energy = row["main_line_kev"]
        real = str(row["verdict"]).startswith("real")
        color, style = (BLUE, "-") if real else (RED, "--")
        ax.axvline(energy, color=color, lw=0.7, ls=style, alpha=0.85)
        ax.text(
            energy,
            top * (2.2, 7.0, 22.0)[k % 3],
            row["element"],
            fontsize=7,
            color=color,
            ha="center",
            va="bottom",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4},
        )
    ax.set_xlim(0.2, 10)
    ax.set_ylim(max(np.nanmin(counts[use]), 1) * 0.5, top * 120)
    ax.set_xlabel("Energy (keV)")
    ax.set_ylabel("Counts per channel")
    ax.plot([], [], color=BLUE, lw=0.8, label="supported")
    ax.plot([], [], color=RED, lw=0.8, ls="--", label="not supported")
    ax.legend(loc="lower left", fontsize=7.5, handlelength=1.6)
    panel_label(ax, "b", x=-0.2)

    ax = axes[1, 0]
    scan = ta_escape["escape_scan"]
    fraction = np.array([s["escape_fraction"] for s in scan]) * 100
    ta = np.array([s["ta_m_counts"] for s in scan]) / 1e3
    se = np.array([s["ta_m_se"] for s in scan]) / 1e3
    ax.axhline(0, color=GREY, lw=0.8, ls=":")
    ax.errorbar(fraction, ta, yerr=se, fmt="o", ms=3.8, mfc="white", mec=BLUE, ecolor=BLUE, capsize=2, lw=0.8)
    ax.plot(fraction, ta, color=BLUE, lw=0.8)
    predicted = ta_escape["reed_ware_escape_fraction"]["Sn L-alpha 3.444 keV"] * 100
    ax.axvline(predicted, color=RED, lw=0.9, ls="--")
    ax.text(predicted + 0.03, ax.get_ylim()[1] * 0.85, "predicted\nescape", fontsize=7.5, color=RED, va="top")
    ax.set_xlabel("Assumed Si-escape fraction of Sn Lα (%)")
    ax.set_ylabel("Fitted Ta Mα counts (×10³)")
    panel_label(ax, "c", x=-0.2)

    ax = axes[1, 1]
    levels = (
        ("naive", "unchecked peak ID", "o", "white"),
        ("overlap_aware", "+ matrix overlaps", "s", "white"),
        ("audit", "full audit", "D", BLUE),
    )
    for key, name, marker, face in levels:
        x = certified[key]
        ax.errorbar(
            x["false_accept"][0],
            x["recall"][0],
            xerr=[[x["false_accept"][0] - x["false_accept"][1]], [x["false_accept"][2] - x["false_accept"][0]]],
            yerr=[[x["recall"][0] - x["recall"][1]], [x["recall"][2] - x["recall"][0]]],
            fmt=marker,
            ms=4.5,
            color=BLUE if key == "audit" else "black",
            mfc=face,
            capsize=2,
            lw=0.8,
        )
        offset = (-5, -11) if key == "naive" else (6, 4)
        ax.annotate(
            name,
            (x["false_accept"][0], x["recall"][0]),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.5,
            ha="right" if key == "naive" else "left",
        )
    ax.set_xlim(0, 0.62)
    ax.set_ylim(0.9, 1.005)
    ax.set_xlabel("False-accept rate (impostor elements)")
    ax.set_ylabel("Recall (certified elements)")
    panel_label(ax, "d", x=-0.2)
    if path:
        from .plotting import save

        save(fig, path)
    return fig


def explain_figure(images, features, contrast, synthetic, path=None):
    """Figure 3: composition or relief, feature by feature (a-c), what drives each channel (d), synthetic test (e)."""
    from .data import world_to_pixel
    from .plotting import panel_label

    use_style()
    fig = plt.figure(figsize=(FULL_WIDTH_IN, 5.0))
    top = fig.add_gridspec(1, 3, wspace=0.08, left=0.03, right=0.97, top=0.89, bottom=0.47)
    bottom = fig.add_gridspec(1, 2, width_ratios=[2.3, 1.0], wspace=0.32, left=0.17, right=0.97, top=0.38, bottom=0.11)
    panels = (
        ("brass", "SE", "Brass, SE", 5),
        ("polymer", "BSD sum", "Polymer, BSD sum", 10),
        ("wire", "SE", "Wire, SE", 10),
    )
    for k, (sample, channel, title, bar_um) in enumerate(panels):
        ax = fig.add_subplot(top[0, k])
        image, extent, pixel_um = images[sample]
        _micrograph(ax, image, pixel_um, bar_um)
        f = features[(features["sample"] == sample) & (features["channel"] == channel)]
        for label, style in LABEL_STYLE.items():
            sel = f[f["label"] == label]
            if sel.empty:
                continue
            rows, cols = world_to_pixel(extent, image.shape, sel["x_um"].to_numpy(), sel["y_um"].to_numpy())
            face = "none" if style.get("hollow") else style["color"]
            ax.scatter(
                cols,
                rows,
                s=16,
                marker=style["marker"],
                facecolors=face,
                edgecolors=style["color"],
                linewidths=0.8,
                zorder=3,
            )
        ax.text(
            0.02,
            0.02,
            title,
            transform=ax.transAxes,
            fontsize=8,
            color="white",
            va="bottom",
            bbox={"facecolor": "black", "alpha": 0.55, "pad": 1.5, "lw": 0},
        )
        panel_label(ax, "abc"[k], x=-0.02)
    handles = [
        plt.Line2D(
            [],
            [],
            ls="",
            marker=s["marker"],
            mfc="none" if s.get("hollow") else s["color"],
            mec=s["color"],
            ms=5,
            label=name,
        )
        for name, s in LABEL_STYLE.items()
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=4,
        fontsize=7.5,
        handletextpad=0.2,
        columnspacing=1.2,
    )

    ax = fig.add_subplot(bottom[0, 0])
    channels = [
        ("brass", "SE"),
        ("brass", "BSD sum"),
        ("brass", "BSD x-slope"),
        ("polymer", "SE 7.5 kV"),
        ("polymer", "BSD sum"),
        ("wire", "SE"),
    ]
    groups = (
        ("material", "material", BLUE),
        ("material x relief", "material × relief", "#6f8fc4"),
        ("relief: slope", "relief: slope", RED),
        ("relief: shape", "relief: shape", "#e8a0a8"),
    )
    for k, (sample, channel) in enumerate(channels):
        weights = next(c for c in contrast if c["sample"] == sample and c["channel"] == channel)["evidence_weights"]
        left = 0.0
        for key, _, color in groups:
            value = max(weights.get(key, 0.0), 0.0)
            ax.barh(k, value, left=left, color=color, height=0.62, edgecolor="white", lw=0.6)
            left += value
    ax.set_yticks(range(len(channels)))
    ax.set_yticklabels([f"{s.capitalize()}, {c}" for s, c in channels], fontsize=8)
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of the channel's variance explained by each cause (R²)")
    ax.legend(
        handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in groups],
        labels=[label for _, label, _ in groups],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        fontsize=7,
        ncol=4,
        handlelength=1.2,
        columnspacing=1.0,
    )
    panel_label(ax, "d", x=-0.25)

    ax = fig.add_subplot(bottom[0, 1])
    methods = (
        ("cause_model", "cause\nmodel"),
        ("eds_only", "EDS\nonly"),
        ("bsd_only", "BSD\nonly"),
        ("se_only", "SE\nonly"),
    )
    for k, (key, _) in enumerate(methods):
        mean, sd = synthetic["accuracy_mean"][key], synthetic["accuracy_sd"][key]
        color = BLUE if key == "cause_model" else "black"
        _interval(ax, k, None, mean - sd, mean + sd, color, horizontal=False)
        ax.plot(k, mean, "o", ms=5, color=color, mfc=color if key == "cause_model" else "white")
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([m[1] for m in methods], fontsize=7.5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Label accuracy")
    ax.set_xlim(-0.5, len(methods) - 0.5)
    panel_label(ax, "e", x=-0.30)
    if path:
        from .plotting import save

        save(fig, path)
    return fig


def _colorbar_below(fig, axes, image, label, ticks=None):
    """Horizontal colour bar under one or more image axes, spanning their width."""
    for ax in axes:
        ax.apply_aspect()
    left = axes[0].get_position().x0
    right = axes[-1].get_position().x1
    bottom = axes[0].get_position().y0
    cax = fig.add_axes([left + 0.1 * (right - left), bottom - 0.045, 0.8 * (right - left), 0.012])
    bar = fig.colorbar(image, cax=cax, orientation="horizontal", ticks=ticks)
    bar.set_label(label, fontsize=8, labelpad=1.5)
    bar.ax.tick_params(labelsize=7.5, length=2, direction="out", top=False)
    bar.outline.set_linewidth(0.6)
    return bar


def _tag(ax, text):
    ax.text(
        0.02,
        0.02,
        text,
        transform=ax.transAxes,
        fontsize=7.5,
        color="white",
        va="bottom",
        bbox={"facecolor": "black", "alpha": 0.55, "pad": 1.5, "lw": 0},
    )


def geometry_figure(height, field, geometry, monte_carlo, path=None):
    """Figure 4: BSD heights anchored to AFM (a, b), their accuracy (c), and two physical checks (d, e).

    Parameters
    ----------
    height : the brass height file from ``scripts/make_height_maps.py`` (AFM and out-of-fold maps)
    field : the polymer height file, whose BSD field extends well beyond the AFM (half-width map)
    geometry, monte_carlo : ``results/geometry.json`` and ``results/monte_carlo_thin_film.json``
    """
    from .plotting import image_axes, panel_label, scale_bar

    use_style()
    fig = plt.figure(figsize=(FULL_WIDTH_IN, 4.9))
    top = fig.add_gridspec(1, 4, wspace=0.1, left=0.03, right=0.97, top=0.95, bottom=0.53)
    bottom = fig.add_gridspec(1, 3, wspace=0.42, left=0.09, right=0.97, top=0.37, bottom=0.1)

    afm = height["afm_um"]
    rows, cols = np.where(np.isfinite(afm))
    crop = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
    level = np.nanmedian(afm)
    maps = [
        (afm, "AFM (reference)"),
        (height["held_out_um"], "Ours, held out"),
        (height["held_out_sfs_um"], "Baseline: shape from shading"),
    ]
    low, high = np.nanpercentile((afm - level) * 1e3, [3, 99.7])
    pixel_um = float(height["pixel_um"])
    height_axes = []
    for k, (z, tag) in enumerate(maps):
        ax = fig.add_subplot(top[0, k])
        shown = np.where(np.isfinite(afm), (z - level) * 1e3, np.nan)[crop]
        image = ax.imshow(shown, cmap="viridis", vmin=low, vmax=high, interpolation="none")
        image_axes(ax)
        scale_bar(ax, pixel_um, 5)
        _tag(ax, tag)
        height_axes.append(ax)
    panel_label(height_axes[0], "a")
    _colorbar_below(fig, height_axes, image, "Brass height (nm)")

    ax = fig.add_subplot(top[0, 3])
    measured = field["afm_measured"]
    halfwidth = np.where(measured, np.nan, field["halfwidth_nm"])
    image = ax.imshow(halfwidth, cmap="cividis", vmin=0, vmax=np.nanpercentile(halfwidth, 99), interpolation="none")
    ax.imshow(np.where(measured, 1.0, np.nan), cmap="gray", vmin=0, vmax=1.4, interpolation="none")
    image_axes(ax)
    scale_bar(ax, float(field["pixel_um"]), 10)
    _tag(ax, "polymer; AFM area in grey")
    panel_label(ax, "b", x=0.08)
    _colorbar_below(fig, [ax], image, "95% interval half-width (nm)")

    ax = fig.add_subplot(bottom[0, 0])
    methods = (
        ("Baseline:\nquadrant slopes", lambda g: g["quadrant_slope"]["mean"]["calibrated_abs_rmse_nm"]),
        ("Baseline: shape\nfrom shading", lambda g: g["mean"]["sfs_abs_abs_rmse_nm"]),
        ("ours", lambda g: g["mean"]["fused_abs_rmse_nm"]),
    )
    for k, (_, value) in enumerate(methods):
        ax.plot(value(geometry["brass"]), k, "o", ms=5, mfc="white", mec=BLUE, mew=1.0)
        ax.plot(value(geometry["polymer"]), k, "s", ms=4.5, color=RED)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels([m[0] for m in methods], fontsize=8)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(methods) - 0.4, -0.6)
    ax.set_xlim(0, 25)
    ax.set_xlabel("Held-out height error (nm)")
    ax.legend(
        handles=[
            plt.Line2D([], [], ls="", marker="o", mfc="white", mec=BLUE, ms=5, label="brass"),
            plt.Line2D([], [], ls="", marker="s", color=RED, ms=4.5, label="polymer"),
        ],
        loc="upper left",
        fontsize=7.5,
        handletextpad=0.2,
        borderaxespad=0.3,
    )
    panel_label(ax, "c", x=-0.42)

    ax = fig.add_subplot(bottom[0, 1])
    rows_mc = monte_carlo["k_ratio_by_thickness"]
    t = np.array([r["thickness_nm"] for r in rows_mc])
    ratio = np.array([r["k_ratio"] for r in rows_mc])
    err = np.array([r["k_ratio_err"] for r in rows_mc])
    bands = geometry["k_by_band"]["summary_r_above_0.8"]
    measured = monte_carlo["measured_k_ratio_polymer_over_brass"]
    span = (bands["polymer"]["min"] / bands["brass"]["max"], bands["polymer"]["max"] / bands["brass"]["min"])
    ax.axhspan(*span, color=BAND_LIGHT, lw=0)
    ax.axhline(measured, color=GREY, ls="--", lw=0.9)
    ax.errorbar(t, ratio, yerr=err, fmt="o", ms=4, mfc="white", mec=BLUE, ecolor=BLUE, elinewidth=0.8, capsize=2)
    ax.plot(t, ratio, color="black", lw=0.8, zorder=1)
    ax.text(395, measured + 0.15, "measured", ha="right", va="bottom", fontsize=7.5, color=GREY)
    ax.set_xlim(0, 420)
    ax.set_ylim(0, 7)
    ax.set_xlabel("Polymer film thickness (nm)")
    ax.set_ylabel(r"$k_\mathrm{polymer}\,/\,k_\mathrm{brass}$")
    panel_label(ax, "d", x=-0.25)

    ax = fig.add_subplot(bottom[0, 2])
    domains = geometry["domain_protrusion"]["domains"]
    a = np.array([d["afm_protrusion_nm"] for d in domains])
    b = np.array([d["bsd_protrusion_nm"] for d in domains])
    lim = (min(a.min(), b.min()) - 3, max(a.max(), b.max()) + 3)
    ax.plot(lim, lim, color=GREY, ls="--", lw=0.9)
    ax.plot(a, b, "o", ms=3.5, mfc="white", mec=BLUE, mew=0.7)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("AFM protrusion (nm)")
    ax.set_ylabel("BSD protrusion (nm)")
    panel_label(ax, "e", x=-0.25)
    if path:
        from .plotting import save

        save(fig, path)
    return fig


SAMPLE_MARKERS = {
    "brass": {"marker": "o", "mfc": "white", "mec": BLUE, "ms": 5, "mew": 1.0},
    "polymer": {"marker": "s", "mfc": RED, "mec": RED, "ms": 4.5},
    "wire": {"marker": "^", "mfc": "black", "mec": "black", "ms": 5},
}
POLICY_NAMES = {
    "random": "Random",
    "raster": "Raster",
    "spatial_gp": "Spatial GP",
    "greedy_proxy": "Rank by one channel",
    "greedy_oracle_proxy": "Best channel, hindsight",
    "ours": "Ours",
}


def _sample_legend(ax, samples=("brass", "polymer", "wire"), **kwargs):
    handles = [plt.Line2D([], [], ls="", label=s, **SAMPLE_MARKERS[s]) for s in samples]
    ax.legend(handles=handles, fontsize=7.5, handletextpad=0.2, borderaxespad=0.3, **kwargs)


def _rate(ax, y, summary, key_rate, key_ci, **style):
    low, high = summary[key_ci]
    _interval(ax, None, y, low, high, style.get("mec", BLUE), cap=0.1)
    ax.plot(summary[key_rate], y, ls="", **style)


def candidate_map(ax, image, tiles):
    """Ranked candidate tiles on a micrograph, outlined by their recommended next action."""
    import matplotlib.patheffects as pe

    from .data import world_to_pixel
    from .plotting import image_axes, scale_bar

    se, extent, pixel_um = image
    xs = np.array([t["x_um"] for t in tiles])
    ys = np.array([t["y_um"] for t in tiles])
    rows, cols = world_to_pixel(extent, se.shape, xs, ys)
    half = 1.0 / pixel_um  # 2 um tiles
    margin = 2.2 * half
    r0, r1 = int(max(rows.min() - margin, 0)), int(min(rows.max() + margin, se.shape[0]))
    c0, c1 = int(max(cols.min() - margin, 0)), int(min(cols.max() + margin, se.shape[1]))
    side = max(r1 - r0, c1 - c0)
    r1, c1 = min(r0 + side, se.shape[0]), min(c0 + side, se.shape[1])
    low, high = np.nanpercentile(se, [1, 99])
    ax.imshow(se[r0:r1, c0:c1], cmap="gray", vmin=low, vmax=high, interpolation="none")
    image_axes(ax)
    scale_bar(ax, pixel_um, 5, x0=0.55, y0=0.86)
    style = {"none": ("white", "-"), "AFM tile": (RED, "-"), "EDS spot": ("#5fa8ff", "-")}
    outline = [pe.withStroke(linewidth=1.8, foreground="black")]
    for t, r, c in zip(tiles, rows, cols, strict=True):
        color, ls = style[t["next_action"]] if t["measured"] is False else style["none"]
        ax.add_patch(Rectangle((c - c0 - half, r - r0 - half), 2 * half, 2 * half, fill=False, ec=color, lw=1.1, ls=ls))
        ax.text(c - c0, r - r0, str(t["rank"]), color=color, ha="center", va="center", fontsize=7, path_effects=outline)
    ax.legend(
        handles=[
            Rectangle((0, 0), 1, 1, fc=fc, ec=c, lw=1.1, label=name)
            for name, c, fc in (
                ("measured", "black", "white"),
                ("AFM tile next", RED, "none"),
                ("EDS spot next", "#5fa8ff", "none"),
            )
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=3,
        fontsize=7,
        handlelength=1.0,
        handletextpad=0.3,
        columnspacing=0.7,
    )


def recommend_figure(image, candidates, requests, instrument, beps, discovery, agent, path=None):
    """Figure 5: what to measure next (a-c), the planner on public data (d), and Claude with the tools (e, f).

    Parameters
    ----------
    image : (SE image, extent, pixel size in um) for brass
    candidates : the brass candidate table from ``results/recommend.json``
    requests : rows of ``request_replay``; instrument : the per-seed instrument replay table
    beps, discovery, agent : ``results/beps.json``, ``results/discovery.json``, ``results/agent_tasks.json``
    """

    from .plotting import panel_label

    use_style()
    fig = plt.figure(figsize=(FULL_WIDTH_IN, 5.2))
    top, bottom = (0.6, 0.35), (0.1, 0.31)
    rects = {
        "a": [0.035, top[0], 0.253 * top[1] / 0.35, top[1]],
        "b": [0.475, *top[:1], 0.19, top[1]],
        "c": [0.785, *top[:1], 0.195, top[1]],
        "d": [0.095, *bottom[:1], 0.215, bottom[1]],
        "e": [0.475, *bottom[:1], 0.19, bottom[1]],
        "f": [0.785, *bottom[:1], 0.195, bottom[1]],
    }

    ax = fig.add_axes(rects["a"])
    candidate_map(ax, image, candidates["table"])
    panel_label(ax, "a")

    ax = fig.add_axes(rects["b"])
    order = ["random", "raster", "spatial_gp", "greedy_proxy", "greedy_oracle_proxy", "ours"]
    table = pd_frame(requests)
    for k, policy in enumerate(order):
        for sample in ("brass", "polymer", "wire"):
            row = table[(table.policy == policy) & (table["sample"] == sample)]
            ax.plot(row.minutes_to_all_top_k, [k] * len(row), ls="", **SAMPLE_MARKERS[sample])
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([POLICY_NAMES[p] for p in order], fontsize=7.5)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(order) - 0.4, -0.6)
    ax.set_xlim(0, 310)
    ax.set_xticks([0, 100, 200, 300])
    ax.set_xlabel("AFM minutes to find the top 5")
    _sample_legend(ax, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=0.8)
    panel_label(ax, "b", x=-0.78)

    ax = fig.add_axes(rects["c"])
    for policy, color, name in (("eds_first", "black", "EDS survey first"), ("voi", BLUE, "value of information")):
        rows_p = instrument[instrument.policy == policy].groupby("dose").stop_minutes
        median, q1, q3 = rows_p.median(), rows_p.quantile(0.25), rows_p.quantile(0.75)
        ax.fill_between(median.index, q1, q3, color=color, alpha=0.12, lw=0)
        ax.plot(
            median.index, median, "-o", color=color, ms=4, mfc="white" if policy == "eds_first" else color, label=name
        )
    ax.set_xscale("log")
    ax.set_xticks([0.01, 0.1, 1])
    ax.set_xticklabels(["0.01", "0.1", "1"])
    ax.set_xlim(0.008, 1.25)
    ax.set_ylim(0, 75)
    ax.set_xlabel("EDS survey dose (fraction recorded)")
    ax.set_ylabel("Minutes to a confident answer")
    ax.legend(loc="upper right", fontsize=7.5, handlelength=1.6)
    panel_label(ax, "c", x=-0.3)

    ax = fig.add_axes(rects["d"])
    summary = pd_frame(beps["summary"])
    lines = (
        ("random", NEUTRAL, "random"),
        ("spatial_gp", "black", "spatial GP"),
        ("greedy_proxy", RED, "rank by one channel"),
        ("ours", BLUE, "ours"),
    )
    for policy, color, name in lines:
        s = summary[summary.policy == policy].sort_values("fraction_measured")
        x = 100 * s.fraction_measured
        ax.errorbar(x, s.recall_mean, yerr=s.recall_sd, color=color, ms=4, fmt="o", capsize=2, lw=1.0)
        ax.plot(x, s.recall_mean, "-", color=color, lw=1.0, label=name)
    ax.set_xlim(1, 7)
    ax.set_xticks([2, 4, 6])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Spectra measured (% of 2500)")
    ax.set_ylabel("Top-25 recall")
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        fontsize=7,
        handlelength=1.2,
        labelspacing=0.2,
        columnspacing=0.8,
    )
    panel_label(ax, "d", x=-0.3, y=1.12)

    names = {"claude-opus-5-5": "Opus 5.5", "claude-sonnet-5-5": "Sonnet 5.5", "claude-haiku-5-5": "Haiku 5.5"}
    ax = fig.add_axes(rects["e"])
    for k, model in enumerate(discovery["models"]):
        m = discovery["by_model"][model]
        ax.plot([m["recall_only"]["correct_rate"], m["with_tools"]["correct_rate"]], [k, k], color=GREY, lw=0.8)
        _rate(ax, k, m["recall_only"], "correct_rate", "correct_ci95", marker="o", mfc="white", mec="black", ms=5)
        _rate(ax, k, m["with_tools"], "correct_rate", "correct_ci95", marker="o", mfc=BLUE, mec=BLUE, ms=5)
    ax.set_yticks(range(len(discovery["models"])))
    ax.set_yticklabels([names[m] for m in discovery["models"]], fontsize=8)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(1.5, -0.5)
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel("Anomalies diagnosed correctly")
    ax.legend(
        handles=[
            plt.Line2D([], [], ls="", marker="o", mfc="white", mec="black", ms=5, label="from memory"),
            plt.Line2D([], [], ls="", marker="o", mfc=BLUE, mec=BLUE, ms=5, label="with tools"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.22),
        ncol=2,
        fontsize=7.5,
        handletextpad=0.2,
    )
    panel_label(ax, "e", x=-0.4, y=1.12)

    ax = fig.add_axes(rects["f"])
    models = [m for m in names if m in agent["summary"]]
    for k, model in enumerate(models):
        s = agent["summary"][model]
        _rate(ax, k, s, "success_rate", "success_ci95", marker="o", mfc=BLUE, mec=BLUE, ms=5)
        ax.plot(s["grounding_mean"], k + 0.22, ls="", marker="s", mfc="white", mec=RED, ms=4.5, mew=1.0)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([names[m] for m in models], fontsize=8)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(models) - 0.5, -0.5)
    ax.set_xlim(0.6, 1.02)
    runs = agent["summary"][models[0]]["runs"]
    ax.set_xlabel(f"Fraction of {runs} runs per model")
    ax.legend(
        handles=[
            plt.Line2D([], [], ls="", marker="o", mfc=BLUE, mec=BLUE, ms=5, label="tasks solved"),
            plt.Line2D([], [], ls="", marker="s", mfc="white", mec=RED, ms=4.5, label="numbers grounded"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.22),
        ncol=2,
        fontsize=7.5,
        handletextpad=0.2,
        columnspacing=0.8,
    )
    panel_label(ax, "f", x=-0.3, y=1.12)
    if path:
        from .plotting import save

        save(fig, path)
    return fig


def pd_frame(rows):
    import pandas as pd

    return pd.DataFrame(rows)


FAMILIES = ("SE", "BSD sum", "BSD slopes", "EDS", "FIRE", "AFM")
REFERENCE_FAMILY = {
    "Phase (alpha vs beta)": "EDS",
    "Domain (LDPE vs PS)": "FIRE",
    "Phase (Nb bundles vs Cu)": "EDS",
    "Surface relief": "AFM",
}
CONCLUSIONS = (
    ("brass", "Phase (alpha vs beta)", "Brass: phase"),
    ("brass", "Surface relief", "Brass: relief"),
    ("polymer", "Domain (LDPE vs PS)", "Polymer: domain"),
    ("polymer", "Surface relief", "Polymer: relief"),
    ("wire", "Phase (Nb bundles vs Cu)", "Wire: phase"),
    ("wire", "Surface relief", "Wire: relief"),
)


def _family(channel: str) -> str:
    for prefix in ("SE", "EDS", "FIRE", "AFM"):
        if channel.startswith(prefix):
            return prefix
    return channel


def _strength(score: float, metric: str) -> float:
    """Evidence strength on one 0-1 scale: 2 AUC - 1 for a binary conclusion, R² for a continuous one."""
    return max(0.0, 2 * score - 1) if metric == "AUC" else max(0.0, score)


def across_samples_figure(support, path=None):
    """Figure 6: how strongly each channel supports each conclusion on each sample (a), and at what scale (b)."""
    import pandas as pd
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    from .plotting import panel_label

    use_style()
    df = pd.DataFrame(support)
    cmap = LinearSegmentedColormap.from_list("evidence", ["#ffffff", "#c6d4ea", "#6f8fc4", BLUE, "#0d2451"])
    fig = plt.figure(figsize=(FULL_WIDTH_IN, 3.1))
    ax = fig.add_axes([0.13, 0.17, 0.45, 0.72])
    cax = fig.add_axes([0.13, 0.075, 0.45, 0.025])

    strength = np.full((len(CONCLUSIONS), len(FAMILIES)), np.nan)
    for r, (sample, conclusion, _) in enumerate(CONCLUSIONS):
        rows = df[(df["sample"] == sample) & (df.conclusion == conclusion)]
        for c, family in enumerate(FAMILIES):
            options = rows[rows.channel.map(_family) == family]
            if options.empty or REFERENCE_FAMILY[conclusion] == family:
                continue
            best = options.loc[options.score.idxmax()]
            strength[r, c] = _strength(best.score, best.metric)
            ink = "white" if strength[r, c] > 0.55 else "black"
            ax.text(c, r - 0.13, f"{strength[r, c]:.2f}", ha="center", va="center", fontsize=8, color=ink)
            ax.text(
                c,
                r + 0.22,
                f"{best.scale_um:g} µm",
                ha="center",
                va="center",
                fontsize=6.5,
                color="white" if strength[r, c] > 0.55 else "#555555",
            )
    ax.imshow(np.nan_to_num(strength, nan=0.0), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for r, (_, conclusion, _) in enumerate(CONCLUSIONS):
        for c, family in enumerate(FAMILIES):
            if np.isfinite(strength[r, c]):
                continue
            reference = REFERENCE_FAMILY[conclusion] == family
            ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor="#f2f2f2", edgecolor="none"))
            ax.text(
                c,
                r,
                "reference" if reference else "n/a",
                ha="center",
                va="center",
                fontsize=7,
                color="#555555",
                style="normal" if reference else "italic",
            )
    ax.set_xticks(range(len(FAMILIES)))
    ax.set_xticklabels(FAMILIES, fontsize=8)
    ax.set_yticks(range(len(CONCLUSIONS)))
    ax.set_yticklabels([c[2] for c in CONCLUSIONS], fontsize=8.5)
    ax.tick_params(length=0, top=False, right=False)
    for k in range(1, len(FAMILIES)):
        ax.axvline(k - 0.5, color="white", lw=1.0)
    for k in range(1, len(CONCLUSIONS)):
        ax.axhline(k - 0.5, color="white", lw=1.0 if k % 2 else 2.0)
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=cmap), cax=cax, orientation="horizontal")
    bar.set_label("Evidence strength (2 AUC − 1, or out-of-fold R²)", fontsize=8.5)
    bar.ax.tick_params(labelsize=8, length=2)
    bar.outline.set_linewidth(0.6)
    panel_label(ax, "a", x=-0.27, y=1.01)

    ax = fig.add_axes([0.71, 0.17, 0.27, 0.72])
    series = (
        ("brass", "Phase (alpha vs beta)", "BSD sum", "Brass, BSD sum", SAMPLE_MARKERS["brass"], "-"),
        ("polymer", "Domain (LDPE vs PS)", "BSD sum", "Polymer, BSD sum", SAMPLE_MARKERS["polymer"], "-"),
        ("wire", "Phase (Nb bundles vs Cu)", "SE", "Wire, SE (60 µm field)", SAMPLE_MARKERS["wire"], "-"),
        (
            "wire",
            "Phase (Nb bundles vs Cu), 700 um overview",
            "SE",
            "Wire, SE (700 µm field)",
            {**SAMPLE_MARKERS["wire"], "mfc": "white"},
            "--",
        ),
    )
    for sample, conclusion, channel, label, marker, ls in series:
        rows = df[(df["sample"] == sample) & (df.conclusion == conclusion) & (df.channel == channel)]
        rows = rows.sort_values("scale_um")
        style = {**marker, "ms": marker["ms"] - 1.2}
        ax.plot(rows.scale_um, rows.score, ls=ls, lw=0.9, color=marker["mec"], label=label, **style)
    ax.axhline(0.5, color=GREY, lw=0.8, ls=":")
    ax.text(15, 0.505, "chance", ha="right", va="bottom", fontsize=7.5, color="#555555")
    ax.set_xscale("log")
    ax.set_xlim(0.07, 16)
    ax.set_ylim(0.3, 1.0)
    ax.xaxis.set_major_locator(FixedLocator([0.1, 1, 10]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Smoothing scale (µm)")
    ax.set_ylabel("Out-of-fold AUC")
    ax.legend(loc="lower left", fontsize=7.2, handlelength=2.2, borderaxespad=0.3)
    panel_label(ax, "b", x=-0.2, y=1.01)
    if path:
        from .plotting import save

        save(fig, path)
    return fig


def public_benchmarks_figure(diligent, vickers, nfh, path=None):
    """Figure 7: the BSD height model on public data with known geometry (a, b) and on real four-quadrant BSE (c)."""
    from .plotting import panel_label

    use_style()
    fig = plt.figure(figsize=(FULL_WIDTH_IN, 2.6))
    rects = {"a": [0.1, 0.2, 0.24, 0.66], "b": [0.45, 0.2, 0.22, 0.66], "c": [0.77, 0.2, 0.21, 0.66]}

    ax = fig.add_axes(rects["a"])
    objects = sorted(diligent["objects"], key=lambda o: diligent["objects"][o]["least_squares_96_published"])
    for k, name in enumerate(objects):
        row = diligent["objects"][name]
        many, four = row["least_squares_96_published"], row["quadrant_style_4"]
        ax.plot([many, four], [k, k], color=BAND, lw=1.2, zorder=1)
        ax.plot(many, k, "o", ms=4.5, mfc="white", mec="black", mew=0.9, zorder=2)
        ax.plot(four, k, "o", ms=4.5, color=BLUE, zorder=3)
    ax.set_yticks(range(len(objects)))
    ax.set_yticklabels(objects, fontsize=7.5)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(objects) - 0.4, -0.6)
    ax.set_xlim(0, 35)
    ax.set_xlabel("Mean normal error (°)")
    ax.legend(
        handles=[
            plt.Line2D([], [], ls="", marker="o", mfc="white", mec="black", ms=4.5, label="96 lights"),
            plt.Line2D([], [], ls="", marker="o", color=BLUE, ms=4.5, label="4 quadrant lights"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        fontsize=7.5,
        handletextpad=0.2,
        columnspacing=0.8,
    )
    panel_label(ax, "a", x=-0.3, y=1.08)

    ax = fig.add_axes(rects["b"])
    truth = vickers["truth_facet_deg"]
    ax.axhline(truth, color=GREY, ls="--", lw=0.9)
    for facet in range(4):
        values = [run["held_out"][facet]["slope_deg"] for run in vickers["runs"]]
        spread = [run["held_out"][facet]["pixel_slope_iqr_deg"] / 2 for run in vickers["runs"]]
        centre = [run["held_out"][facet]["pixel_slope_median_deg"] for run in vickers["runs"]]
        _interval(ax, facet + 1, None, centre[0] - spread[0], centre[0] + spread[0], NEUTRAL, horizontal=False)
        ax.plot(facet + 1, np.mean(values), "o", ms=5, color=BLUE, zorder=3)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlim(0.5, 4.5)
    ax.set_ylim(18, 26)
    ax.set_xlabel("Held-out facet")
    ax.set_ylabel("Facet slope (°)")
    ax.legend(
        handles=[
            plt.Line2D([], [], ls="", marker="o", color=BLUE, ms=5, label="predicted"),
            plt.Line2D([], [], ls="--", color=GREY, lw=0.9, label=f"indenter, {truth:g}°"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        fontsize=7.5,
        handletextpad=0.3,
        columnspacing=0.8,
    )
    panel_label(ax, "b", x=-0.3, y=1.08)

    ax = fig.add_axes(rects["c"])
    scenes = sorted({v["scene"] for v in nfh["views"]})
    for k, scene in enumerate(scenes):
        r = [v["r"] for v in nfh["views"] if v["scene"] == scene and "r" in v]
        jitter = np.linspace(-0.12, 0.12, len(r))
        ax.plot(k + jitter, r, "o", ms=4.5, mfc="white", mec=BLUE, mew=0.9)
        ax.plot([k - 0.25, k + 0.25], [np.median(r)] * 2, color="black", lw=1.2)
    ax.set_xticks(range(len(scenes)))
    ax.set_xticklabels(scenes)
    ax.set_xlim(-0.6, len(scenes) - 0.4)
    ax.set_ylim(0, 1)
    ax.set_xlabel("NFH-SEM scene")
    ax.set_ylabel("Shape r against depth map")
    panel_label(ax, "c", x=-0.3, y=1.08)
    if path:
        from .plotting import save

        save(fig, path)
    return fig


def transfer_figure(sem_3_19, fill_1_27, holography_3_20, path=None):
    """Figure 8: CLEAR's decision layers on three other challenges' problems, scored by the organisers' own code."""
    from .plotting import panel_label

    use_style()
    fig = plt.figure(figsize=(FULL_WIDTH_IN, 2.7))
    rects = {"a": [0.2, 0.19, 0.19, 0.7], "b": [0.5, 0.19, 0.19, 0.7], "c": [0.79, 0.19, 0.19, 0.7]}

    ax = fig.add_axes(rects["a"])
    baselines = sem_3_19["starter_baselines"]["otsu"]
    ours = sem_3_19["policies"]
    random = sem_3_19["random_upgrade_20_seeds"]
    rows = [
        ("organisers: training mean", ours["training_mean"]["mae_pp"], "black"),
        ("organisers: quality gate", baselines["quality_gate"]["mae_pp"], "black"),
        ("organisers: always high dwell", baselines["always_high"]["mae_pp"], "black"),
        ("random half upgraded (20 seeds)", random["mae_pp_mean"], NEUTRAL),
        ("ours: always low dwell", ours["ours_always_low"]["mae_pp"], BLUE),
        ("ours: upgrade riskiest half", ours["ours_risk_ranked_upgrade"]["mae_pp"], BLUE),
        ("ours: always high dwell", ours["ours_always_high"]["mae_pp"], BLUE),
    ]
    _interval(ax, None, 3, random["mae_pp_min"], random["mae_pp_max"], NEUTRAL)
    for k, (_, value, color) in enumerate(rows):
        ax.plot(value, k, "o", ms=5, color=color, mfc=color if color == BLUE else "white", mec=color)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.5)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlim(8, 17)
    ax.set_xlabel("Carbide fraction error (pp)")
    panel_label(ax, "a", x=-1.0, y=1.02)

    ax = fig.add_axes(rects["b"])
    methods = (
        ("mean fill (organisers' example)", NEUTRAL, "s", "mean fill"),
        ("biharmonic + global std", "black", "D", "global std"),
        ("ours: self-calibrated", BLUE, "o", "ours"),
    )
    ax.axhline(0.9, color=GREY, ls="--", lw=0.9)
    for key, color, marker, label in methods:
        overall = [fill_1_27[d][key]["overall"] for d in fill_1_27]
        ax.plot(
            [o["crps"] for o in overall],
            [o["coverage_90"] for o in overall],
            marker,
            ms=4.5,
            ls="",
            label=label,
            color=color,
            mfc=color if key.startswith("ours") else "white",
            mec=color,
        )
    ax.set_xlim(0, 0.1)
    ax.set_ylim(0.7, 0.95)
    ax.set_xlabel("CRPS (lower is sharper)")
    ax.set_ylabel("Coverage of 90% intervals")
    ax.legend(loc="lower left", fontsize=7, handletextpad=0.2, labelspacing=0.3)
    panel_label(ax, "b", x=-0.3, y=1.02)

    ax = fig.add_axes(rects["c"])
    stress = holography_3_20["stress"]
    drifts = [0.0] + [float(name.split("_")[1]) for name in stress if name.startswith("drift_")]
    names = ["clean"] + [name for name in stress if name.startswith("drift_")]
    series = (
        ("quality_gate", "black", "organisers' gate"),
        ("ours_physics_prior", BLUE, "ours"),
        ("ours_physics_plugin", NEUTRAL, "ours, no prior"),
    )
    for key, color, label in series:
        accepted = [stress[n][key]["n_accepted"] for n in names]
        wrong = [stress[n][key]["n_wrong"] for n in names]
        ax.plot(drifts, accepted, "-o", color=color, ms=3.5, lw=1.0, label=label)
        ax.plot(drifts, wrong, "--", color=color, lw=0.9, marker="x", ms=3.5)
    ax.set_xlabel("Unmodelled drift (rad per pair)")
    ax.set_ylabel("Scenes of 300")
    ax.set_xlim(-0.005, 0.065)
    ax.set_ylim(0, 100)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.2), fontsize=7, handlelength=1.6)
    ax.text(0.0, 14, "dashed: wrongly accepted", ha="left", fontsize=7, color=GREY)
    panel_label(ax, "c", x=-0.3, y=1.02)
    if path:
        from .plotting import save

        save(fig, path)
    return fig
