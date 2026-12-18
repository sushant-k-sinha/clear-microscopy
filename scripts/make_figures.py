"""Every figure of the README, the notebooks and the reports, from results/ and data/processed/ -> figures/.

Usage: python scripts/make_figures.py [--only 1 2 ...]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from clear_microscopy import figures, stacks
from clear_microscopy.data import FIGURES, PROCESSED, RESULTS


def result(name: str):
    return json.loads((RESULTS / f"{name}.json").read_text())


def figure_1() -> None:
    certified, segmentation = result("eds_certified")["test"], result("segmentation")
    link, geometry = result("link")["brass_bsd_height_vs_afm_r"], result("geometry")
    vickers, beps = result("vickers"), result("beps")
    synthetic, agent = result("contrast_synthetic"), result("agent_tasks")["summary"]
    ours = next(r for r in beps["summary"] if r["policy"] == "ours" and np.isclose(r["fraction_measured"], 0.04))
    intended = ("alpha phase from BSD sum, 2 um", "LDPE domains from BSD sum", "Nb bundles from SE")
    aucs = [r["registered"] for r in segmentation if r["metric"] == "auc" and r["task"] in intended]
    replay = next(r for r in result("recommend")["instrument_replay"] if r["dose"] == 0.02 and r["policy"] == "voi")
    opus = agent["claude-opus-5-5"]
    k_values = geometry["k_by_band"]["summary_r_above_0.8"]
    public = [
        f"NIST and BAM certified\nspectra: false element\nclaims {certified['naive']['false_accept'][0]:.0%} → "
        f"{certified['audit']['false_accept'][0]:.0%}",
        "",
        f"synthetic scenes with\nknown causes: label\naccuracy {synthetic['accuracy_mean']['cause_model']:.0%}",
        f"DiLiGenT, Vickers imprint,\nNFH-SEM: held-out facet\n{vickers['held_out_slope_deg_range'][0]:.1f}–"
        f"{vickers['held_out_slope_deg_range'][1]:.1f}° (true 22°)",
        f"DKL-BEPS PbTiO$_3$: {ours['recall_mean']:.0%}\nof the top 25 found\nafter measuring 4%",
    ]
    in_situ = [
        "12 of 20 shipped\nelement maps not\nsupported",
        f"BSD height vs AFM:\nr = {link['supplied landmark alignment']:.2f} → "
        f"{link['our registration']:.2f}\nafter registration",
        f"segmentation vs an\nindependent channel:\nAUC {min(aucs):.2f}–{max(aucs):.2f}",
        f"$k$ = {k_values['brass']['median']:.1f} (brass), "
        f"{k_values['polymer']['median']:.0f}\n(polymer): a thin\nfilm on silicon",
        f"Brass request answered\nin {replay['stop_minutes']:.0f} min; Claude Opus\n"
        f"5.5 solves {opus['success']} of {opus['runs']} tasks",
    ]
    figures.pipeline_figure(public, in_situ, FIGURES / "fig1_pipeline.png")


def figure_2() -> None:
    _, extra = stacks.load_processed("polymer")
    spectrum = (np.asarray(extra["EDS energy eV"]) / 1000, np.asarray(extra["EDS summed spectrum"]))
    figures.check_figure(
        result("segmentation"),
        result("link")["brass_bsd_height_vs_afm_r"],
        spectrum,
        result("eds_audit")["polymer"]["rows"],
        result("ta_escape"),
        result("eds_certified")["test"],
        FIGURES / "fig2_check_and_link.png",
    )


def figure_3() -> None:
    images = {}
    for sample, channel in (("brass", "SE"), ("polymer", "BSD sum"), ("wire", "SE")):
        stack, _ = stacks.load_processed(sample)
        images[sample] = (stack.electron[channel], stack.extent, stack.pixel_um)
    figures.explain_figure(
        images,
        pd.read_csv(RESULTS / "contrast_features.csv"),
        result("contrast")["channels"],
        result("contrast_synthetic"),
        FIGURES / "fig3_explain_contrast.png",
    )


def figure_4() -> None:
    figures.geometry_figure(
        np.load(PROCESSED / "height_brass.npz"),
        np.load(PROCESSED / "height_polymer.npz"),
        result("geometry"),
        result("monte_carlo_thin_film"),
        FIGURES / "fig4_anchor_heights.png",
    )


def figure_5() -> None:
    stack, _ = stacks.load_processed("brass")
    recommend = result("recommend")
    figures.recommend_figure(
        (stack.electron["SE"], stack.extent, stack.pixel_um),
        recommend["brass_candidate_table"],
        recommend["request_replay"],
        pd.read_csv(RESULTS / "recommend_instrument_replay.csv"),
        result("beps"),
        result("discovery"),
        result("agent_tasks"),
        FIGURES / "fig5_recommend.png",
    )


def figure_6() -> None:
    figures.across_samples_figure(result("signal_support"), FIGURES / "fig6_across_samples.png")


def figure_7() -> None:
    figures.public_benchmarks_figure(
        result("diligent"), result("vickers"), result("nfh_height"), FIGURES / "fig7_public_benchmarks.png"
    )


def figure_8() -> None:
    figures.transfer_figure(
        result("transfer_3_19"),
        result("transfer_1_27"),
        result("transfer_3_20"),
        FIGURES / "fig8_transfer.png",
    )


FIGURES_BY_NUMBER = {
    1: figure_1,
    2: figure_2,
    3: figure_3,
    4: figure_4,
    5: figure_5,
    6: figure_6,
    7: figure_7,
    8: figure_8,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="*", type=int, choices=sorted(FIGURES_BY_NUMBER))
    FIGURES.mkdir(exist_ok=True)
    for number in parser.parse_args().only or sorted(FIGURES_BY_NUMBER):
        FIGURES_BY_NUMBER[number]()
        print(f"figure {number} written")


if __name__ == "__main__":
    main()
