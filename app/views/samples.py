import json
import re
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from clear_microscopy import samples
from clear_microscopy.data import PROJECT, RESULTS
from clear_microscopy.plotting import image_axes, panel_label, scale_bar, use_style
from common import header, show, status_colours, stretch

header(
    "Add a sample",
    "Do the same steps run on a sample they were not built for? Describe its files once, then analyse it here.",
    "Any sample, from one description file",
    label="new samples",
)

TEMPLATE = """{
  "name": "my_sample",
  "title": "My sample",
  "root": "data/my_sample",
  "grid": {"channel": "SE", "bin": 1},
  "channels": {
    "SE": {"role": "electron", "file": "se.tif", "extent_um": [0, 50, 0, 50]},
    "EDS Fe": {"role": "material", "file": "eds_fe.tif", "extent_um": [0, 50, 0, 50],
               "register": {"fixed": "SE", "search_um": 5}},
    "AFM height": {"role": "height", "file": "afm.tif", "extent_um": [10, 30, 10, 30],
                   "register": {"fixed": "SE", "search_um": 10}}
  },
  "request": {"k": 5}
}"""
POLICY_NAMES = {"random": "random order", "greedy_proxy": "rank by the obvious proxy", "spatial_gp": "spatial GP"}


def fixed_of(spec: dict) -> str:
    settings = spec.get("register")
    if not settings:
        return "stored coordinates"
    fixed = settings.get("fixed", "grid channel")
    return fixed if isinstance(fixed, str) else fixed["file"]


def preview_figure(outcome: dict, path) -> None:
    with np.load(path) as z:
        images = {key: z[key] for key in z.files}
    factor = max(1, int(np.ceil(max(outcome["grid"]["shape"]) / 400)))
    pixel_um = outcome["pixel_um"] * factor
    width_um = images[next(iter(images))].shape[1] * pixel_um
    bar_um = max(v * 10**e for e in range(-2, 4) for v in (1, 2, 5) if v * 10**e <= width_um / 4)
    use_style()
    fig, axes = plt.subplots(1, len(images), figsize=(3.3 * len(images), 3.3), squeeze=False)
    for k, (ax, (name, image)) in enumerate(zip(axes[0], images.items(), strict=True)):
        if name.startswith("electron"):
            ax.imshow(stretch(image), cmap="gray")
        else:
            ax.imshow(np.ma.masked_invalid(image), cmap="viridis")
        image_axes(ax)
        scale_bar(ax, pixel_um, bar_um)
        panel_label(ax, chr(97 + k))
    show(fig)
    names = [name.replace("(um)", "(µm)") for name in images]
    st.caption(" · ".join(f"({chr(97 + k)}) {name}" for k, name in enumerate(names)) + f" · scale bar {bar_um:g} µm")


def show_results(outcome: dict, folder) -> None:
    ran = [step for step in ("explain", "height", "recommend") if step in outcome]
    st.markdown(
        f"**Steps run:** registration, data checks, {', '.join(ran) or 'none of the analysis steps'}.  \n"
        + "".join(f"**Not run, {step}:** {reason}.  \n" for step, reason in outcome["skipped"].items())
    )
    if (folder / "preview.npz").exists():
        preview_figure(outcome, folder / "preview.npz")
    if outcome["registrations"]:
        st.markdown("**Registration** (offset that places each channel on the grid, with its uncertainty)")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "channel": r["pair"].split(": ", 1)[1].split(" -> ")[0],
                        "registered to": Path(r["pair"].split(" -> ")[1]).name,
                        "offset x (µm)": r["offset_um"][0],
                        "offset y (µm)": r["offset_um"][1],
                        "1 s.d. (µm)": max(r["sigma_um"]),
                        "trust": r["trust"],
                    }
                    for r in outcome["registrations"]
                ]
            )
            .pipe(status_colours, "trust", {"high": "good", "medium": "caution", "low": "bad"})
            .format(precision=3),
            hide_index=True,
        )
    if "explain" in outcome:
        st.markdown("**Contrast explanation** per electron channel")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "channel": e["channel"],
                        "features": e["n_features"],
                        "explained": e["n_explained"],
                        "labels": ", ".join(f"{k} {v}" for k, v in e["label_counts"].items()),
                        "out-of-sample R²": round(e["evidence_weights"].get("total R2", float("nan")), 2),
                    }
                    for e in outcome["explain"]
                ]
            ),
            hide_index=True,
        )
    if "height" in outcome:
        mean = outcome["height"]["mean"]
        st.markdown(f"**BSD height anchored to AFM** (held out by quadrant; baseline: {outcome['height']['baseline']})")
        st.dataframe(
            pd.DataFrame(
                {
                    "ours": {"height error (nm)": mean["fused_abs_rmse_nm"], "shape r": mean["stacked_shape_r"]},
                    "baseline": {"height error (nm)": mean["sfs_abs_abs_rmse_nm"], "shape r": mean["sfs_abs_shape_r"]},
                }
            ).round(2)
        )
    if "recommend" in outcome:
        rec = outcome["recommend"]
        st.markdown(f"**Planner**, {rec['request']} ({rec['candidates']} features under the AFM, 20 random starts)")
        table = pd.DataFrame(rec["summary"]).set_index("policy").rename(index=POLICY_NAMES)
        st.dataframe(
            table[["minutes_to_all_top_k", "recall_when_ours_stops", "value_when_ours_stops"]]
            .rename(
                columns={
                    "minutes_to_all_top_k": "AFM minutes to the whole top k",
                    "recall_when_ours_stops": "recall when ours stops",
                    "value_when_ours_stops": "value when ours stops",
                }
            )
            .round(2)
        )


ROLES = ["electron", "quadrant", "material", "height"]
EXAMPLE_ROWS = pd.DataFrame(
    [
        {"channel": "SE", "role": "electron", "file": "se.tif", "quadrant": "", "extent_um": "0, 50, 0, 50",
         "register_to": "", "search_um": None},
        {"channel": "EDS Fe", "role": "material", "file": "eds_fe.tif", "quadrant": "", "extent_um": "0, 50, 0, 50",
         "register_to": "SE", "search_um": 5.0},
        {"channel": "AFM height", "role": "height", "file": "afm.tif", "quadrant": "", "extent_um": "10, 30, 10, 30",
         "register_to": "SE", "search_um": 10.0},
    ]
)  # fmt: skip


def description_from_form(name: str, title: str, root: str, grid: str, binning: int, rows: pd.DataFrame) -> dict:
    channels = {}
    for row in rows.dropna(subset=["channel", "role", "file"]).itertuples():
        spec = {"role": row.role, "file": row.file.strip()}
        if row.quadrant:
            spec["quadrant"] = row.quadrant
        if isinstance(row.extent_um, str) and row.extent_um.strip():
            spec["extent_um"] = [float(v) for v in row.extent_um.replace(",", " ").split()]
        if isinstance(row.register_to, str) and row.register_to.strip():
            settings = {"fixed": row.register_to.strip()}
            if pd.notna(row.search_um):
                settings["search_um"] = float(row.search_um)
            spec["register"] = settings
        channels[str(row.channel).strip()] = spec
    return {
        "name": name,
        "title": title,
        "root": root,
        "grid": {"channel": grid, "bin": int(binning)},
        "channels": channels,
    }


with st.expander("Describe a new sample", icon=":material/edit_note:"):
    st.caption(
        "One row per file. Extents are pixel-centre coordinates in micrometres (x0, x1, y0, y1); leave them empty when "
        "a JSON sidecar with the same name sits next to the file. Fill in register_to to align a channel to another "
        "one; leave it empty to trust the stored coordinates. The four BSD quadrants are rows with role quadrant and "
        "NE, NW, SE or SW."
    )
    with st.form("describe"):
        c1, c2, c3, c4 = st.columns([1.2, 1.6, 1, 0.6])
        new_name = c1.text_input("Short name", "my_sample", help="Letters, digits, - and _ only")
        new_title = c2.text_input("Title", "My sample")
        new_grid = c3.text_input("Grid channel", "SE", help="The channel whose pixels define the common grid")
        new_bin = c4.number_input("Binning", min_value=1, max_value=8, value=1)
        new_root = st.text_input("Data folder", "data/my_sample", help="Relative to the repository, or absolute")
        rows = st.data_editor(
            EXAMPLE_ROWS,
            num_rows="dynamic",
            hide_index=True,
            column_config={
                "role": st.column_config.SelectboxColumn("role", options=ROLES, required=True),
                "quadrant": st.column_config.SelectboxColumn("quadrant", options=["", "NE", "NW", "SE", "SW"]),
                "extent_um": st.column_config.TextColumn("extent (µm)"),
                "register_to": st.column_config.TextColumn("register to"),
                "search_um": st.column_config.NumberColumn("search (µm)", min_value=0.5, max_value=200.0),
            },
        )
        saved = st.form_submit_button("Save description", type="primary")
    if saved:
        target = PROJECT / "samples" / f"{new_name}.json"
        if not re.fullmatch(r"[A-Za-z0-9_-]+", new_name):
            st.error("The short name may contain only letters, digits, - and _.")
        elif target.exists():
            st.error(f"`samples/{new_name}.json` already exists; choose another short name.")
        else:
            try:
                desc = description_from_form(new_name, new_title, new_root, new_grid, new_bin, rows)
                target.write_text(json.dumps(desc, indent=2) + "\n")
                samples.load_description(target)
            except (ValueError, KeyError) as error:
                target.unlink(missing_ok=True)
                st.error(f"The description is not complete: {error}")
            else:
                st.success(f"Saved `samples/{new_name}.json`. Choose it below and press *Analyse this sample*.")

descriptions = {}
for path in sorted((PROJECT / "samples").glob("*.json")):
    try:
        descriptions[path] = samples.load_description(path)
    except (ValueError, KeyError, json.JSONDecodeError) as error:
        st.warning(f"{path.name}: {error}")

if not descriptions:
    st.info("No sample descriptions in `samples/` yet; see *Add your own sample* below.")
else:
    path = st.selectbox("Description", list(descriptions), format_func=lambda p: descriptions[p].get("title", p.stem))
    desc = descriptions[path]
    folder = RESULTS / "samples" / desc["name"]
    st.dataframe(
        pd.DataFrame(
            [
                {"channel": n, "role": s["role"], "file": s.get("file", s.get("cube")), "placed by": fixed_of(s)}
                for n, s in desc["channels"].items()
            ]
        ),
        hide_index=True,
    )
    has_data = desc["root"].exists()
    left, right = st.columns([1, 3])
    run = left.button("Analyse this sample", disabled=not has_data, type="primary")
    status = "found" if has_data else "not found"
    right.caption(f"`{path.relative_to(PROJECT)}` · data folder {status} · about a minute per sample")
    if run:
        with st.spinner("Registering the channels, explaining the contrast, anchoring heights, replaying the planner"):
            done = subprocess.run(
                [sys.executable, str(PROJECT / "scripts" / "analyse_sample.py"), str(path)],
                cwd=PROJECT,
                capture_output=True,
                text=True,
            )
        if done.returncode == 0:
            st.success("Analysis finished.")
        else:
            st.error("The analysis failed; the last lines of its log follow.")
            st.code(done.stderr[-2000:])
    if (folder / "summary.json").exists():
        show_results(json.loads((folder / "summary.json").read_text()), folder)
    else:
        st.info("Not analysed yet.")

with st.expander("The description format, for files written by hand"):
    st.markdown(
        "1. Put the files (TIFF or NumPy arrays) in a folder, for example `data/my_sample/`.\n"
        "2. Write `samples/my_sample.json`: one entry per file with its role (`electron`, `quadrant`, `material` or "
        "`height`), its extent in micrometres (or a JSON sidecar), and which channel to register it to. The full "
        "format is described in `src/clear_microscopy/samples.py`.\n"
        "3. Reload this page and press *Analyse this sample*, or run "
        "`python scripts/analyse_sample.py samples/my_sample.json`.\n\n"
        "Steps that the channels do not support are skipped with the reason: the contrast explanation needs "
        "composition evidence and an AFM height; BSD height needs the four quadrants and an AFM height; the planner "
        "needs enough detected features under the AFM to score."
    )
    st.code(TEMPLATE, language="json")
