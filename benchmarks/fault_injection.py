"""Planted faults: do the data checks catch wrong scan sizes and structureless element maps, and stay quiet otherwise?

Protocol (fixed before the first run, Dec 17, 2026):
- Wrong scan-size metadata. For the three registered pairs that have a field-of-view check (brass AFM, polymer FIRE,
  wire 20 um AFM), the moving channel's stated field is scaled about its centre by 1/3, 1/2, 2 and 3 (planted faults)
  or left at 1 (clean control), with Gaussian noise of 0.5 times the image's standard deviation added (seeds 0-4).
  The check is the shipped ``align.field_of_view_check``; a fault counts as caught when it reports a mismatch and its
  best factor undoes the planted one within one step of its factor grid.
- Structureless element maps. Every shipped element map of the brass and wire packages that the element-map audit
  supports, as structured controls, against two kinds of planted noise map: Poisson counts with the map's mean, and
  the map's own pixels randomly shuffled (same histogram, no structure); 20 seeds each. The check is the shipped
  criterion (lag-1 autocorrelation below 0.05 flags a map as carrying no spatial information).
- Reported: detection rate per fault with Wilson 95% intervals, and the false-alarm rate on the controls.
- Not tested, because no check exists: swapped or unbalanced BSD quadrants, which would bias slopes silently.

Writes results/fault_injection.json. Needs the challenge package. About five minutes.
"""

from __future__ import annotations

import json
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

from clear_microscopy import align, checks, stats
from clear_microscopy.data import RESULTS, load

FOV_FACTORS = (1 / 3, 0.5, 1.0, 2.0, 3.0)
FOV_SEEDS = range(5)
FOV_GRID = np.array([1 / 4, 1 / 3, 0.4, 0.5, 2 / 3, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0])
MAP_SEEDS = range(20)
LAG1_THRESHOLD = 0.05  # as in checks.metadata_checks
STRUCTURED_MAPS = {
    "brass": ("EDS/eds_Cu_element_map.tif", "EDS/eds_Zn_element_map.tif"),
    "wire": (
        "AFM_SEM_EDS/eds_Nb_60um_1000px.tif",
        "AFM_SEM_EDS/eds_Cu_60um_1000px.tif",
        "AFM_SEM_EDS/eds_Sn_60um_1000px.tif",
        "AFM_SEM_EDS/eds_Nb_700um_1000px.tif",
        "AFM_SEM_EDS/eds_Cu_700um_1000px.tif",
        "AFM_SEM_EDS/eds_Sn_700um_1000px.tif",
    ),
}


def _scaled(extent, factor: float):
    cx, cy = (extent[0] + extent[1]) / 2, (extent[2] + extent[3]) / 2
    return (cx + (extent[0] - cx) * factor, cx + (extent[1] - cx) * factor, cy + (extent[2] - cy) * factor,
            cy + (extent[3] - cy) * factor)  # fmt: skip


def field_of_view_job(job: tuple) -> dict:
    warnings.filterwarnings("ignore")
    sample, name, index, search_um, factor, seed = job
    pair = align.PAIRS[sample][index]
    fixed, fixed_extent = pair.fixed.load(sample)
    moving, moving_extent = pair.moving.load(sample)
    moving = np.asarray(moving, float)
    moving = moving + np.random.default_rng(seed).normal(0, 0.5 * np.nanstd(moving), moving.shape)
    result = align.field_of_view_check(
        fixed,
        fixed_extent,
        moving,
        _scaled(moving_extent, factor),
        search_um=search_um * max(factor, 1.0),
        coarse_px_um=max(pair.coarse_px_um, 0.25),
        prep_fixed=pair.prep_fixed,
        prep_moving=pair.prep_moving,
    )
    target = 1.0 / factor  # the correction that undoes the planted scaling
    step = np.abs(np.log(FOV_GRID[1:] / FOV_GRID[:-1])).max()
    recovered = abs(np.log(result["best"]["factor"] / target)) <= step + 1e-9
    planted = abs(factor - 1.0) > 1e-9
    return {
        "check": name,
        "factor": factor,
        "seed": seed,
        "planted": planted,
        "flagged": result["mismatch"],
        "best_factor": result["best"]["factor"],
        "caught": bool(result["mismatch"] and recovered) if planted else None,
    }


def lag1(image) -> float:
    return checks._lag1_autocorrelation(np.asarray(image, float))


def map_rows() -> list[dict]:
    rows = []
    for sample, paths in STRUCTURED_MAPS.items():
        for path in paths:
            image = np.asarray(load(sample, path).data, float)
            rows.append({"map": path, "kind": "shipped map", "seed": None, "lag1": lag1(image)})
            finite = image[np.isfinite(image)]
            for seed in MAP_SEEDS:
                rng = np.random.default_rng(seed)
                poisson = rng.poisson(max(finite.mean(), 1e-9), image.shape).astype(float)
                shuffled = image.copy()
                shuffled[np.isfinite(image)] = rng.permutation(finite)
                rows.append({"map": path, "kind": "Poisson noise", "seed": seed, "lag1": lag1(poisson)})
                rows.append({"map": path, "kind": "shuffled pixels", "seed": seed, "lag1": lag1(shuffled)})
    for row in rows:
        row["flagged"] = row["lag1"] < LAG1_THRESHOLD
    return rows


def rate(flags) -> dict:
    flags = list(flags)
    k = int(sum(flags))
    return {
        "rate": k / len(flags) if flags else float("nan"),
        "n": len(flags),
        "ci95": list(stats.wilson_interval(k, len(flags))),
    }


def main() -> None:
    jobs = [
        (sample, name, index, search_um, factor, seed)
        for sample, group in align.FIELD_OF_VIEW_CHECKS.items()
        for name, index, search_um in group
        if "labelled 60 um" not in name  # that scan's metadata is already wrong; it is reported by the checks
        for factor in FOV_FACTORS
        for seed in FOV_SEEDS
    ]
    with Pool(8) as pool:
        fov = pd.DataFrame(pool.map(field_of_view_job, jobs))
    maps = pd.DataFrame(map_rows())
    summary = {
        "field_of_view": {
            "caught_by_factor": {
                f"{factor:.3g}": rate(fov[(fov.factor == factor)].caught) for factor in FOV_FACTORS if factor != 1.0
            },
            "caught_by_check": {name: rate(group[group.planted].caught) for name, group in fov.groupby("check")},
            "false_alarm": rate(fov[~fov.planted].flagged),
        },
        "structureless_maps": {kind: rate(group.flagged) for kind, group in maps.groupby("kind")},
        "lag1_of_shipped_maps": maps[maps.kind == "shipped map"][["map", "lag1"]].round(3).to_dict("records"),
    }
    out = {
        "protocol": __doc__.split("Protocol")[1].split("Writes")[0].strip(),
        "summary": summary,
        "field_of_view_runs": fov.to_dict("records"),
    }
    (RESULTS / "fault_injection.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in summary.items() if k != "lag1_of_shipped_maps"}, indent=1, default=float))


if __name__ == "__main__":
    main()
