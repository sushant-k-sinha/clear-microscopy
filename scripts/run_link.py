"""How much the alignment of the channels matters: brass height from the BSD detector against AFM, with the AFM
placed by its sidecar coordinates, by the landmark alignment shipped in the package, and by our
registration; and on the wire, how far the Nb-rich bundles stand above the Cu matrix with the package's coordinates
and with our registration (95% interval over registration-posterior draws). Also lists the size of every registered
offset. Writes results/link.json.

Usage: python scripts/run_link.py
"""

from __future__ import annotations

import json

import numpy as np

from clear_microscopy import align, contrast, stacks
from clear_microscopy.bsd import pearson
from clear_microscopy.data import RESULTS, load

FOLDER = "SEM_BSD_AFM/"


def wire_bundle_relief(draws: int = 20, seed: int = 0) -> dict:
    """Nb-rich bundles against the Cu matrix: AFM height difference and its correlation with EDS Nb - Cu."""
    out = {}
    for name, registered in (("package coordinates", False), ("our registration", True)):
        stack = stacks.build("wire", registered=registered)
        out[name] = contrast.phase_relief(stack.height_um, stack.material["EDS Nb"], stack.material["EDS Cu"])
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(draws):
        material, height = stack.redraw(rng)
        differences.append(contrast.phase_relief(height, material["EDS Nb"], material["EDS Cu"])["difference_nm"])
    out["our registration"]["ci95_nm"] = [float(v) for v in np.percentile(differences, [2.5, 97.5])]
    out["draws"], out["seed"] = draws, seed
    return out


def main() -> None:
    sfs = load("brass", FOLDER + "height_shape_from_shading_processed.tif")
    afm = load("brass", FOLDER + "afm_height_trace_processed.tif")
    landmark = load("brass", FOLDER + "afm_height_trace_processed_feature_aligned_to_sem.tif").data
    pair = align.load_offsets("brass")["brass: AFM height -> BSD height"]
    placements = {
        "sidecar coordinates": align.place(afm.data, afm.extent, sfs.extent, sfs.shape),
        "supplied landmark alignment": landmark,
        "our registration": align.place(afm.data, afm.extent, sfs.extent, sfs.shape, pair["transform"]),
    }
    agreement = {name: round(float(pearson(sfs.data, placed)), 3) for name, placed in placements.items()}
    offsets = []
    for sample in ("brass", "polymer", "wire"):
        for row in align.load_offsets(sample).values():
            offsets.append(
                {
                    "sample": sample,
                    "pair": row["pair"],
                    "offset_um": float(np.hypot(*row["offset_um"])),
                    "sigma_um": float(np.hypot(*row["sigma_um"])),
                    "trust": row["trust"],
                }
            )
    out = {
        "brass_bsd_height_vs_afm_r": agreement,
        "wire_bundle_relief": wire_bundle_relief(),
        "offsets": offsets,
        "note": (
            "r is the Pearson correlation between the shape-from-shading baseline height and AFM height on the SEM "
            "grid."
        ),
    }
    (RESULTS / "link.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(agreement))
    print(json.dumps(out["wire_bundle_relief"]))
    for row in offsets:
        size = f"{row['offset_um']:6.2f} um, sigma {row['sigma_um']:.3f} um"
        print(f"{row['sample']:8s} {size}  {row['trust']:8s} {row['pair']}")


if __name__ == "__main__":
    main()
