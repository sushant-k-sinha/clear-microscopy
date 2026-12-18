"""Export registered, downsampled channels and summed spectra to data/processed/ (requires the challenge package).

Usage: python scripts/make_processed_data.py
"""

from __future__ import annotations

import numpy as np

from clear_microscopy import stacks
from clear_microscopy.data import PROCESSED, downsample, load


def brass_extra(stack) -> dict:
    sfs = load("brass", "SEM_BSD_AFM/height_shape_from_shading_processed.tif")
    cube = np.asarray(load("brass", "EDS/eds_spectral_cube_counts.npy").data)
    return {
        "shape-from-shading height (baseline)": downsample(sfs.data, 2),
        "EDS summed spectrum": cube.reshape(-1, cube.shape[-1]).sum(0),
        "EDS energy eV": np.asarray(load("brass", "EDS/eds_spectral_energy_eV.npy").data),
    }


def polymer_extra(stack) -> dict:
    folder = "fine_area/"
    sfs = load("polymer", folder + "SEM_BSD_AFM/bsd_height_shape_from_shading.tif")
    cube = np.asarray(load("polymer", folder + "EDS/eds_spectral_cube_counts.npy").data)
    return {
        "shape-from-shading height (baseline)": downsample(sfs.data, 2),
        "EDS summed spectrum": cube.reshape(-1, cube.shape[-1]).sum(0),
        "EDS energy eV": np.asarray(load("polymer", folder + "EDS/eds_spectral_energy_eV.npy").data),
    }


def wire_extra(stack) -> dict:
    folder = "AFM_SEM_EDS/"
    extra = {"overview SE": downsample(load("wire", folder + "se_700um_1000px.tif").data, 2)}
    for element in ("Nb", "Cu", "Sn"):
        extra[f"overview EDS {element}"] = downsample(load("wire", folder + f"eds_{element}_700um_1000px.tif").data, 2)
    return extra


EXTRA = {"brass": brass_extra, "polymer": polymer_extra, "wire": wire_extra}


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for sample in ("brass", "polymer", "wire"):
        stack = stacks.build(sample)
        path = PROCESSED / f"{sample}.npz"
        stacks.save_processed(stack, path, EXTRA[sample](stack))
        print(f"{sample:8s} {path.stat().st_size / 1e6:5.1f} MB  {path.relative_to(PROCESSED.parent.parent)}")


if __name__ == "__main__":
    main()
