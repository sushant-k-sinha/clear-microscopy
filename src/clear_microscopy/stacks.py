"""Registered stacks: every channel of a sample placed on the electron-image grid.

Electron-image channels (SE, BSD) define the grid. Independent evidence is placed onto it with the registered
transforms: composition from EDS (brass Zn/(Cu+Zn); wire Nb, Cu, Sn maps) or, on the polymer where EDS sees only the
silicon substrate, FIRE stiffness and adhesion; relief from AFM height. ``redraw`` re-places that evidence under a draw
from the registration posterior, so any downstream number can carry alignment uncertainty.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from . import align, bsd, eds
from .data import downsample, downsampled_extent, fill_nan, load


@dataclass
class Stack:
    """Channels of one sample on a common grid."""

    sample: str
    pixel_um: float
    extent: tuple
    shape: tuple
    electron: dict  # electron-image channels (SE, BSD sum, BSD slope signals)
    material: dict  # composition or phase evidence (NaN outside coverage)
    height_um: np.ndarray  # AFM height (NaN outside coverage)
    quadrants: dict = field(default_factory=dict)
    redraw: Callable | None = None  # rng -> (material, height_um) under a registration-posterior draw
    sources: dict = field(default_factory=dict)

    @property
    def covered(self):
        """Pixels where every piece of independent evidence exists."""
        mask = np.isfinite(self.height_um)
        for value in self.material.values():
            mask &= np.isfinite(value)
        return mask

    def with_evidence(self, material: dict, height_um) -> Stack:
        """A copy of the stack with re-placed evidence (for registration-posterior draws)."""
        return Stack(
            self.sample,
            self.pixel_um,
            self.extent,
            self.shape,
            self.electron,
            material,
            height_um,
            self.quadrants,
            self.redraw,
            self.sources,
        )


def _transform(pair: dict, registered: bool) -> dict:
    """The registered transform of a pair, or the identity (the package's own coordinates)."""
    return pair["transform"] if registered else align.IDENTITY


def _grid(channel, factor):
    extent = downsampled_extent(channel.extent, channel.shape, factor)
    return extent, (channel.shape[0] // factor, channel.shape[1] // factor), channel.pixel_um * factor


def brass(factor: int = 2, registered: bool = True) -> Stack:
    folder = "SEM_BSD_AFM/"
    offsets = align.load_offsets("brass")
    sem = load("brass", folder + "sem_secondary_electron.tif")
    extent, shape, pixel_um = _grid(sem, factor)
    quadrants = {k: downsample(fill_nan(load("brass", folder + f"bsd_{k}.tif").data), factor) for k in bsd.QUADRANTS}
    sx, sy = bsd.slope_signals(quadrants)
    electron = {
        "SE": downsample(sem.data, factor),
        "BSD sum": bsd.total_signal(quadrants),
        "BSD x-slope": sx,
        "BSD y-slope": sy,
    }
    afm = load("brass", folder + "afm_height_trace_processed.tif")
    cube = load("brass", "EDS/eds_spectral_cube_counts.npy")
    energy_ev = np.asarray(load("brass", "EDS/eds_spectral_energy_eV.npy").data)
    counts = np.asarray(cube.data)
    cu, cu_gross = eds.line_map(counts, energy_ev, 8.048)
    zn, zn_gross = eds.line_map(counts, energy_ev, 8.639)
    ratio = eds.ratio_with_ci(zn, zn_gross, cu, cu_gross)[0]
    afm_pair, eds_pair = offsets["brass: AFM height -> BSD height"], offsets["brass: EDS counts -> BSD height"]

    def build(t_afm, t_eds):
        material = {"EDS Zn/(Cu+Zn)": align.place(ratio, cube.extent, extent, shape, t_eds)}
        return material, align.place(afm.data, afm.extent, extent, shape, t_afm)

    material, height = build(_transform(afm_pair, registered), _transform(eds_pair, registered))

    def redraw(rng):
        return build(align.sample_transforms(afm_pair, 1, rng)[0], align.sample_transforms(eds_pair, 1, rng)[0])

    return Stack(
        "brass",
        pixel_um,
        extent,
        shape,
        electron,
        material,
        height,
        quadrants,
        redraw,
        {"material": "EDS Zn/(Cu+Zn), K lines, 0.44 um pixels", "height": "AFM height (trace)"},
    )


def polymer(factor: int = 2, registered: bool = True) -> Stack:
    folder = "fine_area/SEM_BSD_AFM/"
    offsets = align.load_offsets("polymer")
    grid_channel = load("polymer", folder + "bsd_composition.tif")
    extent, shape, pixel_um = _grid(grid_channel, factor)
    quadrants = {
        k: downsample(fill_nan(load("polymer", folder + f"bsd_{k.lower()}.tif").data), factor) for k in bsd.QUADRANTS
    }
    sx, sy = bsd.slope_signals(quadrants)
    se = load("polymer", folder + "sem_se_7p5kV.tif")
    se_pair = offsets["polymer: SE 7.5 kV vs BSD composition (control)"]
    electron = {
        "SE 7.5 kV": align.place(se.data, se.extent, extent, shape, _transform(se_pair, registered)),
        "BSD sum": bsd.total_signal(quadrants),
        "BSD x-slope": sx,
        "BSD y-slope": sy,
    }
    stiffness = load("polymer", folder + "fire_stiffness_trace.tif")
    adhesion = load("polymer", folder + "fire_adhesion_trace.tif")
    topography = load("polymer", folder + "fire_topography_trace_processed.tif")
    log_stiffness = np.log(np.clip(stiffness.data, np.nanpercentile(stiffness.data, 0.5), None))
    fire_pair = offsets["polymer: FIRE stiffness -> BSD composition"]

    def build(t):
        material = {
            "FIRE log-stiffness": align.place(log_stiffness, stiffness.extent, extent, shape, t),
            "FIRE adhesion": align.place(adhesion.data, adhesion.extent, extent, shape, t),
        }
        return material, align.place(topography.data, topography.extent, extent, shape, t)

    material, height = build(_transform(fire_pair, registered))

    def redraw(rng):
        return build(align.sample_transforms(fire_pair, 1, rng)[0])

    return Stack(
        "polymer",
        pixel_um,
        extent,
        shape,
        electron,
        material,
        height,
        quadrants,
        redraw,
        {
            "material": "FIRE stiffness and adhesion (EDS sees only the Si substrate)",
            "height": "FIRE topography (trace)",
        },
    )


def wire(factor: int = 4, registered: bool = True) -> Stack:
    folder = "AFM_SEM_EDS/"
    offsets = align.load_offsets("wire")
    se = load("wire", folder + "se_60um_4000px.tif")
    extent, shape, pixel_um = _grid(se, factor)
    maps = {el: load("wire", folder + f"eds_{el}_60um_1000px.tif") for el in ("Nb", "Cu", "Sn")}
    afm = load("wire", folder + "afm_topography_retrace_20um_500px.tif")
    afm_pair, eds_pair = offsets["wire: AFM 20 um -> SE 60 um"], offsets["wire: EDS Nb 60 um -> SE 60 um"]

    def build(t_afm, t_eds):
        material = {
            f"EDS {el}": align.place(m.data.astype(float), m.extent, extent, shape, t_eds) for el, m in maps.items()
        }
        return material, align.place(afm.data, afm.extent, extent, shape, t_afm)

    material, height = build(_transform(afm_pair, registered), _transform(eds_pair, registered))

    def redraw(rng):
        return build(align.sample_transforms(afm_pair, 1, rng)[0], align.sample_transforms(eds_pair, 1, rng)[0])

    return Stack(
        "wire",
        pixel_um,
        extent,
        shape,
        {"SE": downsample(se.data, factor)},
        material,
        height,
        {},
        redraw,
        {"material": "EDS Nb, Cu, Sn maps (60 um field)", "height": "AFM topography (20 um field, retrace)"},
    )


BUILDERS = {"brass": brass, "polymer": polymer, "wire": wire}


def build(sample: str, registered: bool = True) -> Stack:
    """The stack of one sample, with our registration or (``registered=False``) the package's own coordinates."""
    return BUILDERS[sample](registered=registered)


def save_processed(stack: Stack, path, extra: dict | None = None) -> None:
    """Write a stack (and optional extra arrays) as compressed float32 arrays for use without the raw package."""
    arrays = {"extent": np.asarray(stack.extent), "pixel_um": np.asarray(stack.pixel_um)}
    for group, values in (("electron", stack.electron), ("material", stack.material), ("quadrant", stack.quadrants)):
        for name, value in values.items():
            arrays[f"{group}/{name}"] = np.asarray(value, dtype=np.float32)
    arrays["height_um"] = np.asarray(stack.height_um, dtype=np.float32)
    for name, value in (extra or {}).items():
        arrays[f"extra/{name}"] = np.asarray(value, dtype=np.float32)
    np.savez_compressed(path, **arrays)


def load_processed(sample: str, path=None) -> tuple[Stack, dict]:
    """A stack read from ``data/processed`` (no registration-posterior redraws), and its extra arrays."""
    from .data import PROCESSED

    with np.load(path or PROCESSED / f"{sample}.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    groups = {"electron": {}, "material": {}, "quadrant": {}, "extra": {}}
    for key, value in arrays.items():
        if "/" in key:
            group, name = key.split("/", 1)
            groups[group][name] = value.astype(np.float64)
    height = arrays["height_um"].astype(np.float64)
    stack = Stack(
        sample,
        float(arrays["pixel_um"]),
        tuple(arrays["extent"]),
        height.shape,
        groups["electron"],
        groups["material"],
        height,
        groups["quadrant"],
    )
    return stack, groups["extra"]
