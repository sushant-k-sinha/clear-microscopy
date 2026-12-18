"""Loading the challenge exports with physical extents, and resampling between grids.

An extent is ``(x0, x1, y0, y1)`` in micrometres, where ``x0, y0`` is the centre of the first column and row and
``x1, y1`` the centre of the last ones, as the package's sidecars define them. Row index increases with y.

The package uses three sidecar schemas: ``frame_info`` (brass), ``source_frame_info`` (polymer) and flat
``region_origin_*`` keys (wire); EDS cubes carry ``static_metadata.scan*``.
"""

from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage

PROJECT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("CLEAR_DATA", PROJECT / "data" / "challenge"))
PROCESSED = PROJECT / "data" / "processed"
RESULTS = PROJECT / "results"
FIGURES = PROJECT / "figures"

SAMPLES = ("brass", "polymer", "wire")
_SAMPLE_DIRS = {"brass": "Brass", "polymer": "Polymer", "wire": "Superconducting_Wire"}

# Arrays whose sidecar does not share the array's file stem.
_SIDECARS = {
    ("brass", "EDS/eds_spectral_cube_counts.npy"): "EDS/eds_spectral_cube_metadata.json",
    ("brass", "EDS/eds_spectral_energy_eV.npy"): "EDS/eds_spectral_cube_metadata.json",
    ("brass", "EDS/eds_point_spectrum_energy_eV.npy"): "EDS/eds_point_spectrum_counts.json",
    ("brass", "EDS/eds_cumulative_spectrum_counts.npy"): "EDS/eds_spectral_cube_metadata.json",
}

# Derived arrays whose sidecars name their reference grid only in words: they inherit that channel's extent.
_INHERITED_EXTENT = (
    ("brass", "_on_sem_grid", "SEM_BSD_AFM/sem_secondary_electron.tif"),
    ("brass", "_feature_aligned_to_sem", "SEM_BSD_AFM/sem_secondary_electron.tif"),
    ("brass", "bsd_coordinate_overlap_mask", "SEM_BSD_AFM/sem_secondary_electron.tif"),
    ("brass", "bsd_height_on_afm_coordinate_grid", "SEM_BSD_AFM/afm_height_trace_processed.tif"),
    ("brass", "afm_coordinate_overlap_mask", "SEM_BSD_AFM/afm_height_trace_processed.tif"),
    ("polymer", "fine_area/SEM_BSD_AFM/afm_nominal_overlap_mask", "fine_area/SEM_BSD_AFM/sem_se_7p5kV.tif"),
    ("polymer", "fine_area/SEM_BSD_AFM/fire_nominal_overlap_mask", "fine_area/SEM_BSD_AFM/sem_se_7p5kV.tif"),
    (
        "polymer",
        "broad_area/SEM_BSD_AFM/broad_area_afm_nominal_overlap_mask",
        "broad_area/SEM_BSD_AFM/sem_se_broad.tif",
    ),
    ("polymer", "fine_area/EDS/eds_", "fine_area/EDS/element_map_Z14_Si.tif"),
)


@dataclass
class Channel:
    """One exported array with its sidecar metadata and physical extent."""

    sample: str
    path: str
    data: np.ndarray
    meta: dict = field(repr=False)
    extent: tuple | None

    @property
    def shape(self) -> tuple:
        return self.data.shape

    @property
    def pixel_um(self) -> float:
        """Pixel size along x in micrometres."""
        x0, x1, _, _ = self.extent
        return (x1 - x0) / max(self.data.shape[1] - 1, 1)


def sample_dir(sample: str) -> Path:
    name = _SAMPLE_DIRS[sample]
    return DATA / name / "data" / name


def read_meta(sample: str, path: str) -> dict:
    sidecar = sample_dir(sample) / _SIDECARS.get((sample, path), str(Path(path).with_suffix(".json")))
    return json.loads(sidecar.read_text()) if sidecar.exists() else {}


def extent_from_meta(meta: dict, shape=None) -> tuple | None:
    """Pixel-centre extent ``(x0, x1, y0, y1)`` in micrometres from any of the package's sidecar schemas."""
    for key in ("frame_info", "source_frame_info"):
        info = meta.get(key)
        if isinstance(info, dict) and "xStart" in info:
            return (float(info["xStart"]), float(info["xEnd"]), float(info["yStart"]), float(info["yEnd"]))
    info = meta.get("frame_attributes", {}).get("FRAME_INFO", {})
    if "xStart" in info:
        return (float(info["xStart"]), float(info["xEnd"]), float(info["yStart"]), float(info["yEnd"]))
    if "region_origin_x_um" in meta and "scan_width_um" in meta:
        x0, y0 = float(meta["region_origin_x_um"]), float(meta["region_origin_y_um"])
        width = float(meta["scan_width_um"])
        height = float(meta.get("scan_height_um", width))
        ny, nx = (shape or meta.get("shape_yx_pixels"))[:2]
        return (x0, x0 + width * (nx - 1) / nx, y0, y0 + height * (ny - 1) / ny)
    scan = meta.get("static_metadata")
    if isinstance(scan, dict) and "scanXstart" in scan and scan.get("scanW"):
        x0, y0 = float(scan["scanXstart"]), float(scan["scanYstart"])
        width, height = float(scan["scanW"]), float(scan["scanH"])
        nx, ny = int(scan.get("xCount", 1)), int(scan.get("yCount", 1))
        return (x0, x0 + width * (nx - 1) / max(nx, 1), y0, y0 + height * (ny - 1) / max(ny, 1))
    return None


def load(sample: str, path: str) -> Channel:
    """Load one exported array; ``path`` is relative to the sample folder, e.g. ``"SEM_BSD_AFM/bsd_NE.tif"``."""
    file = sample_dir(sample) / path
    if file.suffix.lower() in (".tif", ".tiff"):
        array = tifffile.imread(file)
    else:
        array = np.load(file, mmap_mode="r", allow_pickle=False)
    if array.ndim == 2 and array.dtype.kind in "fiu":
        array = np.asarray(array, dtype=np.float64)
    meta = read_meta(sample, path)
    extent = extent_from_meta(meta, array.shape) if array.ndim >= 2 else None
    if extent is None and array.ndim >= 2:
        for owner, pattern, reference in _INHERITED_EXTENT:
            if owner == sample and pattern in path and path != reference:
                extent = extent_from_meta(read_meta(sample, reference), array.shape)
    return Channel(sample, path, array, meta, extent)


def world_to_pixel(extent, shape, x, y):
    """Stage coordinates (um) to fractional (row, column)."""
    x0, x1, y0, y1 = extent
    ny, nx = shape[:2]
    return (np.asarray(y) - y0) / (y1 - y0) * (ny - 1), (np.asarray(x) - x0) / (x1 - x0) * (nx - 1)


def pixel_to_world(extent, shape, row, col):
    """Fractional (row, column) to stage coordinates (um)."""
    x0, x1, y0, y1 = extent
    ny, nx = shape[:2]
    return x0 + np.asarray(col) * (x1 - x0) / (nx - 1), y0 + np.asarray(row) * (y1 - y0) / (ny - 1)


def overlap(extent_a, extent_b) -> tuple | None:
    """Intersection of two extents, or None if they do not overlap."""
    ax0, ax1 = sorted(extent_a[:2])
    ay0, ay1 = sorted(extent_a[2:])
    bx0, bx1 = sorted(extent_b[:2])
    by0, by1 = sorted(extent_b[2:])
    x0, x1, y0, y1 = max(ax0, bx0), min(ax1, bx1), max(ay0, by0), min(ay1, by1)
    return (x0, x1, y0, y1) if x1 > x0 and y1 > y0 else None


def resample(src, src_extent, dst_extent, dst_shape, shift_um=(0.0, 0.0), rot_deg=0.0, scale=1.0, center=None, order=1):
    """Resample ``src`` onto a destination grid through an optional similarity transform.

    The transform maps destination stage coordinates to source stage coordinates,
    ``p_src = R(rot) * scale * (p_dst - c) + c + shift``, with ``c = center`` (um) or the centre of ``dst_extent``.
    Pass an explicit ``center`` whenever the same transform is applied on different grids. Pixels that fall outside
    the source, or on NaN source pixels, are NaN.
    """
    rows, cols = np.mgrid[0 : dst_shape[0], 0 : dst_shape[1]]
    x, y = pixel_to_world(dst_extent, dst_shape, rows, cols)
    if rot_deg or scale != 1.0:
        cx, cy = (
            center if center is not None else ((dst_extent[0] + dst_extent[1]) / 2, (dst_extent[2] + dst_extent[3]) / 2)
        )
        t = np.deg2rad(rot_deg)
        dx, dy = x - cx, y - cy
        x = scale * (np.cos(t) * dx - np.sin(t) * dy) + cx
        y = scale * (np.sin(t) * dx + np.cos(t) * dy) + cy
    r, c = world_to_pixel(src_extent, src.shape, x + shift_um[0], y + shift_um[1])
    values = np.asarray(src, dtype=np.float64)
    missing = ~np.isfinite(values)
    filled = np.where(missing, np.nanmean(values) if missing.any() else 0.0, values)
    out = ndimage.map_coordinates(filled, [r, c], order=order, mode="constant", cval=np.nan)
    inside = (r >= 0) & (r <= src.shape[0] - 1) & (c >= 0) & (c <= src.shape[1] - 1)
    if missing.any():
        inside &= ndimage.map_coordinates(missing.astype(float), [r, c], order=0, mode="constant", cval=1.0) < 0.5
    out[~inside] = np.nan
    return out


def downsample(array, factor: int):
    """Block mean by an integer factor (NaN-aware); trailing rows and columns that do not fill a block are dropped."""
    if factor <= 1:
        return np.asarray(array, dtype=np.float64)
    ny, nx = (array.shape[0] // factor) * factor, (array.shape[1] // factor) * factor
    blocks = np.asarray(array[:ny, :nx], dtype=np.float64).reshape(ny // factor, factor, nx // factor, factor)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN blocks become NaN
        return np.nanmean(blocks, axis=(1, 3))


def downsampled_extent(extent, shape, factor: int) -> tuple:
    """Extent of the grid produced by :func:`downsample` (block centres)."""
    if factor <= 1:
        return tuple(extent)
    ny, nx = shape[0] // factor, shape[1] // factor
    x0, y0 = pixel_to_world(extent, shape, (factor - 1) / 2, (factor - 1) / 2)
    x1, y1 = pixel_to_world(extent, shape, (ny - 1) * factor + (factor - 1) / 2, (nx - 1) * factor + (factor - 1) / 2)
    return (float(x0), float(x1), float(y0), float(y1))


def fill_nan(array):
    """Replace NaN by the value of the nearest finite pixel (for filters that cannot handle NaN)."""
    array = np.asarray(array, dtype=np.float64)
    missing = ~np.isfinite(array)
    if not missing.any():
        return array
    index = ndimage.distance_transform_edt(missing, return_distances=False, return_indices=True)
    return array[tuple(index)]
