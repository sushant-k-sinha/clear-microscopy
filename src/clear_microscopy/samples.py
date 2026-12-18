"""Any sample from a description file: its channels, their roles, and how they register onto one grid.

A description is a JSON file (examples in ``samples/``)::

    {
      "name": "my_sample",                      # results go to results/samples/my_sample/
      "title": "Free text shown in the app",
      "root": "data/my_sample",                 # folder of the files, relative to the repository or absolute
      "grid": {"channel": "SE", "bin": 2},      # the channel that defines the common grid, and its binning
      "channels": {
        "SE": {"role": "electron", "file": "se.tif"},
        "BSD NE": {"role": "quadrant", "quadrant": "NE", "file": "bsd_ne.tif"},   # NE, NW, SE and SW together
        "EDS Fe": {"role": "material", "file": "eds_fe.tif", "register": {"fixed": "SE"}},
        "AFM height": {"role": "height", "file": "afm.tif", "retrace_file": "afm_retrace.tif",
                       "register": {"fixed": "SE", "search_um": 10}}
      },
      "baseline_height": {"file": "sfs.tif"},   # optional, on the grid channel's frame
      "request": {"k": 5}                       # optional: find the k features that stand highest
    }

Roles: ``electron`` (SE or BSE images), ``quadrant`` (the four segments of a BSD), ``material`` (composition or phase
evidence, e.g. EDS maps) and ``height`` (AFM; at most one). A material channel may instead name a spectrum cube:
``{"cube": ..., "energy_ev": ..., "line_ratio_kev": [a, b]}`` gives the fraction A / (A + B) of two lines, and
``"register": {"moving": "total counts"}`` registers it by its total counts. Extents (pixel centres, micrometres)
come from ``"extent_um": [x0, x1, y0, y1]`` or a JSON sidecar next to the file (``"sidecar"`` names another one).

``register`` holds the settings of :func:`align.register`: ``fixed`` (a channel name or a file spec), ``prep_fixed``
and ``prep_moving`` (:class:`align.Preprocess` fields), ``search_um``, ``coarse_px_um`` and ``fine_px_um``. Without
it a channel is placed by its stored coordinates.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tifffile

from . import align, bsd, eds
from .data import PROJECT, Channel, downsample, downsampled_extent, extent_from_meta, fill_nan
from .stacks import Stack

ROLES = ("electron", "quadrant", "material", "height")
DEFAULT_HIGHPASS_UM = 1.5  # registration features: remove wavelengths longer than this by default
DEFAULT_SEARCH_UM = 10.0


def load_description(path) -> dict:
    """Read and check a sample description.

    Parameters
    ----------
    path : path of the JSON file

    Returns
    -------
    The description, with ``root`` resolved to an absolute path and ``path`` added.
    """
    path = Path(path)
    desc = json.loads(path.read_text())
    for key in ("name", "root", "grid", "channels"):
        if key not in desc:
            raise ValueError(f"{path.name}: missing '{key}'")
    root = Path(desc["root"])
    desc["root"], desc["path"] = (root if root.is_absolute() else PROJECT / root), str(path)
    channels = desc["channels"]
    bad = sorted(name for name, spec in channels.items() if spec.get("role") not in ROLES)
    if bad:
        raise ValueError(f"{path.name}: channels {bad} need a role among {ROLES}")
    if desc["grid"].get("channel") not in channels:
        raise ValueError(f"{path.name}: the grid channel must be one of the channels")
    quadrants = sorted(spec.get("quadrant", "") for spec in channels.values() if spec["role"] == "quadrant")
    if quadrants and quadrants != sorted(bsd.QUADRANTS):
        raise ValueError(f"{path.name}: quadrant channels must be exactly {bsd.QUADRANTS}")
    if sum(spec["role"] == "height" for spec in channels.values()) > 1:
        raise ValueError(f"{path.name}: at most one height channel")
    return desc


def read_file(root: Path, spec: dict, key: str = "file") -> Channel:
    """One array with its extent (from ``extent_um`` or a sidecar); 2-D arrays are binned by ``bin`` if given."""
    file = Path(root) / spec[key]
    array = tifffile.imread(file) if file.suffix.lower() in (".tif", ".tiff") else np.load(file, allow_pickle=False)
    if array.ndim == 2 and array.dtype.kind in "fiu":
        array = np.asarray(array, dtype=np.float64)
    sidecar = Path(root) / spec.get("sidecar", str(Path(spec[key]).with_suffix(".json")))
    meta = json.loads(sidecar.read_text()) if sidecar.exists() else {}
    extent = None
    if array.ndim >= 2:
        extent = (
            tuple(float(v) for v in spec["extent_um"]) if "extent_um" in spec else extent_from_meta(meta, array.shape)
        )
        if extent is None:
            raise ValueError(f"{spec[key]}: no extent; give extent_um [x0, x1, y0, y1] in micrometres")
    factor = int(spec.get("bin", 1))
    if factor > 1 and array.ndim == 2:
        extent, array = downsampled_extent(extent, array.shape, factor), downsample(array, factor)
    return Channel("described", spec[key], array, meta, extent)


def channel_image(root: Path, spec: dict, total_counts: bool = False) -> tuple[np.ndarray, tuple]:
    """The 2-D image a channel contributes and its extent: a file, or a line ratio or total counts from a cube."""
    if "cube" not in spec:
        channel = read_file(root, spec)
        return (np.log(np.clip(channel.data, 1e-12, None)) if spec.get("log") else channel.data), channel.extent
    cube = read_file(root, spec, key="cube")
    counts = np.asarray(cube.data)
    if total_counts or "line_ratio_kev" not in spec:
        return counts.sum(-1).astype(float), cube.extent
    energy_ev = np.asarray(read_file(root, {"file": spec["energy_ev"]}).data)
    a, a_gross = eds.line_map(counts, energy_ev, spec["line_ratio_kev"][0])
    b, b_gross = eds.line_map(counts, energy_ev, spec["line_ratio_kev"][1])
    return eds.ratio_with_ci(a, a_gross, b, b_gross)[0], cube.extent


def register_channel(desc: dict, name: str, grid_pixel_um: float) -> dict | None:
    """Register one channel as its description says; a row in the ``results/registration.json`` schema, or None."""
    spec, root = desc["channels"][name], desc["root"]
    settings = spec.get("register")
    if not settings:
        return None
    fixed_spec = settings.get("fixed", desc["grid"]["channel"])
    if isinstance(fixed_spec, str):
        fixed_label, (fixed, fixed_extent) = fixed_spec, channel_image(root, desc["channels"][fixed_spec])
    else:
        fixed_label, (fixed, fixed_extent) = fixed_spec["file"], channel_image(root, fixed_spec)
    by_counts = settings.get("moving") == "total counts"
    moving, moving_extent = channel_image(root, spec, total_counts=by_counts)
    default = {"highpass_um": DEFAULT_HIGHPASS_UM}
    fine = float(settings.get("fine_px_um", round(grid_pixel_um, 3)))
    pair = align.Pair(
        f"{desc['name']}: {name} -> {fixed_label}",
        align.Source(fixed_label),
        align.Source(f"{name} (total counts)" if by_counts else name),
        align.Preprocess(**settings.get("prep_fixed", default)),
        align.Preprocess(**settings.get("prep_moving", default)),
        search_um=float(settings.get("search_um", DEFAULT_SEARCH_UM)),
        coarse_px_um=float(settings.get("coarse_px_um", 4 * fine)),
        fine_px_um=fine,
    )
    result = align.register(
        fixed,
        fixed_extent,
        moving,
        moving_extent,
        search_um=pair.search_um,
        coarse_px_um=pair.coarse_px_um,
        fine_px_um=pair.fine_px_um,
        prep_fixed=pair.prep_fixed,
        prep_moving=pair.prep_moving,
    )
    return align.registration_row(pair, result)


def grid_of(desc: dict) -> tuple[Channel, int, tuple, tuple, float]:
    """The grid channel at full resolution, the binning factor, and the binned extent, shape and pixel size."""
    grid = read_file(desc["root"], {**desc["channels"][desc["grid"]["channel"]], "bin": 1})
    factor = int(desc["grid"].get("bin", 1))
    extent = downsampled_extent(grid.extent, grid.shape, factor)
    return grid, factor, extent, (grid.shape[0] // factor, grid.shape[1] // factor), grid.pixel_um * factor


def build_stack(desc: dict) -> tuple[Stack, list[dict]]:
    """Every channel of a described sample on the binned grid, registered where the description asks.

    Returns the :class:`stacks.Stack` (with registration-posterior redraws of the registered evidence) and the
    registration rows.
    """
    root, channels = desc["root"], desc["channels"]
    grid, factor, extent, shape, pixel_um = grid_of(desc)
    rows, transforms = [], {}
    for name in channels:
        row = register_channel(desc, name, pixel_um)
        if row is not None:
            rows.append(row)
            transforms[name] = row

    def on_grid(name: str, transform=None):
        image, image_extent = channel_image(root, channels[name])
        if name == desc["grid"]["channel"] or (transform is None and image_extent == grid.extent):
            return downsample(fill_nan(image) if channels[name]["role"] == "quadrant" else image, factor)
        return align.place(image, image_extent, extent, shape, transform)

    def placed(name: str):
        return transforms[name]["transform"] if name in transforms else None

    electron = {n: on_grid(n, placed(n)) for n, s in channels.items() if s["role"] == "electron"}
    quadrants = {s["quadrant"]: on_grid(n, placed(n)) for n, s in channels.items() if s["role"] == "quadrant"}
    if quadrants:
        sx, sy = bsd.slope_signals(quadrants)
        electron.update({"BSD sum": bsd.total_signal(quadrants), "BSD x-slope": sx, "BSD y-slope": sy})
    evidence = {n: channel_image(root, s) for n, s in channels.items() if s["role"] in ("material", "height")}
    height_name = next((n for n, s in channels.items() if s["role"] == "height"), None)

    def build(draws: dict):
        material = {
            n: align.place(*evidence[n], extent, shape, draws.get(n))
            for n, s in channels.items()
            if s["role"] == "material"
        }
        height = (
            align.place(*evidence[height_name], extent, shape, draws.get(height_name))
            if height_name
            else np.full(shape, np.nan)
        )
        return material, height

    material, height = build({n: row["transform"] for n, row in transforms.items()})

    def redraw(rng):
        return build({n: align.sample_transforms(row, 1, rng)[0] for n, row in transforms.items()})

    sources = {n: s.get("file", s.get("cube", "")) for n, s in channels.items()}
    stack = Stack(desc["name"], pixel_um, extent, shape, electron, material, height, quadrants, redraw, sources)
    return stack, rows


def height_inputs(desc: dict, stack: Stack, rows: list[dict]) -> bsd.HeightStack | None:
    """Inputs of the BSD height model (four quadrants and an AFM height), placed as in :func:`bsd.height_stack`."""
    channels, root = desc["channels"], desc["root"]
    height_name = next((n for n, s in channels.items() if s["role"] == "height"), None)
    if not stack.quadrants or height_name is None:
        return None
    grid, factor, extent, _, pixel_um = grid_of(desc)
    transform = next((r["transform"] for r in rows if r["pair"].startswith(f"{desc['name']}: {height_name} ->")), None)
    spec = channels[height_name]

    def on_grid(file_key: str):
        channel = read_file(root, spec, key=file_key)
        return downsample(align.place(channel.data, channel.extent, grid.extent, grid.shape, transform), factor)

    trace = on_grid("file")
    retrace = on_grid("retrace_file") if "retrace_file" in spec else trace
    if "baseline_height" in desc:
        baseline = downsample(read_file(root, desc["baseline_height"]).data, factor)
    else:
        baseline = bsd.quadrant_slope_height(stack.quadrants, pixel_um)
    se = stack.electron[desc["grid"]["channel"]]
    return bsd.HeightStack(desc["name"], pixel_um, extent, stack.quadrants, se, trace, retrace, baseline)
