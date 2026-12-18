"""BSD slope model on a Vickers imprint (sem2surface example by V. A. Yastrebov, BSD-3: FEI Helios, three BSE
segments, 7 kV, 65.1 nm pixels; no AFM). The truth is the indenter geometry: four planar facets at 22 degrees to the
surface, 90 degrees apart in azimuth, height rising outward from the tip.

Tested: whether the detector signals divided by their sum respond linearly and isotropically to slope at 22 degrees,
two to four times steeper than the features of the challenge samples. The detector azimuths are unknown, so a 2 x 2
map from the two-dimensional difference space to the slope vector is fitted on three facets and predicts the fourth.
Facet azimuths come from the facet positions in the image, not from the signals. Facets are segmented without labels
(k-means with five clusters on the difference signals, best of ten starts), repeated over clustering seeds.
Writes results/vickers.json. Data: data/public/sem2surface (see data/README.md).
"""

import argparse
import json

import numpy as np
import tifffile
from scipy import ndimage
from scipy.cluster.vq import kmeans2

from clear_microscopy.data import PROJECT, RESULTS

FOLDER = PROJECT / "data" / "public" / "sem2surface" / "examples" / "Vickers_imprint"
FACET_DEG = 22.0
CENTER_PX = (760, 510)  # approximate imprint centre (column, row), used only to bound the analysis box
DUST_PX = (1215, 430, 60)  # a dust particle excluded from the flat reference area (column, row, radius)
ARNAL_Z = 26  # iron, for the total-yield reference


def load(rows=1024, smooth_px=1.5):
    images = [tifffile.imread(next(FOLDER.glob(f"*multiBSE_{k}_05.tif")))[:rows].astype(float) for k in "ABC"]
    return ndimage.gaussian_filter(np.stack(images), (0, smooth_px, smooth_px))


def difference_signals(images, flat_radius_px=300):
    """Gain-normalise each detector on the flat surround, then ``D = r / mean(r) - 1`` (sums to zero)."""
    yy, xx = np.mgrid[: images.shape[1], : images.shape[2]]
    flat = (xx - CENTER_PX[0]) ** 2 + (yy - CENTER_PX[1]) ** 2 > flat_radius_px**2
    flat &= (xx - DUST_PX[0]) ** 2 + (yy - DUST_PX[1]) ** 2 > DUST_PX[2] ** 2
    r = images / np.median(images[:, flat], axis=1)[:, None, None]
    total = r.mean(0)
    return r / total - 1, total


def plane_basis():
    """Orthonormal basis of the plane sum(D) = 0."""
    return np.stack([np.array([1.0, -1.0, 0.0]) / np.sqrt(2), np.array([1.0, 1.0, -2.0]) / np.sqrt(6)])


def segment(d, seed, half_px=230, n_init=10):
    """Five clusters (four facets and the flat surround): best of ``n_init`` k-means++ starts by within-cluster SS."""
    yy, xx = np.mgrid[: d.shape[1], : d.shape[2]]
    box = (np.abs(xx - CENTER_PX[0]) < half_px) & (np.abs(yy - CENTER_PX[1]) < half_px)
    points = d[:, box].T
    best = None
    for start in range(n_init):
        centroids, labels = kmeans2(points, 5, minit="++", seed=seed * n_init + start)
        inertia = float(((points - centroids[labels]) ** 2).sum())
        if best is None or inertia < best[0]:
            best = (inertia, centroids, labels)
    _, centroids, labels = best
    label_map = np.full(d.shape[1:], -1)
    label_map[box] = labels
    flat = int(np.argmin(np.linalg.norm(centroids, axis=1)))
    return label_map, [c for c in range(5) if c != flat]


def run(seed):
    d, total = difference_signals(load())
    label_map, facets = segment(d, seed)
    yy, xx = np.mgrid[: d.shape[1], : d.shape[2]]
    basis = plane_basis()
    rows = []
    for c in facets:
        interior = ndimage.binary_erosion(label_map == c, iterations=8)  # away from facet edges
        rows.append(
            {
                "x": xx[interior].mean(),
                "y": yy[interior].mean(),
                "D": d[:, interior].mean(1),
                "D2": basis @ d[:, interior].mean(1),
                "D2_pixels": (basis @ d[:, interior]).T,
                "total": float(total[interior].mean()),
            }
        )
    cx, cy = np.mean([r["x"] for r in rows]), np.mean([r["y"] for r in rows])
    for r in rows:
        r["azimuth"] = float(np.arctan2(r["y"] - cy, r["x"] - cx))
    rows.sort(key=lambda r: r["azimuth"])
    rotation = float(np.angle(np.mean([np.exp(4j * r["azimuth"]) for r in rows])) / 4)
    first = int(np.argmin([abs(np.angle(np.exp(1j * (r["azimuth"] - rotation)))) for r in rows]))
    slope = np.tan(np.radians(FACET_DEG))
    for i, r in enumerate(rows):
        azimuth = rotation + np.pi / 2 * ((i - first) % 4)
        r["azimuth_true"] = float(np.angle(np.exp(1j * azimuth)))
        r["g_true"] = slope * np.array([np.cos(azimuth), np.sin(azimuth)])
    held_out = []
    for i, r in enumerate(rows):
        train = [q for j, q in enumerate(rows) if j != i]
        m = np.linalg.lstsq(np.stack([q["D2"] for q in train]), np.stack([q["g_true"] for q in train]), rcond=None)[0]
        g = r["D2"] @ m
        pixel_deg = np.degrees(np.arctan(np.linalg.norm(r["D2_pixels"] @ m, axis=1)))
        error = np.degrees(np.angle(np.exp(1j * (np.arctan2(g[1], g[0]) - r["azimuth_true"]))))
        held_out.append(
            {
                "slope_deg": float(np.degrees(np.arctan(np.linalg.norm(g)))),
                "azimuth_error_deg": float(error),
                "pixel_slope_median_deg": float(np.median(pixel_deg)),
                "pixel_slope_iqr_deg": float(np.subtract(*np.percentile(pixel_deg, [75, 25]))),
            }
        )
    asymmetry = [
        float(
            np.linalg.norm(rows[i]["D"] + rows[i + 2]["D"])
            / np.mean([np.linalg.norm(rows[i]["D"]), np.linalg.norm(rows[i + 2]["D"])])
        )
        for i in range(2)
    ]
    return {
        "seed": seed,
        "held_out": held_out,
        "opposite_facet_asymmetry": asymmetry,
        "total_signal_vs_flat": [r["total"] - 1 for r in rows],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()
    runs = [run(seed) for seed in range(args.seeds)]
    slopes = np.array([[h["slope_deg"] for h in r["held_out"]] for r in runs])
    azimuths = np.array([[abs(h["azimuth_error_deg"]) for h in r["held_out"]] for r in runs])
    arnal = (1 + np.cos(np.radians(FACET_DEG))) ** (-9 / np.sqrt(ARNAL_Z)) / 2 ** (-9 / np.sqrt(ARNAL_Z)) - 1
    out = {
        "truth_facet_deg": FACET_DEG,
        "seeds": list(range(args.seeds)),
        "runs": runs,
        "held_out_slope_deg_mean": float(slopes.mean()),
        "held_out_slope_deg_sd_over_seeds": float(slopes.mean(1).std()),
        "held_out_slope_deg_range": [float(slopes.min()), float(slopes.max())],
        "max_abs_azimuth_error_deg": float(azimuths.max()),
        "arnal_total_yield_rise": float(arnal),
    }
    (RESULTS / "vickers.json").write_text(json.dumps(out, indent=1))
    print(
        f"held-out facet slope {slopes.mean():.2f} deg (range {slopes.min():.2f}-{slopes.max():.2f}); "
        f"max azimuth error {azimuths.max():.2f} deg; {args.seeds} clustering seeds"
    )


if __name__ == "__main__":
    main()
