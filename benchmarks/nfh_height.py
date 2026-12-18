"""NFH-SEM (Chen et al., CVPR 2026): real four-quadrant BSE images with structure-from-motion depth maps.

Quadrant-difference slope signals from the four quadrants, integrated by least squares, compared with the depth map
after an affine fit (scale, plane and offset; the sign of the depth axis is absorbed). Every view on disk is scored;
views with a missing or unreadable image are reported and skipped. There is no calibrated height truth, so this tests
shape only.
Writes results/nfh_height.json. Data: data/public/nfh_sem_4qbse (see data/README.md).
"""

import argparse
import json

import numpy as np
from PIL import Image, UnidentifiedImageError
from scipy import ndimage

from clear_microscopy import bsd
from clear_microscopy.data import PROJECT, RESULTS

ROOT = PROJECT / "data" / "public" / "nfh_sem_4qbse"
# Quadrant azimuths 45, 135, 225, 315 degrees (upper right, upper left, lower left, lower right), detector naming
QUADRANT_FILES = {"NW": "Q1", "SW": "Q2", "NE": "Q3", "SE": "Q4"}


def affine_r(prediction, reference, mask) -> float:
    """Correlation after fitting ``reference ~ a * prediction + plane`` on the masked pixels."""
    yy, xx = np.mgrid[0 : prediction.shape[0], 0 : prediction.shape[1]]
    design = np.stack([prediction[mask], xx[mask], yy[mask], np.ones(mask.sum())], 1)
    fitted = design @ np.linalg.lstsq(design, reference[mask], rcond=None)[0]
    return float(np.corrcoef(fitted, reference[mask])[0, 1])


def score_view(scene: str, view: str, smooth_px: float = 2.0) -> dict:
    folder = ROOT / scene
    paths = {k: folder / q / f"{view}.png" for k, q in QUADRANT_FILES.items()}
    missing = [str(p.relative_to(ROOT)) for p in paths.values() if not p.exists()]
    if missing:
        return {"scene": scene, "view": view, "skipped": f"missing {', '.join(missing)}"}
    quadrants = {}
    for k, p in paths.items():
        try:
            quadrants[k] = np.asarray(Image.open(p).convert("L"), float)
        except (UnidentifiedImageError, OSError):  # truncated files from a partial download
            return {"scene": scene, "view": view, "skipped": f"unreadable {p.relative_to(ROOT)}"}
    camera = np.load(folder / "camera" / f"{view}.npz", allow_pickle=False)
    depth, confidence = camera["depth_map"].astype(float), camera["conf_map"].astype(float)
    sx, sy = bsd.slope_signals(quadrants)
    sx = ndimage.gaussian_filter(sx - sx.mean(), smooth_px)
    sy = ndimage.gaussian_filter(sy - sy.mean(), smooth_px)
    height = bsd.integrate(-sx, sy, 1.0)
    mask = np.isfinite(depth) & (confidence > np.nanpercentile(confidence[np.isfinite(confidence)], 25))
    return {
        "scene": scene,
        "view": view,
        "r": affine_r(height, np.where(mask, depth, 0.0), mask),
        "pixels": int(mask.sum()),
    }


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    views = []
    for scene in sorted(p.name for p in ROOT.iterdir() if (p / "camera").is_dir()):
        for view in sorted(p.stem for p in (ROOT / scene / "camera").glob("*.npz")):
            views.append(score_view(scene, view))
            print(views[-1])
    r = [v["r"] for v in views if "r" in v]
    out = {"views": views, "n_scored": len(r), "r_min": min(r), "r_median": float(np.median(r)), "r_max": max(r)}
    (RESULTS / "nfh_height.json").write_text(json.dumps(out, indent=1))
    print(f"r {out['r_min']:.2f}-{out['r_max']:.2f} (median {out['r_median']:.2f}) over {len(r)} views")


if __name__ == "__main__":
    main()
