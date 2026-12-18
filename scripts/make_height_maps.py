"""Full-field BSD height maps with 95% half-widths for brass and polymer -> data/processed/height_<sample>.npz.
Also stores the AFM reference and the out-of-fold predictions over the AFM field (Figure 4). Used by the
assistant's estimate_height tool and by the app. About one minute per sample.

Usage: python scripts/make_height_maps.py
"""

from __future__ import annotations

import numpy as np

from clear_microscopy import bsd
from clear_microscopy.data import PROCESSED


def main() -> None:
    for sample in ("brass", "polymer"):
        stack = bsd.height_stack(sample)
        f = bsd.features(stack)
        folds = bsd.quadrant_folds(np.isfinite(stack.reference), margin_px=6)
        held_out = {}
        _, records = bsd.evaluate(stack, f, folds, held_out=held_out)
        out = bsd.height_map(stack, f, records)
        path = PROCESSED / f"height_{sample}.npz"
        np.savez_compressed(
            path,
            height_um=out["height_um"].astype(np.float32),
            halfwidth_nm=out["halfwidth_nm"].astype(np.float32),
            distance_um=out["distance_um"].astype(np.float32),
            novel=out["novel"],
            afm_measured=out["afm_measured"],
            afm_um=stack.reference.astype(np.float32),
            held_out_um=held_out["fused"].astype(np.float32),
            held_out_sfs_um=held_out["sfs_abs"].astype(np.float32),
            extent=np.asarray(stack.extent, float),
            pixel_um=np.asarray(stack.pixel_um),
        )
        print(f"{sample:8s} {path.stat().st_size / 1e6:4.1f} MB  novel pixels {out['novel'].mean():.1%}")


if __name__ == "__main__":
    main()
