"""DiLiGenT photometric stereo (Shi et al., CVPR 2016) with four lights, mimicking the four BSD quadrants.

Two estimators on the same four lights: Woodham least squares, and the quadrant-style estimator, which divides each
image by the sum of the four (albedo cancels) and solves for the slope linearly; for four symmetric lights it reduces
to the quadrant-slope formula. The reference is the published least-squares result with all 96 lights.
Metric: mean angular error (degrees) inside the object mask, averaged over eight four-light sets per object.
Writes results/diligent.json. Data: data/public/diligent/DiLiGenT (see data/README.md).
"""

import argparse
import json
import struct
import zlib

import numpy as np
import scipy.io
from PIL import Image

from clear_microscopy.data import PROJECT, RESULTS

ROOT = PROJECT / "data" / "public" / "diligent" / "DiLiGenT"
OBJECTS = ("ball", "bear", "buddha", "cat", "cow", "goblet", "harvest", "pot1", "pot2", "reading")
# Four lights at near-equal polar angle and about 90 degrees apart in azimuth, like the detector quadrants
LIGHT_SETS = [
    (8, 28, 49, 77),
    (16, 27, 57, 78),
    (24, 26, 65, 79),
    (25, 32, 73, 80),
    (7, 20, 50, 69),
    (17, 31, 72, 74),
    (18, 23, 66, 71),
    (15, 19, 58, 70),
]


def read_png16(path):
    """Decode a 16-bit RGB PNG exactly (Pillow reduces 16-bit colour to 8 bits)."""
    data = path.read_bytes()
    position, compressed = 8, b""
    while position < len(data):
        (length,) = struct.unpack(">I", data[position : position + 4])
        kind, body = data[position + 4 : position + 8], data[position + 8 : position + 8 + length]
        if kind == b"IHDR":
            width, height, depth, colour, _, _, interlace = struct.unpack(">IIBBBBB", body)
            if (depth, colour, interlace) != (16, 2, 0):
                raise ValueError(f"{path}: expected 16-bit RGB, non-interlaced")
        elif kind == b"IDAT":
            compressed += body
        position += 12 + length
    pixel_bytes = 6
    stride = width * pixel_bytes
    raw = np.frombuffer(zlib.decompress(compressed), np.uint8).reshape(height, stride + 1)
    out = np.zeros((height, stride), np.uint8)
    previous = np.zeros(stride, np.uint8)
    for row in range(height):
        kind, line = raw[row, 0], raw[row, 1:].astype(np.int32)
        if kind == 0:
            current = line
        elif kind == 1:
            current = np.cumsum(line.reshape(width, pixel_bytes), axis=0).ravel()
        elif kind == 2:
            current = line + previous
        else:
            current = np.zeros(stride, np.int32)
            for i in range(stride):
                left = current[i - pixel_bytes] if i >= pixel_bytes else 0
                up = int(previous[i])
                if kind == 3:
                    predictor = (left + up) // 2
                else:
                    upper_left = int(previous[i - pixel_bytes]) if i >= pixel_bytes else 0
                    p = left + up - upper_left
                    pa, pb, pc = abs(p - left), abs(p - up), abs(p - upper_left)
                    predictor = left if pa <= pb and pa <= pc else (up if pb <= pc else upper_left)
                current[i] = (line[i] + predictor) % 256
        out[row] = np.asarray(current % 256, np.uint8)
        previous = out[row]
    return out.reshape(height, width * 3, 2).astype(np.uint16).dot([256, 1]).reshape(height, width, 3)


def load(obj, lights):
    folder = ROOT / "pmsData" / f"{obj}PNG"
    directions = np.loadtxt(folder / "light_directions.txt")
    intensities = np.loadtxt(folder / "light_intensities.txt")
    images = [read_png16(folder / f"{j:03d}.png").astype(float) / intensities[j - 1] for j in lights]
    normals = scipy.io.loadmat(str(folder / "Normal_gt.mat"))["Normal_gt"]
    mask = np.asarray(Image.open(folder / "mask.png").convert("L")) > 0
    return np.stack([im.mean(-1) for im in images]), directions[np.array(lights) - 1], normals, mask


def angular_error_deg(estimate, truth, mask) -> float:
    cosine = (estimate * truth).sum(-1) / (np.linalg.norm(estimate, axis=-1) * np.linalg.norm(truth, axis=-1) + 1e-12)
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1)[mask])).mean())


def least_squares(images, lights):
    """Woodham: albedo times normal = (L^T L)^-1 L^T I, per pixel."""
    b = np.linalg.lstsq(lights, images.reshape(len(lights), -1), rcond=None)[0].T.reshape(*images.shape[1:], 3)
    return b / (np.linalg.norm(b, axis=-1, keepdims=True) + 1e-12)


def quadrant_style(images, lights):
    """Each image divided by the sum of all (albedo cancels); with n ~ (-p, -q, 1) the ratios are linear in (p, q)."""
    ratio = images / (images.sum(0) + 1e-12)
    light_sum = lights.sum(0)
    a_p = lights[:, 0, None, None] - ratio * light_sum[0]
    a_q = lights[:, 1, None, None] - ratio * light_sum[1]
    rhs = lights[:, 2, None, None] - ratio * light_sum[2]
    a11, a12, a22 = (a_p * a_p).sum(0), (a_p * a_q).sum(0), (a_q * a_q).sum(0)
    b1, b2 = (a_p * rhs).sum(0), (a_q * rhs).sum(0)
    det = a11 * a22 - a12**2 + 1e-12
    p, q = (a22 * b1 - a12 * b2) / det, (a11 * b2 - a12 * b1) / det
    n = np.stack([-p, -q, np.ones_like(p)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    per_object = {}
    for obj in OBJECTS:
        published = scipy.io.loadmat(str(ROOT / "estNormalNonLambert" / f"{obj}PNG_Normal_l2.mat"))["Normal_L2"]
        rows = []
        for lights in LIGHT_SETS:
            images, directions, truth, mask = load(obj, lights)
            rows.append(
                {
                    "least_squares_96_published": angular_error_deg(published, truth, mask),
                    "least_squares_4": angular_error_deg(least_squares(images, directions), truth, mask),
                    "quadrant_style_4": angular_error_deg(quadrant_style(images, directions), truth, mask),
                }
            )
        per_object[obj] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        print(obj, {k: round(v, 2) for k, v in per_object[obj].items()})
    mean = {k: float(np.mean([v[k] for v in per_object.values()])) for k in next(iter(per_object.values()))}
    out = {
        "metric": "mean angular error (deg) inside the mask",
        "light_sets": LIGHT_SETS,
        "objects": per_object,
        "mean": mean,
    }
    (RESULTS / "diligent.json").write_text(json.dumps(out, indent=1))
    print("mean", {k: round(v, 2) for k, v in mean.items()})


if __name__ == "__main__":
    main()
