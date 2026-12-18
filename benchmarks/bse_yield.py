"""The backscatter-yield model against measured coefficients (Akbari et al. 2023 database).

Protocol (fixed before the first run, Dec 17, 2026):
- Data: the energy-dependence tables of the database (one CSV per material, measured backscatter coefficients eta in %
  against beam energy from the literature), pure elements only, measurements between 10 and 20 keV (around the 15 kV
  used for the three samples).
- Model: Reuter's fit of eta against atomic number used in the Explain step (``physics.reuter_eta``).
- Metrics: per element the mean measured eta and its spread across measurements; model error (bias and RMS) over all
  elements and in the atomic-number band of brass (Z 25-35). The brass alpha/beta contrast is recomputed from the
  measured Cu and Zn coefficients with Castaing's mass-fraction rule, with a bootstrap 95% interval over the
  measurements (2000 resamples, seed 0), and compared with the model's 0.35%.

Writes results/bse_yield.json. Data: data/public/bse_backscatter_akbari2023 (see data/README.md). Seconds.
"""

from __future__ import annotations

import csv
import json
import re

import numpy as np

from clear_microscopy import physics
from clear_microscopy.data import PROJECT, RESULTS

FOLDER = PROJECT / "data" / "public" / "bse_backscatter_akbari2023" / "extracted" / "Energy dependence (csv)"
ENERGY_RANGE_KEV = (10.0, 20.0)
BRASS = {"alpha": {"Cu": 0.70, "Zn": 0.30}, "beta": {"Cu": 0.55, "Zn": 0.45}}


def read_table(path):
    """Element symbol, atomic number and (energy keV, eta) rows of one database table; None if not a pure element."""
    with open(path, newline="", encoding="utf-8", errors="replace") as handle:
        rows = list(csv.reader(handle))
    match = re.search(r"\(Z=(\d+)\)", ",".join(rows[0])) if rows else None
    if not match:
        return None
    points = []
    for row in rows[1:]:
        try:
            points.append((float(row[0]), float(row[1]) / 100))
        except (ValueError, IndexError):
            continue
    return path.stem, int(match.group(1)), np.array(points)


def main() -> None:
    elements = []
    for path in sorted(FOLDER.rglob("*.csv")):
        table = read_table(path)
        if table is None:
            continue
        symbol, z, points = table
        window = (
            points[(points[:, 0] >= ENERGY_RANGE_KEV[0]) & (points[:, 0] <= ENERGY_RANGE_KEV[1])]
            if len(points)
            else points
        )
        if len(window) == 0:
            continue
        elements.append(
            {
                "element": symbol,
                "z": z,
                "n": int(len(window)),
                "eta_measured": float(window[:, 1].mean()),
                "eta_sd": float(window[:, 1].std(ddof=1)) if len(window) > 1 else float("nan"),
                "eta_model": float(physics.reuter_eta(z)),
                "values": window[:, 1].tolist(),
            }
        )
    residual = np.array([e["eta_model"] - e["eta_measured"] for e in elements])
    z = np.array([e["z"] for e in elements])
    band = (z >= 25) & (z <= 35)
    by_symbol = {e["element"]: e for e in elements}
    rng = np.random.default_rng(0)
    contrasts = []
    for _ in range(2000):
        eta = {el: rng.choice(by_symbol[el]["values"], len(by_symbol[el]["values"])).mean() for el in ("Cu", "Zn")}
        a, b = (sum(w * eta[el] for el, w in BRASS[phase].items()) for phase in ("alpha", "beta"))
        contrasts.append(abs(a - b) / max(a, b))
    eta = {el: by_symbol[el]["eta_measured"] for el in ("Cu", "Zn")}
    a, b = (sum(w * eta[el] for el, w in BRASS[phase].items()) for phase in ("alpha", "beta"))
    out = {
        "protocol": __doc__.split("Protocol")[1].split("Writes")[0].strip(),
        "elements": [{k: v for k, v in e.items() if k != "values"} for e in elements],
        "n_elements": len(elements),
        "bias_all": float(residual.mean()),
        "rms_all": float(np.sqrt(np.mean(residual**2))),
        "rms_brass_band": float(np.sqrt(np.mean(residual[band] ** 2))),
        "brass_contrast_measured": abs(a - b) / max(a, b),
        "brass_contrast_measured_ci95": [float(v) for v in np.percentile(contrasts, [2.5, 97.5])],
        "brass_contrast_model": physics.yield_contrast("alpha brass (Cu-30Zn)", "beta brass (Cu-45Zn)"),
        "eta_cu_zn_measured": eta,
    }
    (RESULTS / "bse_yield.json").write_text(json.dumps(out, indent=1, default=float))
    print(
        f"{len(elements)} elements; model bias {out['bias_all']:+.4f}, RMS {out['rms_all']:.4f} "
        f"(Z 25-35: {out['rms_brass_band']:.4f}); brass contrast measured {out['brass_contrast_measured']:.4f} "
        f"{np.round(out['brass_contrast_measured_ci95'], 4)} vs model {out['brass_contrast_model']:.4f}"
    )


if __name__ == "__main__":
    main()
