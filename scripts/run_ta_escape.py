"""Is the wire's "tantalum" real? The Ta M-alpha line (1.710 keV) sits on the Si-escape peak of Sn L-alpha
(3.444 - 1.740 = 1.704 keV). The filament spectrum is fitted with the escape fixed at a range of assumed fractions;
the Reed-Ware prediction for Sn L-alpha (0.94%) removes all Ta, and the Ta L lines are absent.

Writes results/ta_escape.json. Needs the supplementary wire EDS data (CLEAR_SUPPLEMENT, default
data/challenge_supplement).
"""

import argparse
import json

import numpy as np
from scipy import ndimage

from clear_microscopy import eds
from clear_microscopy.data import RESULTS

FIELD = "ring2_440um"
FILAMENT_WINDOW_KEV = (1.30, 2.06)
ESCAPE_FRACTIONS = (0.0, 0.0025, 0.005, 0.0075, 0.01)

# Line families for the 1.3-2.7 keV region (exspy database energies; weights relative within a family). Nb Ll/Ln is
# its own family because the database Ll/L-alpha weight does not hold for this detector.
SN_L = [
    (3.045, 0.0416),
    (3.2723, 0.0158),
    (3.444, 1.0),
    (3.6628, 0.4346),
    (3.7083, 0.0948),
    (3.7503, 0.1547),
    (3.9049, 0.1469),
    (4.1322, 0.058),
    (4.3761, 0.0321),
]
NB_L = [(2.1659, 1.0), (2.2573, 0.3252), (2.3347, 0.0643), (2.3705, 0.033), (2.4615, 0.0097), (2.6638, 0.0103)]
FAMILIES = {
    "C": [(0.2774, 1.0)],
    "O": [(0.5249, 1.0)],
    "Cu_L": [(0.8113, 0.084), (0.8312, 0.0198), (0.9295, 1.0), (0.9494, 0.032)],
    "Al": [(1.4865, 1.0), (1.5596, 0.0132)],
    "Si": [(1.7397, 1.0), (1.8389, 0.0278)],
    "Ta_M": [(1.3306, 0.0134), (1.7101, 1.0), (1.7682, 0.5944), (1.9647, 0.0851), (2.194, 0.01), (2.2274, 0.01)],
    "Nb_L": NB_L,
    "Nb_Ll": [(1.9021, 1.0), (1.9963, 0.31)],
    "Sn_L": SN_L,
    "Ti_K": [(4.5109, 1.0), (4.9318, 0.1167)],
    "Cu_K": [(8.0478, 1.0), (8.9053, 0.1316)],
    "Ta_L": [
        (7.1731, 0.0515),
        (8.146, 1.0),
        (8.4281, 0.0158),
        (9.2128, 0.1045),
        (9.3429, 0.4625),
        (9.4875, 0.1333),
        (9.6518, 0.2076),
        (10.8948, 0.0907),
        (11.277, 0.0354),
    ],
    "Sn_esc": [(e - eds.SI_KA_KEV, w) for e, w in SN_L if e - eds.SI_KA_KEV > 1.0],
    "Nb_esc": [(e - eds.SI_KA_KEV, w) for e, w in NB_L],
    "CuLa_sum": [(2 * 0.9295, 1.0)],
}
OTHERS = ("Al", "Nb_L", "Nb_Ll", "Sn_esc", "CuLa_sum")


def families(*names):
    return {name: FAMILIES[name] for name in names}


def regions(cube, energy_ev):
    """Filaments and the Nb-rich, Sn-poor barrier band, from raw energy windows of the spectrum image."""

    def window(lo_ev, hi_ev):
        return cube[:, :, (energy_ev >= lo_ev) & (energy_ev <= hi_ev)].sum(2)

    total = cube.sum(2)
    cu = ndimage.gaussian_filter(window(7900, 8200), 2)
    nb = ndimage.gaussian_filter(window(2100, 2250), 2)
    sn = ndimage.gaussian_filter(window(3380, 3520), 2)
    si = ndimage.gaussian_filter(window(1690, 1790) / np.maximum(ndimage.gaussian_filter(total, 1), 1), 1)
    core = nb / (nb + cu + 1e-9) > 0.5
    dark = total < np.percentile(total, 2)
    particles = ndimage.binary_dilation(si > np.percentile(si[~dark], 99.5), iterations=1) & ~dark
    sn_over_nb = sn / (nb + 1e-9)
    barrier = core & (sn_over_nb < np.percentile(sn_over_nb[core], 15)) & ~particles
    return {"filaments": core & ~barrier & ~particles, "barrier": barrier}


def ta_with_fixed_escape(energy_ev, spectrum, sn_l_counts, escape_fraction, theta):
    """Ta M after subtracting the Sn L Si-escape peaks at a fixed fraction of the Sn L counts."""
    e_kev = energy_ev / 1000.0
    bin_kev = float(np.median(np.diff(e_kev)))
    escape = np.zeros_like(e_kev)
    for line_kev, w in FAMILIES["Sn_esc"]:
        sigma = np.sqrt(theta[1] ** 2 + abs(theta[2]) * line_kev) / 2.3548
        escape += (
            escape_fraction
            * sn_l_counts
            * w
            * bin_kev
            * eds.line_response(e_kev, line_kev + theta[0], sigma, float(np.clip(theta[3], 0, 0.5)), abs(theta[4]))
        )
    fit = eds.fit_window(
        energy_ev,
        spectrum - escape,
        families("Si", "Ta_M", "Al", "Nb_L", "Nb_Ll", "CuLa_sum"),
        FILAMENT_WINDOW_KEV,
        n_background=4,
        shape=theta,
    )
    return {
        "escape_fraction": escape_fraction,
        "ta_m_counts": fit["amp"]["Ta_M"],
        "ta_m_se": fit["se"]["Ta_M"],
        "si_counts": fit["amp"]["Si"],
        "chi2_per_dof": fit["chi2"] / fit["dof"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(RESULTS / "ta_escape.json"))
    args = parser.parse_args()
    field = eds.SUPPLEMENT / FIELD
    cube = np.load(field / "spectra.npz", allow_pickle=False)["spectra"].astype(np.float32)
    energy_ev = np.load(field / "energy_nominal_eV.npy", allow_pickle=False).astype(float)
    masks = regions(cube, energy_ev)
    theta = eds.fit_window(
        energy_ev, cube.sum((0, 1)), families("Si", "Ta_M", *OTHERS), FILAMENT_WINDOW_KEV, n_background=4
    )["theta"]
    filaments = cube[masks["filaments"]].sum(0)
    free = eds.fit_window(
        energy_ev, filaments, families("Si", "Ta_M", *OTHERS), FILAMENT_WINDOW_KEV, n_background=4, shape=theta
    )
    sn_l = eds.fit_window(energy_ev, filaments, families("Sn_L", "Ti_K"), (2.9, 4.8))["amp"]["Sn_L"]
    ta_l = eds.fit_window(energy_ev, filaments, families("Cu_K", "Ta_L"), (7.4, 10.4))
    predicted = {
        "Sn L-alpha 3.444 keV": float(eds.si_escape_fraction(3.444)),
        "Nb L-alpha 2.166 keV": float(eds.si_escape_fraction(2.166)),
    }
    measured_nb_escape = {}
    for name in ("barrier", "filaments"):
        spectrum = cube[masks[name]].sum(0)
        nb_l = eds.fit_window(energy_ev, spectrum, families("Nb_L", "Nb_Ll", "Si"), (1.85, 2.9))["amp"]["Nb_L"]
        nb_escape = eds.fit_window(energy_ev, spectrum, families("Nb_esc", "O", "Cu_L", "C"), (0.30, 1.05))["amp"][
            "Nb_esc"
        ]
        measured_nb_escape[name] = nb_escape / nb_l
    result = {
        "field": "supplementary wire EDS, 440 um spectrum image, 15 kV",
        "filament_pixels": int(masks["filaments"].sum()),
        "free_fit": {
            "ta_m_counts": free["amp"]["Ta_M"],
            "ta_m_se": free["se"]["Ta_M"],
            "sn_l_counts": sn_l,
            "ta_m_over_sn_l": free["amp"]["Ta_M"] / max(sn_l, 1.0),
        },
        "ta_l": {"counts": ta_l["amp"]["Ta_L"], "se": ta_l["se"]["Ta_L"]},
        "reed_ware_escape_fraction": predicted,
        "measured_nb_escape_fraction": measured_nb_escape,
        "escape_scan": [ta_with_fixed_escape(energy_ev, filaments, sn_l, f, theta) for f in ESCAPE_FRACTIONS],
        "at_predicted_escape": ta_with_fixed_escape(
            energy_ev, filaments, sn_l, predicted["Sn L-alpha 3.444 keV"], theta
        ),
    }
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=1, default=float)
    ratio = result["free_fit"]["ta_m_over_sn_l"]
    print(
        f"free-fit Ta M / Sn L = {ratio:.4f}, predicted escape {predicted['Sn L-alpha 3.444 keV']:.4f}; "
        f"Ta M at predicted escape = {result['at_predicted_escape']['ta_m_counts']:.0f} -> {args.out}"
    )


if __name__ == "__main__":
    main()
