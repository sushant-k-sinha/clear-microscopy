"""The element-map audit on public spectra of certified composition.

Data (open, downloaded to data/public, never redistributed): the NIST 5 keV analysis archive (mds2-2853; three SEM/EDS
systems), the NIST standards of the famatinite set (mds2-2469; 20 kV) and BAM EDS-TM002 (exspy example; 10 kV).
Truth is each file's certified composition line, else the formula in its folder name. Excluded before any fit: residual
and fit-result files, SRM 481/482 alloy files without a composition line, the folder labelled Anhydrite whose files
are Andradite, and files whose header beam voltage contradicts the voltage in their name.

Protocol per spectrum. C and O are always modelled (coating, surface oxide) and never scored. Each certified element is
audited against the others; each impostor against all certified elements. Impostors are chosen from the composition
and beam voltage alone: elements whose main line lies within 0.75 FWHM of a strong certified line (overlap, closest 4),
on the strongest line's Si-escape or pile-up peak (artifact, closest 2), and two far-away elements (random controls).
Decision levels: an unchecked peak identification (main line against background, z >= 5), the overlap-aware fit
(z >= 5 with the matrix lines), and the full audit (verdict "real").

Split, fixed before any result: development = TESCAN+EDAX spectra and the 20 kV standards; test = JEOL+Bruker and
TESCAN+PulseTor spectra, the AlN 10/15 kV spectra and BAM EDS-TM002, run once with the audit frozen. The random controls
are then redrawn with two more seeds to show the result does not hinge on one draw.

Writes results/eds_certified.json. About five minutes with eight processes.
"""

import argparse
import contextlib
import hashlib
import json
import re
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from clear_microscopy import eds, stats
from clear_microscopy.data import PROJECT, RESULTS

PUBLIC = PROJECT / "data" / "public"
NIST5 = PUBLIC / "nist_eds_5keV_mds2-2853" / "extracted" / "5keV_Analysis_Spectrum_Archive"
FAMATINITE = PUBLIC / "nist_sem_eds_famatinite_mds2-2469" / "extracted" / "Standards"
TM002 = PUBLIC / "exspy_eds_examples" / "EDS_SEM_TM002.hspy"
NUISANCE = ("C", "O")
LIGHT = {"H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne"}
NOT_IMPOSTOR = set(NUISANCE) | {"H", "He", "Li", "Be", "B", "N", "F", "Ne"}  # crowded light elements, often present
MINERALS = {"Albite": "NaAlSi3O8"}
NOT_A_FORMULA = re.compile(r"^(S[Pp]\d+|GLR\d+|Glr\d+|EDAX|\d+keV|ALL|NB|EU)$")
ALWAYS_PRESENT_KEV = (0.277, 0.525, eds.SI_KA_KEV)  # C K (coat), O K (oxide), Si K (substrate, contamination, detector)


def _proportion(k: int, n: int) -> list[float]:
    """Proportion with its Wilson 95% interval."""
    return [k / n if n else float("nan"), *stats.wilson_interval(k, n)]


def parse_formula(token: str):
    """Elements of a chemical formula such as ``CaMgC2O6``, or None if the token is not one."""
    if not re.fullmatch(r"(?:[A-Z][a-z]?\d*(?:\.\d+)?)+", token):
        return None
    elements = re.findall(r"([A-Z][a-z]?)", token)
    known = set(eds.xray_lines()) | LIGHT
    return sorted(set(elements)) if all(e in known for e in elements) else None


def read_msa(path):
    """Energies (keV), counts and header of an EMSA/MAS spectrum file."""
    meta, counts = {}, []
    for line in Path(path).read_text(errors="ignore").splitlines():
        if line.startswith("#"):
            key, _, value = line.lstrip("#").partition(":")
            meta[key.strip().upper()] = value.strip()
        elif line.strip():
            for token in re.split(r"[,\s]+", line.strip()):
                with contextlib.suppress(ValueError):
                    counts.append(float(token))
    counts = np.asarray(counts, dtype=float)
    scale = 1000.0 if meta.get("XUNITS", "eV").lower().startswith("ev") else 1.0
    energy = (float(meta.get("OFFSET", 0)) + float(meta.get("XPERCHAN", 10)) * np.arange(len(counts))) / scale
    return energy, counts, meta


def truth(path, meta):
    """Certified elements and their source: the composition line, else the formula in the folder name."""
    elements = re.findall(r"\(([A-Z][a-z]?):", meta.get("D2STDCMP", ""))
    if elements:
        return sorted(set(elements) - {"H"}), "header"
    folder = Path(path).parent.name
    if "SRM48" in str(path) or "Anhydrite" in folder:
        return None, None
    for token in folder.split("_"):
        if token in MINERALS:
            return parse_formula(MINERALS[token]), "folder"
        if NOT_A_FORMULA.match(token):
            continue
        formula = parse_formula(token)
        if formula:
            return formula, "folder"
    return None, None


def stated_kv(path):
    """Beam voltage written in the file name (else the folder name), e.g. ``..._5kV40nA...`` gives 5.0."""
    for part in (Path(path).name, Path(path).parent.name):
        match = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)\s*ke?V", part)
        if match:
            return float(match.group(1))
    return None


def main_line_kev(element, beam_kv):
    lines = eds.line_family(element, beam_kv)[1]
    return lines[0][0] if lines else None


def impostors(certified, beam_kv, strongest_kev, seed_text, n_overlap=4, n_artifact=2, n_random=2):
    """Overlap, artifact and random impostor elements, chosen from the composition and beam voltage only."""
    mains = {
        el: main_line_kev(el, beam_kv) for el in eds.xray_lines() if el not in NOT_IMPOSTOR and el not in certified
    }
    mains = {el: e for el, e in mains.items() if e is not None}
    strong = [e for el in certified for e, w in eds.line_family(el, beam_kv)[1] if w >= 0.25]

    def distance_fwhm(e_kev, targets):
        return min(abs(e_kev - t) / float(eds._fwhm_kev(t)) for t in targets)

    overlap = sorted((distance_fwhm(e, strong), el) for el, e in mains.items())
    overlap = [el for d, el in overlap if d <= 0.75][:n_overlap]
    targets = ([strongest_kev - eds.SI_KA_KEV] if strongest_kev > eds.SI_K_EDGE_KEV else []) + [2 * strongest_kev]
    artifact = sorted((distance_fwhm(e, targets), el) for el, e in mains.items() if el not in overlap)
    artifact = [el for d, el in artifact if d <= 0.75][:n_artifact]
    rng = np.random.default_rng(int(hashlib.md5(seed_text.encode()).hexdigest()[:8], 16))
    far = sorted(
        el
        for el, e in mains.items()
        if el not in overlap + artifact and min(abs(e - t) for t in strong + list(ALWAYS_PRESENT_KEV)) > 0.4
    )
    random = [str(x) for x in rng.choice(far, size=min(n_random, len(far)), replace=False)] if far else []
    return overlap, artifact, random


def load_tm002():
    import h5py

    with h5py.File(TM002, "r") as fh:
        experiment = fh["Experiments"][next(iter(fh["Experiments"].keys()))]
        counts = np.asarray(experiment["data"], dtype=float).ravel()
        axis = experiment["axis-0"].attrs
        energy = float(axis["offset"]) + float(axis["scale"]) * np.arange(len(counts))
    if energy.max() > 100:
        energy = energy / 1000.0
    return energy, counts, 10.0, ["Al", "C", "Cu", "Mn", "Si", "Zr"], None, "BAM certificate"


def load_item(item):
    name, path, kind = item
    if kind == "tm002":
        return load_tm002()
    energy, counts, meta = read_msa(path)
    certified, source = truth(path, meta)
    live_time_s = float(meta.get("LIVETIME", 0) or 0) or None
    beam_kv = float(meta.get("BEAMKV", 15))
    named_kv = stated_kv(path)
    if named_kv is not None and abs(named_kv - beam_kv) > 0.5:  # header contradicts the file name: beam energy unknown
        source = f"inconsistent: header {beam_kv:g} kV, name {named_kv:g} kV"
    return energy, counts, beam_kv, certified, live_time_s, source


def run_one(job):
    """Audit and baseline decisions for every test on one spectrum (errors are reported, never hidden)."""
    item, seed = job
    name = item[0]
    try:
        energy, counts, beam_kv, certified, live_time_s, source = load_item(item)
        keep = (energy > 0.1) & (energy < beam_kv + 0.5)
        energy, spectrum = energy[keep], np.clip(counts[keep], 0, None)
        if not certified or spectrum.sum() < 2e4:
            return [{"spectrum": name, "skipped": "no truth or < 20k counts"}]
        if str(source).startswith("inconsistent"):
            return [{"spectrum": name, "skipped": source}]
        present = [el for el in certified if main_line_kev(el, beam_kv) is not None]
        scored = [el for el in present if el not in NUISANCE]
        if not scored:
            return [{"spectrum": name, "skipped": "no scored element"}]
        nuisance = [el for el in NUISANCE if main_line_kev(el, beam_kv) is not None]

        def peak_counts(el):
            e = main_line_kev(el, beam_kv)
            return spectrum[np.abs(energy - e) <= float(eds._fwhm_kev(e))].sum()

        strongest = max(scored, key=peak_counts)
        seed_text = name if seed == 0 else f"{name}#{seed}"
        overlap, artifact, random = impostors(present, beam_kv, main_line_kev(strongest, beam_kv), seed_text)
        model = list(dict.fromkeys(present + nuisance))
        theta = eds.reference_shape(energy, spectrum, model, beam_kv)[0]
        tests = [(el, "true", [m for m in model if m != el]) for el in scored if len(present) > 1]
        tests += [
            (el, role, model)
            for role, group in (("overlap", overlap), ("artifact", artifact), ("random", random))
            for el in group
        ]
        cube = spectrum.reshape(1, 1, -1)
        rows = []
        for element, role, matrix in tests:
            verdict = eds.audit_maps(cube, energy, [element], matrix, live_time_s, beam_kv=beam_kv)[0][0]
            naive_z = eds.line_test(energy, spectrum, element, theta, beam_kv)
            instrument = name.split("/")[1] if name.startswith("NIST5/") else name.split("/")[0]
            rows.append(
                {
                    "spectrum": name,
                    "instrument": instrument,
                    "truth_source": source,
                    "beam_kv": beam_kv,
                    "element": element,
                    "role": role,
                    "verdict": verdict["verdict"],
                    "naive": naive_z >= 5,
                    "overlap_aware": (verdict.get("z_raw") or 0) >= 5,
                    "audit": verdict["verdict"] == "real",
                }
            )
        return rows
    except Exception as error:  # noqa: BLE001 - a spectrum the fitter cannot handle is counted, not dropped silently
        return [{"spectrum": name, "error": f"{type(error).__name__}: {error}"}]


def items():
    out = []
    for path in sorted(NIST5.rglob("*.msa")):
        rel = str(path.relative_to(NIST5))
        if path.name.startswith("Residual") or "residual" in rel.lower() or "O-fit" in rel:
            continue
        out.append(("NIST5/" + rel, str(path), "msa"))
    out += [("famatinite/" + p.name, str(p), "msa") for p in sorted(FAMATINITE.glob("*.msa"))]
    out.append(("BAM EDS-TM002", None, "tm002"))
    return out


def split_of(name):
    development = name.startswith("famatinite/") or (
        name.startswith("NIST5/TESCAN_EDAX/") and "AlN_example" not in name
    )
    return "dev" if development else "test"


def rates(df):
    true, impostor = df[df.role == "true"], df[df.role != "true"]
    out = {}
    for level in ("naive", "overlap_aware", "audit"):
        out[level] = {
            "recall": _proportion(int(true[level].sum()), len(true)),
            "false_accept": _proportion(int(impostor[level].sum()), len(impostor)),
            **{
                f"false_accept_{r}": _proportion(int(df[df.role == r][level].sum()), int((df.role == r).sum()))
                for r in ("overlap", "artifact", "random")
            },
        }
    return out


def summarize(rows):
    df = pd.DataFrame([r for r in rows if "element" in r])
    summary = {
        "n_spectra": int(df.spectrum.nunique()),
        "n_tests": int(len(df)),
        "n_true_tests": int((df.role == "true").sum()),
        "n_impostor_tests": int((df.role != "true").sum()),
        "n_skipped": sum("skipped" in r for r in rows),
        "n_errors": sum("error" in r for r in rows),
        **rates(df),
    }
    summary["by_beam_kv"] = {
        f"{kv:g}": {"n_spectra": int(g.spectrum.nunique()), **{k: rates(g)[k] for k in ("naive", "audit")}}
        for kv, g in df.groupby("beam_kv")
    }
    summary["by_instrument"] = {
        ins: {"n_spectra": int(g.spectrum.nunique()), **{k: rates(g)[k] for k in ("naive", "audit")}}
        for ins, g in df.groupby("instrument")
    }
    misses = df[(df.role == "true") & ~df.audit].groupby(["instrument", "element", "verdict"]).size()
    false_accepts = df[(df.role != "true") & df.audit].groupby(["role", "element"]).size()
    summary["misses"] = [
        {"instrument": i, "element": e, "verdict": v, "n": int(n)}
        for (i, e, v), n in misses.sort_values(ascending=False).items()
    ]
    summary["false_accepts"] = [
        {"role": r, "element": e, "n": int(n)}
        for (r, e), n in false_accepts.sort_values(ascending=False).head(15).items()
    ]
    summary["errors"] = [r for r in rows if "error" in r][:20]
    return summary, df


def run_split(split, seed, processes):
    jobs = [(item, seed) for item in items() if split_of(item[0]) == split]
    with Pool(processes, initializer=warnings.filterwarnings, initargs=("ignore",)) as pool:
        return [row for rows in pool.imap_unordered(run_one, jobs, chunksize=2) for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processes", type=int, default=8)
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[0, 1, 2], help="seeds for the random controls (0 = frozen)"
    )
    parser.add_argument("--out", default=str(RESULTS / "eds_certified.json"))
    args = parser.parse_args()
    result = {"protocol": __doc__.split("\n\n")[2].replace("\n", " ")}
    result["dev"], _ = summarize(run_split("dev", 0, args.processes))
    result["test"], _ = summarize(run_split("test", 0, args.processes))
    audit, naive = result["test"]["audit"], result["test"]["naive"]
    print(
        f"test: recall {audit['recall'][0]:.3f}, false accept {audit['false_accept'][0]:.3f}"
        f" (unchecked peak identification {naive['false_accept'][0]:.3f})"
    )
    per_seed = []
    for seed in args.seeds:
        summary = result["test"] if seed == 0 else summarize(run_split("test", seed, args.processes))[0]
        per_seed.append(
            {
                "seed": seed,
                **{
                    f"{level}_{key}": summary[level][key][0]
                    for level in ("naive", "audit")
                    for key in ("false_accept", "false_accept_random", "recall")
                },
            }
        )
    table = pd.DataFrame(per_seed)
    result["test_random_control_seeds"] = {
        "seeds": args.seeds,
        "per_seed": per_seed,
        "mean": table.drop(columns="seed").mean().to_dict(),
        "sd": table.drop(columns="seed").std(ddof=1).to_dict() if len(table) > 1 else {},
    }
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=1, default=float)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
