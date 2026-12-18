"""Audit the element maps shipped with the challenge package: which elements does each sample's spectrum support?

Writes results/eds_audit.json. Needs the challenge package in data/challenge and, for the wire, the supplementary wire
EDS data (CLEAR_SUPPLEMENT, default data/challenge_supplement). About one minute.
"""

import argparse
import json

from clear_microscopy import eds
from clear_microscopy.data import RESULTS, SAMPLES


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(RESULTS / "eds_audit.json"))
    args = parser.parse_args()
    report = {}
    for sample in SAMPLES:
        cube, energy_kev, claimed, matrix, live_time_s, note = eds.load_audit_sample(sample)
        rows, info = eds.audit_maps(cube, energy_kev, claimed, matrix, live_time_s)
        unsupported = [r["element"] for r in rows if not r["verdict"].startswith("real")]
        report[sample] = {
            "note": note,
            "info": info,
            "rows": rows,
            "summary": {"maps_tested": len(rows), "unsupported": unsupported},
        }
        print(f"{sample}: {len(rows) - len(unsupported)} of {len(rows)} maps supported")
    tested = sum(len(report[s]["rows"]) for s in SAMPLES)
    unsupported = sum(len(report[s]["summary"]["unsupported"]) for s in SAMPLES)
    report["summary"] = {"maps_tested": tested, "supported": tested - unsupported, "unsupported": unsupported}
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=1, default=float)
    print(f"{unsupported} of {tested} maps unsupported -> {args.out}")


if __name__ == "__main__":
    main()
