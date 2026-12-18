"""Register every channel pair of the three samples and write results/registration.json.

The new offsets are compared with the stored file first; the file is replaced only if every offset agrees within
the tolerance and every trust level and preferred model is unchanged (use --force to replace it regardless).
Takes several minutes: the sub-pixel search and the similarity fit resample each pair many times.
"""

import argparse
import json

from clear_microscopy import align
from clear_microscopy.data import RESULTS, SAMPLES


def differences(new: dict, stored: dict, tolerance_um: float) -> list[str]:
    problems = []
    for sample, rows in new.items():
        old = {row["pair"]: row for row in stored.get(sample, [])}
        for row in rows:
            ref = old.get(row["pair"])
            if ref is None:
                problems.append(f"{row['pair']}: not in the stored file")
                continue
            shift = max(abs(a - b) for a, b in zip(row["offset_um"], ref["offset_um"], strict=True))
            if shift > tolerance_um:
                problems.append(f"{row['pair']}: offset differs by {shift:.3f} um")
            if row["trust"] != ref["trust"]:
                problems.append(f"{row['pair']}: trust {row['trust']} (stored {ref['trust']})")
            preferred = bool((row["similarity"] or {}).get("preferred"))
            if preferred != bool((ref["similarity"] or {}).get("preferred")):
                problems.append(f"{row['pair']}: preferred model changed")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tolerance-um", type=float, default=0.02)
    parser.add_argument("--force", action="store_true", help="replace the stored file even if results differ")
    args = parser.parse_args()
    new = {}
    for sample in SAMPLES:
        new[sample] = align.run_registration(sample)
        for row in new[sample]:
            dx, dy = row["offset_um"]
            print(f"{row['pair']:50s} offset ({dx:+7.3f}, {dy:+7.3f}) um  trust {row['trust']}")
    path = RESULTS / "registration.json"
    problems = differences(new, json.loads(path.read_text()), args.tolerance_um) if path.exists() else []
    if problems and not args.force:
        print("Stored file kept; differences:")
        for p in problems:
            print("  " + p)
        return
    path.write_text(json.dumps(new, indent=1) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
