"""Recompute every result on the challenge data, in dependency order, then redraw the figures.

Steps that need data you do not have are skipped with a note: the challenge package (data/challenge) for everything,
and the supplementary wire spectrum image (data/challenge_supplement) for the element-map audit and the tantalum test.
About 25 minutes on a laptop with eight cores.

Usage: python scripts/reproduce_results.py
"""

import subprocess
import sys
from pathlib import Path

from clear_microscopy.data import DATA
from clear_microscopy.eds import SUPPLEMENT

SCRIPTS = Path(__file__).resolve().parent
STEPS = (
    ("run_registration.py", "challenge"),
    ("run_link.py", "challenge"),
    ("run_checks.py", "challenge"),
    ("make_processed_data.py", "challenge"),
    ("run_eds_audit.py", "supplement"),
    ("run_ta_escape.py", "supplement"),
    ("run_explain.py", "challenge"),
    ("run_geometry.py", "challenge"),
    ("make_height_maps.py", "challenge"),
    ("run_recommend.py", "challenge"),
    ("export_requests.py", "challenge"),
    ("make_figures.py", None),
)


def main() -> None:
    available = {"challenge": DATA.exists(), "supplement": DATA.exists() and SUPPLEMENT.exists(), None: True}
    if not available["challenge"]:
        print(f"The challenge package is not in {DATA}; see data/README.md. Only the figures are redrawn.")
    for script, needs in STEPS:
        if not available[needs]:
            missing = "supplementary wire EDS" if needs == "supplement" else "challenge package"
            print(f"skip  {script} (needs the {missing})")
            continue
        print(f"run   {script}", flush=True)
        subprocess.run([sys.executable, str(SCRIPTS / script)], check=True)


if __name__ == "__main__":
    main()
