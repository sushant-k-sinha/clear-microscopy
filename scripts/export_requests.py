"""Save the three requests' candidate tables (cheap features and recorded AFM values) for the app's live session.

Writes results/requests/<sample>.csv and <sample>.json. Needs the challenge package in data/challenge.
"""

from clear_microscopy import queries, workbench
from clear_microscopy.data import SAMPLES


def main() -> None:
    for sample in SAMPLES:
        universe = queries.REQUESTS[sample]()
        workbench.save_request(universe)
        print(f"{sample}: {len(universe.candidates)} candidates -> {workbench.REQUESTS / sample}.csv")


if __name__ == "__main__":
    main()
