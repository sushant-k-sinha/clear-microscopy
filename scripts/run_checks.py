"""Build the check report of every sample: results/checks.json and a short readable results/checks.md."""

import argparse
import json

from clear_microscopy import checks
from clear_microscopy.data import RESULTS, SAMPLES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-field-of-view", action="store_true", help="skip the slower field-of-view checks")
    args = parser.parse_args()
    reports = []
    for sample in SAMPLES:
        report = checks.build_report(sample, with_field_of_view=not args.skip_field_of_view)
        counts = report["summary"]
        print(f"{sample}: {counts['error']} errors, {counts['warn']} warnings, {counts['info']} notes")
        reports.append(report)
    (RESULTS / "checks.json").write_text(json.dumps(reports, indent=1, default=float) + "\n")
    (RESULTS / "checks.md").write_text(checks.to_markdown(reports))
    print(f"wrote {RESULTS / 'checks.json'} and {RESULTS / 'checks.md'}")


if __name__ == "__main__":
    main()
