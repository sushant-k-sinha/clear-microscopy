"""Record the example conversations that the app replays without an API key -> results/agent_runs/.

Each request runs once with Claude Opus 5.5; AFM tiles are approved automatically and marked as such in the
transcript. Needs ANTHROPIC_API_KEY in .env. A few minutes.

Usage: python scripts/record_agent_runs.py
"""

from concurrent.futures import ThreadPoolExecutor

from clear_microscopy.agent.session import Session

REQUESTS = {
    "brass_roughness": "Find Cu-rich regions with notable surface relief and recommend where to measure roughness. "
    "I want the top 5.",
    "polymer_domains": "Which LDPE domains larger than 1 um^2 stand more than 30 nm above their surroundings? "
    "Measure only as much as needed.",
    "wire_tantalum": "The wire's EDS export includes a tantalum map. Is there tantalum in this wire?",
    "brass_dark_spots": "What are the strongest dark spots in the brass BSD composition image: composition or "
    "relief? What should I measure to find out?",
    "wire_bsd_height": "Give me the BSD height of the Nb bundles in the wire.",
}


def record(item):
    name, request = item
    session = Session(auto_approve=True)
    status = session.send(request)
    path = session.save(name)
    return name, status, round(session.lab.instrument_s / 60, 1), path.name


def main() -> None:
    with ThreadPoolExecutor(max_workers=len(REQUESTS)) as pool:
        for name, status, minutes, file in pool.map(record, REQUESTS.items()):
            print(f"{name:18s} {status:8s} {minutes:6.1f} AFM min  -> {file}")


if __name__ == "__main__":
    main()
