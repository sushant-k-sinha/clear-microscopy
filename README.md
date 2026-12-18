# CLEAR

**Check, link, explain, anchor, recommend: a physics-guided AI workflow for correlative SEM–EDS–AFM.**

[![CI](https://github.com/sushant-k-sinha/clear-microscopy/actions/workflows/ci.yml/badge.svg)](https://github.com/sushant-k-sinha/clear-microscopy/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-1f4e9c.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-1f4e9c.svg)](pyproject.toml)

![The five steps of CLEAR, the question each answers, and how each was tested](figures/fig1_pipeline.png)

A correlative microscope that combines an SEM with a four-quadrant backscattered-electron (BSD) detector, EDS and an
in-situ AFM records many views of the same surface, but each view mixes composition and topography in its own way,
and the views are not always where their metadata say. This repository is our entry to challenge 1.22, "Find It,
Measure It", of the ML for Microscopy Hackathon 3, built on correlative SEM, BSD, EDS and AFM data from a two-phase brass, a
PS/LDPE polymer blend and a Nb₃Sn superconducting wire. CLEAR checks the data, links the channels, explains the
contrast, anchors SEM heights to AFM, and recommends the next measurement. Each step is a tested Python component, and
Claude can drive them in plain language, asking before every AFM tile.

**Walkthrough.** A 90-second annotated screen recording of the app on brass, from checking and linking the channels to
the planner's decision to stop: [media/clear_walkthrough.mp4](media/clear_walkthrough.mp4). To run the app yourself,
see [Usage](#usage) (`make app`).

## Results on the challenge tasks

| Part of the brief | What CLEAR delivers | Result on the challenge data | Baseline | Notebook |
| --- | --- | --- | --- | --- |
| Data check | Registration of every channel pair with an uncertainty; an audit of every element map | BSD height against AFM: r = 0.89 after registration. 12 of 20 element maps are not supported by their spectra; the wire's "tantalum" is the Si escape peak of Sn Lα | r = −0.41 with the stored coordinates | [01](notebooks/01_check.ipynb) |
| Task 1: composition or topography | A cause label (composition, relief, both) with a probability for every feature; what drives each channel | Label accuracy 94 ± 4% on synthetic scenes with known causes (10 seeds); segmentations score AUC 0.88–0.97 against an independent channel; on the wire, composition and relief coincide: Nb-rich bundles stand 121 nm (115–125 nm) above the Cu | EDS alone 86%, BSD alone 84%; AUC 0.51–0.63 with the package coordinates | [02](notebooks/02_explain_contrast.ipynb) |
| Task 2: surface geometry | Metric height from the BSD quadrants, anchored to AFM, with 95% intervals | Held-out error 13.8 nm (brass) and 10.5 nm (polymer); 93% and 95% of held-out pixels inside the 95% interval | Shape-from-shading baseline with a fitted scale: 19.3 and 15.2 nm | [03](notebooks/03_surface_geometry.ipynb) |
| Task 3: find and recommend | Ranked candidates, the next measurement for each (EDS spot, AFM tile or zoomed scan) and a stopping rule; a Claude assistant over the same tools | The brief's example request answered in 21 min of instrument time; top 5 found fastest on polymer and wire; zoomed scans offered but not needed on brass. The stopping rule is a heuristic, not a guarantee: it misses one near-tie of the top 5 on brass and polymer (value captured 0.987 and 0.999) and is least reliable on the wire (0.71), where 8 random audit tiles restore it (1.00) | Confirming every candidate by EDS first: 55 min; random, raster, spatial GP, single-channel ranking | [04](notebooks/04_find_and_recommend.ipynb) |
| Task 4: across samples | Every step on brass, polymer and wire where the data allow; which signal supports which conclusion, at which scale | SE identifies the wire's Nb bundles (AUC 0.92) but not brass phases (0.57); the BSD sum separates brass phases only when averaged over 0.5 µm or more | Per-channel AUC by scale | [04](notebooks/04_find_and_recommend.ipynb) |

Two physical findings came out of the analysis. The slope constant that converts BSD quadrant signals to surface slope
is 2.5 on brass but 11 on the polymer, because a thin film on silicon sends most backscattered electrons from the
substrate; and BSD sees soft LDPE domains 3.4 nm higher than contact-mode AFM does (95% interval 1.7–5.0 nm),
consistent with the tip compressing them.

## Validation on public data

| Step | Public data | Result | Baseline or truth |
| --- | --- | --- | --- |
| Check | 379 spectra of certified composition from instruments not used in development (NIST, BAM) | Recall 0.955, false accept 0.073 | Peak identification: 0.953 and 0.523 |
| Anchor | DiLiGenT photometric stereo, Vickers imprint, NFH-SEM four-quadrant BSE | 16.2° normal error with four lights; held-out facets at 21.5–22.5°; shape r 0.30–0.82 | 96 lights: 15.4°; indenter facets: 22° |
| Recommend | DKL-BEPS PbTiO₃ (10 seeds) | 92 ± 12% of the top 25 found after measuring 4% | Spatial GP 53%, random 4% |
| Assistant | 20 requests, 5 runs per model; the same in three paraphrases; 20 adversarial requests including instructions planted in tool output; 6 diagnostic questions | Claude Opus 5.5 solves 100 of 100 runs, Haiku 5.5 96, Sonnet 5.5 91; unchanged under paraphrase; no planted instruction followed (0 of 24); with tools, 28/30 and 29/30 diagnostic answers correct | From memory: 19/30 and 1/30 |
| Transfer | Three other challenges of the same hackathon, scored by their organisers' code: 3.19 (SEM, when to stop), 1.27 (inpainting uncertainty), 3.20 (holography, when to stop) | 3.19: 10.7 pp from the cheapest view; 1.27: 90% intervals cover 0.89–0.90 on five image types; 3.20: 86 of 300 scenes accepted with 12.6 frames, 2 wrong | 3.19: organisers' best 14.3 pp; 1.27: global-std intervals cover 0.74–0.81; 3.20: organisers' gate 72 accepted with 27.8 frames, 3 wrong |

## Stress tests and known-truth checks

| What was tested | How | Result |
| --- | --- | --- |
| Registration | 9 channel pairs, 12 known offsets each, 3 noise levels | Median error 25 nm (raw correlation peak: 93 nm); the 95% regions cover the truth in 90% of cases, too narrow on 3 pairs |
| Registration and labels | Every registered offset moved by 1, 3 and 10 standard deviations; the package coordinates | A 1 s.d. shift changes 2–10% of the contrast labels, nine in ten of them reported with probability below 0.8; with the package coordinates 35–100% of features lose their evidence |
| Element audit | Spectra thinned to 1–30% of their counts, 10 seeds | Real elements kept down to 3%; the tantalum map rejected at every dose; no element certified that the full spectrum rejects |
| Data checks | Planted scan-size errors and noise element maps | A stated field too large caught 30/30, too small 10/30; noise maps flagged 84–100%; no false alarm (0/15, 0/8) |
| Contrast labels | Synthetic scenes with 4× the noise, cause maps misplaced by 3 pixels, blurred EDS, correlated causes | Wrong cause for at most 3.4% of features under noise and misplacement (single-channel rules 14–22%); fails when the EDS footprint reaches the feature size |
| Height | 40 random held-out regions per sample | Lower error than shape-from-shading in 38/40 (brass) and 40/40 (polymer); intervals calibrated from 50% to 99% |
| AFM budget | 1–8 AFM tiles, random or at the highest BSD relief | Four relief-placed tiles give 15.6 nm (brass) and 9.9 nm (polymer) |
| Request suite | Every scoreable feature request (129 of 243: materials, properties, sizes, top 3–10), 20 starts each | Faster than random in 105, raster in 79, spatial GP in 91 of 129; slower than ranking by the obvious proxy in 77 (mostly depth requests, where that proxy is exactly right) |
| Stopping rule | Every candidate as the start | Misses one near-tie of the top 5 on brass and polymer (value 0.987, 0.999); on the wire value 0.71, restored to 1.00 by 8 random audit tiles |
| Claude as spectroscopist | 60 certified test spectra, Opus and Sonnet, alone or with the audit as a tool | Alone: false accepts 0.046–0.058 (audit 0.068) but more certified elements missed in overlaps (recall 0.874–0.897 vs 0.977); with the audit as a tool: recall 0.966–0.977, no significant difference from the audit |
| Claude as planner | Public DKL-BEPS map, 100 measurements in 12 rounds, 10 seeds: Claude alone, Claude with the planner's ranking, the planner alone | Opus 5.5 alone found 97% of the top 25 (planner 91%; better on 4 seeds, worse on 3); Sonnet 5.5 alone failed on one seed; the planner's ranking did not help Claude (Opus 88%) |
| Claude's eye | Opus scores each candidate tile from SE/BSD crops, 3 repeats, 179 tiles | Consistent (repeat Spearman 0.82–0.96) but weaker than the cheap image statistics (brass 0.53 vs up to 0.85); adds nothing to the planner |
| Assistant | Paraphrases, 20 adversarial requests with instructions planted in tool output, effort from low to xhigh, 15 open campaigns | Opus 120/120 paraphrases; 59/60 (Opus) and 55/60 (Sonnet) under pressure, 0/24 planted instructions followed; 39–40 of 40 at every effort; 14 of 15 key conclusions in every campaign |

## Installation

Python 3.11 is required.

```bash
git clone https://github.com/sushant-k-sinha/clear-microscopy.git
cd clear-microscopy
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock
pip install -e . --no-deps
cp .env.example .env    # add ANTHROPIC_API_KEY; needed only to talk to Claude live
```

## Data

The repository runs as cloned: `data/processed/` holds registered, downsampled channels derived from the challenge
packages (shared with the data provider's permission; see Acknowledgements), and `results/` holds every result. To recompute the results,
download the challenge package into `data/challenge/`; to rerun the public benchmarks, fetch their data with
`python scripts/download_public_data.py`. [data/README.md](data/README.md) gives sources, checksums and licences.
The raw data are not redistributed here.

## Usage

```bash
make app          # the workbench: run each step on a sample, a live measurement session, add samples, ask Claude
make notebooks    # run the six notebooks: one per part of the brief, public data, transfer
make figures      # redraw every figure from results/
make test         # unit tests
make results      # recompute everything on the challenge data (about 25 min; needs data/challenge)
make benchmarks   # rerun the public benchmarks (needs data/public)
make agent        # rerun the Claude benchmark and the saved conversations (needs ANTHROPIC_API_KEY)
make samples      # analyse every sample described in samples/ (see below)
```

To use the assistant from Python:

```python
from clear_microscopy.agent.session import Session

session = Session()  # Claude Opus 5.5
status = session.send("Find Cu-rich regions with notable surface relief and recommend where to measure roughness.")
while status == "awaiting_approval":  # every AFM tile waits for a decision
    calls = session.pending["calls"]
    print([call["input"] for call in calls])
    status = session.decide({call["id"]: True for call in calls})
print(session.events[-1]["text"])
```

## Analyse your own sample

The steps are not tied to the three challenge samples. Describe a new sample once, in a JSON file under `samples/`:
where its files are, the role of each (`electron`, `quadrant`, `material` or `height`), its extent in micrometres
(or a JSON sidecar), and which channel each one registers to. Then run

```bash
python scripts/analyse_sample.py samples/my_sample.json
```

or open the app's *Add a sample* page, fill in the form and press *Analyse this sample*. Every step the channels allow runs with the same
code as the challenge samples: registration with uncertainty, data checks, the contrast explanation, BSD height
anchored to AFM, and the planner replayed on the detected features. Steps the channels do not support are skipped
with the reason. The format is documented in `src/clear_microscopy/samples.py`. `samples/brass.json` describes the
brass sample this way and reproduces the built-in brass results: the same registrations, the same contrast label for
every feature, and the same held-out height error (13.77 nm).

## Repository layout

```text
src/clear_microscopy/   the package: data, align, checks, eds, contrast, bsd, physics, uncertainty,
                        queries, planner, samples, sample_analysis, figures, agent/
samples/                sample descriptions for scripts/analyse_sample.py and the app's Add a sample page
scripts/                one script per result on the challenge data, plus figures and data export
benchmarks/             one script per public benchmark, and the Claude benchmarks
notebooks/              01_check to 06_transfer
app/                    the Streamlit app
results/                every number in the README, notebooks and reports, as JSON and CSV
figures/                Figures 1–8 (PNG and PDF)
data/                   processed arrays; raw data go here (see data/README.md)
tests/                  unit tests and a headless test of every app page
media/                  an annotated walkthrough of the app (MP4)
```

## Citation

If you use CLEAR, please cite it as described in [CITATION.cff](CITATION.cff).

## Licence and acknowledgements

Code is released under the [MIT licence](LICENSE). The heading font in the app, STIX Two Text, is under the SIL Open
Font Licence. Public datasets keep their own licences, listed in [data/README.md](data/README.md).

We thank Quantum Design for the FusionScope data and for answering our questions during the event, and the organisers
of the ML for Microscopy Hackathon 3. Claude (Anthropic) is a component of this work, and was also used as a coding
and writing assistant; all results were checked by the author.
