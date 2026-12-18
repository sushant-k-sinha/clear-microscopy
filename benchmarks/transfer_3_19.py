"""Transfer to challenge 3.19, "Know when to stop": a physics-fixed measurement and a calibrated choice to acquire more.

The task (DL4EM/michack3-reliable-sem; HCCI data, CC BY 4.0): the eutectic-carbide area fraction of high-Cr cast iron
from SEM views of 12 regions on 3 specimens, deciding per region whether to accept the cheap low-dwell BSE view, request
the high-dwell view, or abstain. Scoring is the starter's own: Dataset and Replay (labels never reach a policy) and
summarize() (region errors macro-averaged over specimens), on specimen-held-out folds.

What carries over from CLEAR is the Explain step's physics and the Recommend step's decision form.
- Measurement fixed by physics rather than learned: BSE contrast is atomic-number contrast, and M7C3 carbides
  ((Cr,Fe)7C3, mean Z about 23) are darker than the Fe matrix (Z about 26) in all 12 regions, so the polarity is set
  in advance. Each image is smoothed above the pixel noise, thresholded per image (Otsu, or a 2- or 3-component
  Gaussian mixture), cleaned of small objects and hole-filled; the variant is chosen on the training specimens only.
- Reliability from the image alone: the spread of the fraction across the measurement variants on the acquired view.
- Upgrade: request the high-dwell view for the regions with the largest spread (half the regions, the same budget as
  the starter's quality gate), compared with budget-matched random upgrades over 20 seeds.
- Abstain: accept only when the spread is below a threshold calibrated on the training specimens so that the share
  of accepted regions with error above 5 pp stays below 0.25.

Protocol as in the research version (Dec 16, 2026). One implementation change: the Gaussian mixture is fitted by our
own expectation-maximisation (quantile start) instead of scikit-learn, so the release does not depend on it.

Setup: git clone https://github.com/DL4EM/michack3-reliable-sem into data/public/transfer_3_19/ and run its
scripts/download_data.py there (about 290 MiB). Writes results/transfer_3_19.json and results/transfer_3_19_rois.csv.gz.
About three minutes.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy import ndimage

from clear_microscopy.data import PROJECT, RESULTS

STARTER = PROJECT / "data" / "public" / "transfer_3_19" / "michack3-reliable-sem"
DATA = STARTER / "data" / "processed"
DOWNSAMPLE = 4  # measure at 256 x 256 (fractions are area-based); masks are upsampled for IoU
VARIANTS = tuple(f"{kind}_s{sigma:g}" for sigma in (2.0, 4.0) for kind in ("otsu", "gmm2", "gmm3"))
UPGRADE_FRACTION = 0.5
TOLERANCE_PP = 5.0
ALPHA = 0.25
SEEDS = range(20)


def starter():
    """The organisers' package, imported from the cloned starter."""
    if str(STARTER / "src") not in sys.path:
        sys.path.insert(0, str(STARTER / "src"))
    from reliable_sem import benchmark, core

    return core, benchmark


def gaussian_mixture_1d(x, k: int, iterations: int = 200, tol: float = 1e-8):
    """Means, sds and weights of a k-component Gaussian mixture fitted to 1-D data by EM, started at quantiles."""
    means = np.quantile(x, (np.arange(k) + 0.5) / k)
    sds = np.full(k, x.std() / k + 1e-6)
    weights = np.full(k, 1.0 / k)
    previous = -np.inf
    for _ in range(iterations):
        density = weights * np.exp(-0.5 * ((x[:, None] - means) / sds) ** 2) / sds
        total = density.sum(1, keepdims=True) + 1e-300
        log_likelihood = float(np.log(total).sum())
        resp = density / total
        n = resp.sum(0) + 1e-12
        weights, means = n / len(x), (resp * x[:, None]).sum(0) / n
        sds = np.sqrt((resp * (x[:, None] - means) ** 2).sum(0) / n) + 1e-6
        if log_likelihood - previous < tol * abs(log_likelihood):
            break
        previous = log_likelihood
    return means, sds, weights


def darkest_component(z, k: int):
    """Pixels assigned to the darkest of k mixture components (fitted on every fifth pixel)."""
    means, sds, weights = gaussian_mixture_1d(z.ravel()[::5], k)
    density = weights * np.exp(-0.5 * ((z.reshape(-1, 1) - means) / sds) ** 2) / sds
    return (density.argmax(1) == int(np.argmin(means))).reshape(z.shape)


def clean(mask, min_px: int = 100):
    """Opening, removal of objects under ``min_px`` pixels (secondary carbides, pores) and hole filling."""
    mask = ndimage.binary_opening(mask, iterations=1)
    labels, n = ndimage.label(mask)
    if n:
        sizes = ndimage.sum(np.ones_like(mask), labels, range(1, n + 1))
        mask = np.isin(labels, 1 + np.where(sizes >= min_px)[0])
    return ndimage.binary_fill_holes(mask)


def measure(image, variant: str):
    """Carbide mask (full resolution) and area fraction for one BSE image; dark means carbide (lower mean Z)."""
    core, _ = starter()
    kind, sigma = variant.split("_s")
    a = core.normalize(image)
    a = a.reshape(a.shape[0] // DOWNSAMPLE, DOWNSAMPLE, a.shape[1] // DOWNSAMPLE, DOWNSAMPLE).mean((1, 3))
    smooth = ndimage.gaussian_filter(a, float(sigma))
    z = (smooth - smooth.min()) / (np.ptp(smooth) + 1e-9)
    mask = clean(z < core.otsu(z) if kind == "otsu" else darkest_component(z, int(kind[-1])))
    return np.kron(mask, np.ones((DOWNSAMPLE, DOWNSAMPLE), bool)), float(mask.mean())


def variant_fractions(image) -> dict:
    return {v: measure(image, v)[1] for v in VARIANTS}


def spread_pp(fractions: dict) -> float:
    """Image-only reliability: the spread of the fraction across measurement variants, in percentage points."""
    return 100.0 * float(np.std(list(fractions.values())))


def choose_variant(dataset, train, view: str) -> str:
    """The variant with the smallest mean error on the training specimens."""
    errors = {
        v: np.mean([abs(measure(dataset.image(r["roi"], view), v)[1] - dataset.label(r["roi"]).mean()) for r in train])
        for v in VARIANTS
    }
    return min(errors, key=errors.get)


def calibrate_spread(dataset, train, variant: str, view: str) -> float:
    """Largest spread threshold such that, on the training specimens, at most ALPHA of the accepted regions have an
    error above TOLERANCE_PP."""
    points = []
    for r in train:
        fractions = variant_fractions(dataset.image(r["roi"], view))
        points.append((spread_pp(fractions), 100 * abs(fractions[variant] - dataset.label(r["roi"]).mean())))
    points.sort()
    best = -np.inf
    for i in range(1, len(points) + 1):
        if np.mean([error > TOLERANCE_PP for _, error in points[:i]]) <= ALPHA:
            best = points[i - 1][0]
    return best


def run() -> tuple[list[dict], dict]:
    """Every policy on the three specimen-held-out folds with the starter's Replay; returns region rows and summary."""
    core, bench = starter()
    dataset = core.Dataset(DATA)
    rows = []
    for held, train, test in dataset.folds():
        v_low, v_high = choose_variant(dataset, train, "bse_low"), choose_variant(dataset, train, "bse_high")
        tau = calibrate_spread(dataset, train, v_low, "bse_low")
        training_mean = float(np.mean([dataset.label(r["roi"]).mean() for r in train]))
        risk = [spread_pp(variant_fractions(core.Replay(r, dataset.image).request("bse_low").image)) for r in test]
        ranked = set(np.argsort(-np.asarray(risk), kind="stable")[: int(round(UPGRADE_FRACTION * len(test)))])
        costs = [r["views"]["bse_high"]["dwell_s"] * 1e6 * np.prod(r["crop_yxhw"][-2:]) for r in test]
        policies = {
            "ours_always_low": set(),
            "ours_always_high": set(range(len(test))),
            "ours_risk_ranked_upgrade": ranked,
            "ours_abstain_calibrated": set(),
            "training_mean": set(),
        }
        for seed in SEEDS:
            policies[f"ours_random_upgrade_seed{seed}"] = bench.budget_matched_random(costs, ranked, seed)
        for name, upgrades in policies.items():
            for i, r in enumerate(test):
                replay = core.Replay(r, dataset.image)
                mask, fraction = measure(replay.request("bse_low").image, v_low)
                if i in upgrades:
                    mask, fraction = measure(replay.request("bse_high").image, v_high)
                if name == "training_mean":
                    fraction, mask = training_mean, None
                truth = dataset.label(r["roi"])  # read by the evaluator only, after the decision
                rows.append(
                    {
                        "held_out_specimen": held,
                        "specimen": r["specimen"],
                        "roi": r["roi"],
                        "policy": name,
                        "prediction_fraction": fraction,
                        "reference_fraction": float(truth.mean()),
                        "error_pp": abs(fraction - float(truth.mean())) * 100,
                        "iou": None if mask is None else core.iou(mask, truth),
                        "accepted": not (name == "ours_abstain_calibrated" and risk[i] > tau),
                        "cost_proxy": replay.cost,
                        "requested": ";".join(replay.requested),
                        "risk_spread_pp": risk[i],
                        "variant_low": v_low,
                        "variant_high": v_high,
                        "tau_pp": tau,
                    }
                )
    return rows, bench.summarize(rows, TOLERANCE_PP)


def main() -> None:
    _, bench = starter()
    baselines = {}
    for method in ("fitted", "otsu"):  # the organisers' baselines, rerun with their own code
        summary = bench.run(str(DATA), str(STARTER / "results" / f"repro_{method}"), method=method, abstain=True)
        keys = ("mae_pp", "iou", "coverage", "wrong_stop_fraction_of_all", "cost_proxy", "per_specimen")
        baselines[method] = {k: {kk: v[kk] for kk in keys} for k, v in summary["policies"].items()}
    rows, summary = run()
    pd.DataFrame(rows).to_csv(RESULTS / "transfer_3_19_rois.csv.gz", index=False)
    random = [v for k, v in summary.items() if k.startswith("ours_random_upgrade_seed")]
    out = {
        "starter_baselines": baselines,
        "policies": {k: v for k, v in summary.items() if not k.startswith("ours_random_upgrade_seed")},
        "random_upgrade_20_seeds": {
            "mae_pp_mean": float(np.mean([v["mae_pp"] for v in random])),
            "mae_pp_min": float(np.min([v["mae_pp"] for v in random])),
            "mae_pp_max": float(np.max([v["mae_pp"] for v in random])),
            "cost_proxy": float(np.mean([v["cost_proxy"] for v in random])),
        },
    }
    (RESULTS / "transfer_3_19.json").write_text(json.dumps(out, indent=1, default=float))
    for name, v in out["policies"].items():
        print(f"{name:26s} error {v['mae_pp']:.2f} pp  coverage {v['coverage']:.2f}  cost {v['cost_proxy']:.0f}")
    print("random upgrades (20 seeds):", {k: round(v, 2) for k, v in out["random_upgrade_20_seeds"].items()})


if __name__ == "__main__":
    main()
