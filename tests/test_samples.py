import json

import numpy as np
import pytest

from clear_microscopy import contrast, sample_analysis, samples


def write_sample(tmp_path, shift_um=(0.4, -0.25), register=True):
    """A synthetic scene saved as files; the EDS file's stated coordinates are wrong by ``shift_um``."""
    stack, _ = contrast.synthetic_scene(seed=0)
    x0, x1, y0, y1 = stack.extent
    extent = [x0, x1, y0, y1]
    wrong = [x0 + shift_um[0], x1 + shift_um[0], y0 + shift_um[1], y1 + shift_um[1]]
    for name, image in (("se", stack.electron["SE"]), ("bsd", stack.electron["BSD sum"])):
        np.save(tmp_path / f"{name}.npy", image)
    np.save(tmp_path / "eds.npy", stack.material["EDS Z"])
    np.save(tmp_path / "afm.npy", stack.height_um)
    eds = {"role": "material", "file": "eds.npy", "extent_um": wrong}
    if register:
        eds["register"] = {
            "fixed": "BSD sum",
            "prep_fixed": {"lowpass_um": 0.3},
            "prep_moving": {"lowpass_um": 0.3},
            "search_um": 1.5,
            "coarse_px_um": 0.1,
            "fine_px_um": 0.05,
        }
    desc = {
        "name": "synthetic",
        "root": str(tmp_path),
        "grid": {"channel": "SE", "bin": 1},
        "channels": {
            "SE": {"role": "electron", "file": "se.npy", "extent_um": extent},
            "BSD sum": {"role": "electron", "file": "bsd.npy", "extent_um": extent},
            "EDS Z": eds,
            "AFM height": {"role": "height", "file": "afm.npy", "extent_um": extent},
        },
        "request": {"k": 3},
    }
    path = tmp_path / "synthetic.json"
    path.write_text(json.dumps(desc))
    return path, stack


def test_registration_puts_a_misplaced_map_back(tmp_path):
    path, truth = write_sample(tmp_path)
    stack, rows = samples.build_stack(samples.load_description(path))
    unregistered, _ = samples.build_stack(samples.load_description(write_sample(tmp_path, register=False)[0]))
    reference = truth.material["EDS Z"]

    def r(image):
        use = np.isfinite(image)
        return np.corrcoef(image[use], reference[use])[0, 1]

    assert len(rows) == 1
    assert r(stack.material["EDS Z"]) > 0.95
    assert r(stack.material["EDS Z"]) > r(unregistered.material["EDS Z"]) + 0.1


def test_analysis_runs_the_steps_the_channels_allow_and_says_why_it_skips_the_rest(tmp_path):
    path, _ = write_sample(tmp_path)
    summary, features, preview = sample_analysis.analyse(samples.load_description(path))
    assert {"explain", "registrations", "checks"} <= set(summary)
    assert "height" in summary["skipped"] and "quadrants" in summary["skipped"]["height"]
    assert len(features) > 0 and set(features.channel) == {"SE", "BSD sum"}
    assert "electron: SE" in preview


def test_descriptions_with_missing_parts_are_rejected(tmp_path):
    path, _ = write_sample(tmp_path)
    desc = json.loads(path.read_text())
    desc["channels"]["BSD NE"] = {"role": "quadrant", "quadrant": "NE", "file": "bsd.npy"}
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(desc))
    with pytest.raises(ValueError, match="quadrant"):
        samples.load_description(bad)
    desc = json.loads(path.read_text())
    desc["grid"]["channel"] = "nonexistent"
    bad.write_text(json.dumps(desc))
    with pytest.raises(ValueError, match="grid"):
        samples.load_description(bad)
