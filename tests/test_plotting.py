import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from clear_microscopy import plotting


def test_house_style_sets_serif_fonts_and_inward_ticks():
    plotting.use_style()
    assert plt.rcParams["font.family"] == ["serif"]
    assert plt.rcParams["font.serif"][0] == "Times New Roman"
    assert plt.rcParams["xtick.direction"] == "in" and plt.rcParams["ytick.right"]


def test_save_writes_png_and_pdf(tmp_path):
    plotting.use_style()
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    plotting.panel_label(ax, "a")
    plotting.save(fig, tmp_path / "figure.png")
    assert (tmp_path / "figure.png").exists() and (tmp_path / "figure.pdf").exists()
