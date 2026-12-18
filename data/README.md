# Data

Nothing in this folder except `processed/` is part of the repository. Raw data stay with their owners; this page says
where to get each dataset and where to put it.

## Challenge package (required for full recomputation)

The SEM, BSD, EDS and AFM data of the three samples (two-phase brass, PS/LDPE polymer, Nb3Sn wire) were released for
challenge 1.22 of the ML for Microscopy Hackathon 3 (December 2026); the data provider is credited in the
acknowledgements of the main README. Download the challenge 1.22 data archive from the challenge page and unpack it so
that the sample folders sit directly under `data/challenge/`:

```
data/challenge/Brass/data/Brass/...
data/challenge/Polymer/data/Polymer/...
data/challenge/Superconducting_Wire/data/Superconducting_Wire/...
```

SHA-256 of the archive: `a7d002b980aff8901a7e37839103cdb82cb6049bf1d7ddb40589baba1d6ae91c`.
Set `CLEAR_DATA` to use another location. The raw files are not redistributed here.

The wire EDS spectrum image used for the tantalum analysis and the wire's element-map audit was shared by the data
provider during the event and is available from them on request. Place it in `data/challenge_supplement/` (or set
`CLEAR_SUPPLEMENT`); its results are included in `results/`.

## Processed arrays (included)

`processed/` holds registered, downsampled channels and summed spectra derived from the challenge package, so that the
notebooks and the app run without the raw download. The data provider approved sharing derived figures and processed
arrays. They are produced by `scripts/make_processed_data.py`.

## Public benchmark data (optional)

`python scripts/download_public_data.py` fetches the datasets that can be downloaded automatically into
`data/public/` and checks their SHA-256. Two datasets have to be downloaded by hand.

| Dataset | Used for | Source | Licence | Size | Fetched by script |
|---|---|---|---|---|---|
| NIST 5 keV EDS spectrum archive (mds2-2853) | Element-map audit benchmark | https://data.nist.gov/od/ds/mds2-2853/5keV_Analysis_Spectrum_Archive.zip | NIST open licence | 2.9 MB | yes |
| NIST SEM/EDS famatinite set (mds2-2469), standards | Element-map audit benchmark | https://data.nist.gov/od/ds/mds2-2469/Famatinite.tar.gz | NIST open licence | 48 MB | yes |
| BAM EDS-TM002 spectrum (exspy example data) | Element-map audit benchmark | https://github.com/hyperspy/exspy (`exspy/data/EDS_SEM_TM002.hspy`) | GPL-3.0 | 31 kB | yes |
| Vickers imprint, three BSE segments (sem2surface example) | Slope linearity at 22 degrees | https://github.com/vyastreb/sem2surface (`examples/Vickers_imprint`) | BSD-3-Clause | 10 MB | yes |
| DKL-BEPS PbTiO3 3 um grid | Planner benchmark | https://github.com/rbulanadi/DeepKernelPairwiseLearning (`PTO/PTO_BEPS_3um.npz`) | none stated (research data, ORNL CNMS) | 23 MB | yes |
| DiLiGenT photometric stereo | Quadrant slope estimator | https://sites.google.com/site/photometricstereodata/single | research use, all rights reserved | 892 MB | no: download `DiLiGenT.zip`, unpack to `data/public/diligent/DiLiGenT/` |
| NFH-SEM multi-view 4Q-BSE | BSD height shape | https://github.com/zju3dv/NFH-SEM | research and non-profit use | large | no: unpack the `lion` and `wukong` scenes to `data/public/nfh_sem_4qbse/` |
| Electron backscattering coefficients (Akbari et al. 2023) | Backscatter-yield model check | https://zenodo.org/records/7810951 | CC BY 4.0 | 0.5 MB | no: unpack `Energy dependence (csv).rar` to `data/public/bse_backscatter_akbari2023/extracted/Energy dependence (csv)/` |
| BE-PFM BiFeO3, 128 x 128 | Second planner benchmark | https://zenodo.org/records/3667000 | CC BY 4.0 | 16 MB | no: save `BEPFM_image_0001_128x128.h5` to `data/public/bepfm_bfo_zenodo3667000/` |

## Transfer studies (optional)

Notebook 06 applies CLEAR's decision layers to three other challenges of the hackathon, scored by their organisers' own
code. Each starter is cloned into its own folder and read, not modified.

| Challenge | Used for | Source | Licence | Size | Setup |
|---|---|---|---|---|---|
| 3.19 "Know when to stop" (HCCI subset) | `benchmarks/transfer_3_19.py` | https://github.com/DL4EM/michack3-reliable-sem; data https://doi.org/10.5281/zenodo.21931379 | MIT (code), CC BY 4.0 (data) | 290 MB | clone into `data/public/transfer_3_19/` and run its `scripts/download_data.py` |
| 3.20 "Trust the field" (and HoloDenoiser vacuum holograms) | `benchmarks/transfer_3_20.py` | https://github.com/DL4EM/michack3-trustworthy-holography; vacuum holograms Zenodo 22226804 | MIT (code), CC BY 4.0 (data) | 81 MB | clone into `data/public/transfer_3_20/`; for the vacuum check run `python -m holo_challenge.download` there |
| 1.27 "Trust the fill" | `benchmarks/transfer_1_27.py` | KalininGroup 2026 ML for Microscopy repository, challenge 1.27 folder | as stated there; the truth stays on the organisers' scoring server | small | copy `scoring_client.py` into `data/public/transfer_1_27/` and make a virtual environment there with numpy, scipy, scikit-image and gradio_client |
