# Data checks

Offsets: a feature at stage position p in the fixed channel sits at p + offset in the moving channel.

## Alignment

| Pair | Offset (um) | Sigma (um) | Model | Trust |
|---|---|---|---|---|
| brass: SE vs BSD sum (control) | (+0.03, -0.01) | (0.02, 0.02) | translation | high |
| brass: AFM height -> BSD height | (-10.77, +6.30) | (0.07, 0.06) | similarity | high |
| brass: EDS counts -> BSD height | (-4.59, -2.16) | (0.31, 0.32) | translation | medium |
| polymer: SE 7.5 kV vs BSD composition (control) | (+0.49, -0.13) | (0.02, 0.04) | translation | high |
| polymer: FIRE stiffness -> BSD composition | (-2.90, +4.01) | (0.04, 0.05) | similarity | high |
| polymer: AFM topography -> FIRE topography | (+0.17, -0.03) | (0.03, 0.02) | translation | high |
| polymer: broad AFM -> broad BSD height | (-1.72, +0.45) | (0.32, 0.31) | translation | medium |
| wire: AFM 20 um -> SE 60 um | (+5.26, +18.69) | (0.06, 0.08) | similarity | medium |
| wire: EDS Nb 60 um -> SE 60 um | (-1.38, -0.68) | (0.07, 0.08) | similarity | high |
| wire: 'AFM 60 um' (as labelled) -> SE 60 um | (+5.44, +6.33) | (0.25, 0.20) | translation | low |

## Field of view

| Check | Best factor | NCC at best | NCC as stated | Mismatch |
|---|---|---|---|---|
| brass: AFM field of view | 1.10 (26.4 um) | 0.75 | 0.75 | no |
| polymer: FIRE field of view | 1.00 (22.0 um) | 0.57 | 0.57 | no |
| wire: AFM 'labelled 60 um' field of view | 0.33 (20.0 um) | 0.43 | 0.05 | yes |
| wire: AFM 20 um field of view | 1.00 (20.0 um) | 0.33 | 0.33 | no |

## AFM quality

| Sample | Channel | Height SD (nm) | Noise (nm) | SNR | Trust |
|---|---|---|---|---|---|
| brass | SEM_BSD_AFM/afm_height_trace_acquired.tif | 51.7 | 8.9 | 5.79 | high |
| brass | SEM_BSD_AFM/afm_height_trace_processed.tif | 37.8 | 8.5 | 4.45 | high |
| polymer | broad_area/SEM_BSD_AFM/afm_topography_trace.tif | 48.0 | 3.7 | 12.97 | high |
| polymer | fine_area/SEM_BSD_AFM/afm_topography_trace.tif | 19.3 | 11.5 | 1.69 | medium |
| polymer | fine_area/SEM_BSD_AFM/afm_topography_trace_processed.tif | 12.3 | 10.9 | 1.13 | low |
| polymer | fine_area/SEM_BSD_AFM/fire_topography_trace.tif | 24.3 | 4.2 | 5.77 | high |
| polymer | fine_area/SEM_BSD_AFM/fire_topography_trace_processed.tif | 18.8 | 3.5 | 5.44 | high |

## Errors and warnings

| Sample | Severity | Check | Target | Message |
|---|---|---|---|---|
| brass | error | EMPTY-ARRAY | SEM_BSD_AFM/composition_raw.tif | array is entirely NaN: unusable |
| brass | error | EMPTY-ARRAY | SEM_BSD_AFM/height_shape_from_shading_raw.tif | array is entirely NaN: unusable |
| brass | warn | ALIGN-OFFSET | brass: AFM height -> BSD height | stage coordinates are off by 12.5 um (-10.77, +6.30); use the registered offset (sigma 0.07 um, trust high) |
| brass | warn | ALIGN-OFFSET | brass: EDS counts -> BSD height | stage coordinates are off by 5.1 um (-4.59, -2.16); use the registered offset (sigma 0.32 um, trust medium) |
| brass | warn | ALIGN-SIMILARITY | brass: AFM height -> BSD height | translation is not enough: scale differs by -2.26% (sigma 0.55%) and rotation by -1.48 degrees (sigma 0.32); use the similarity transform |
| brass | warn | EDS-OVERLAP | EDS/eds_spectral_cube_counts.npy | peak at 1.010 keV is ambiguous between Zn La and Na Ka: needs a model fit or companion lines |
| brass | warn | EDS-OVERLAP | EDS/eds_spectral_cube_counts.npy | peak at 1.760 keV is ambiguous between Ta Ma and Si Ka: needs a model fit or companion lines |
| brass | warn | NO-CHECKSUMS | package | README references SHA256SUMS.txt, which is not shipped: integrity unverifiable |
| brass | warn | STARTER-PATHS | starter notebook | references data/Hackathon/, which is not in this package |
| brass | warn | STARTER-PATHS | starter notebook | references data/Polymer/, which is not in this package |
| brass | warn | UNITS-PERCENT | EDS/eds_Cu_element_map.tif | labelled '%' but the largest value is 7.69e-05: not a concentration, use relative values only |
| brass | warn | UNITS-PERCENT | EDS/eds_Cu_map_on_sem_grid.npy | labelled '%' but the largest value is 7.10e-05: not a concentration, use relative values only |
| brass | warn | UNITS-PERCENT | EDS/eds_Cu_map_on_sem_grid.tif | labelled '%' but the largest value is 7.10e-05: not a concentration, use relative values only |
| brass | warn | UNITS-PERCENT | EDS/eds_Zn_element_map.tif | labelled '%' but the largest value is 2.78e-05: not a concentration, use relative values only |
| brass | warn | UNITS-PERCENT | EDS/eds_Zn_map_on_sem_grid.npy | labelled '%' but the largest value is 2.77e-05: not a concentration, use relative values only |
| brass | warn | UNITS-PERCENT | EDS/eds_Zn_map_on_sem_grid.tif | labelled '%' but the largest value is 2.77e-05: not a concentration, use relative values only |
| polymer | error | AFM-NOISE | fine_area/SEM_BSD_AFM/afm_topography_trace_processed.tif | trace-retrace noise 10.9 nm against a height spread of 12.3 nm (SNR 1.13): untrusted height |
| polymer | warn | AFM-NOISE | fine_area/SEM_BSD_AFM/afm_topography_trace.tif | modest signal-to-noise ratio 1.69 |
| polymer | warn | ALIGN-DRIFT | polymer: SE 7.5 kV vs BSD composition (control) | channels assumed co-registered are offset by 0.51 um (+0.49, -0.13): stage drift between scans |
| polymer | warn | ALIGN-OFFSET | polymer: FIRE stiffness -> BSD composition | stage coordinates are off by 4.9 um (-2.90, +4.01); use the registered offset (sigma 0.05 um, trust high) |
| polymer | warn | ALIGN-OFFSET | polymer: broad AFM -> broad BSD height | stage coordinates are off by 1.8 um (-1.72, +0.45); use the registered offset (sigma 0.32 um, trust medium) |
| polymer | warn | ALIGN-SIMILARITY | polymer: FIRE stiffness -> BSD composition | translation is not enough: scale differs by -1.63% (sigma 0.45%) and rotation by +0.57 degrees (sigma 0.28); use the similarity transform |
| polymer | warn | EDS-MAP | polymer EDS map N | element map not supported by the spectrum (not detected; main line z = 0.0 after removing escape and pile-up peaks); do not interpret this map |
| polymer | warn | EDS-MAP | polymer EDS map Ne | element map not supported by the spectrum (uncertain; main line z = 4.2 after removing escape and pile-up peaks); do not interpret this map |
| polymer | warn | EDS-MAP | polymer EDS map Mg | element map not supported by the spectrum (not detected; main line z = 1.9 after removing escape and pile-up peaks); do not interpret this map |
| polymer | warn | EDS-MAP | polymer EDS map Al | element map not supported by the spectrum (not detected; main line z = 2.2 after removing escape and pile-up peaks); do not interpret this map |
| polymer | warn | EDS-MAP | polymer EDS map Sc | element map not supported by the spectrum (not detected; main line z = 0.5 after removing escape and pile-up peaks); do not interpret this map |
| polymer | warn | EDS-MAP | polymer EDS map Fe | element map not supported by the spectrum (not detected; main line z = 1.8 after removing escape and pile-up peaks); do not interpret this map |
| polymer | warn | EDS-MAP | polymer EDS map Co | element map not supported by the spectrum (not detected; main line z = 2.2 after removing escape and pile-up peaks); do not interpret this map |
| polymer | warn | EDS-MAP | polymer EDS map Ni | element map not supported by the spectrum (not detected; main line z = 2.5 after removing escape and pile-up peaks); do not interpret this map |
| polymer | warn | EDS-MAP | polymer EDS map Zn | element map not supported by the spectrum (not detected; main line z = 0.9 after removing escape and pile-up peaks); do not interpret this map |
| polymer | warn | EDS-MAP | polymer EDS map Rh | element map not supported by the spectrum (not detected; main line z = 1.3 after removing escape and pile-up peaks); do not interpret this map |
| polymer | warn | EDS-MAP | polymer EDS map Xe | element map not supported by the spectrum (not detected; main line z = 0.2 after removing escape and pile-up peaks); do not interpret this map |
| polymer | warn | EDS-OVERLAP | fine_area/EDS/eds_spectral_cube_counts.npy | peak at 1.730 keV is ambiguous between Ta Ma and Si Ka: needs a model fit or companion lines |
| polymer | warn | EDS-SUM-PEAK | fine_area/EDS/eds_spectral_cube_counts.npy | peak at 3.479 keV is a pile-up sum peak, not Sn La (missing companion lines: Sn Lb1) |
| polymer | warn | FIRE-UNCALIBRATED | broad_area/SEM_BSD_AFM/fire_adhesion_retrace.tif | deflection sensitivity stored as uncalibrated: FIRE stiffness and adhesion are ordinal (rank) values only; the stiffness sign was unreliable in the FIRE benchmark supplied with the data |
| polymer | warn | NO-CHECKSUMS | package | README references SHA256SUMS.txt, which is not shipped: integrity unverifiable |
| polymer | warn | NO-SPATIAL-CONTRAST | fine_area/EDS/element_map_Z07_N.tif | no spatial contrast (lag-1 autocorrelation 0.015): a spurious identification or a spatially uniform signal such as the substrate; carries no spatial information |
| polymer | warn | NO-SPATIAL-CONTRAST | fine_area/EDS/element_map_Z10_Ne.tif | no spatial contrast (lag-1 autocorrelation 0.002): a spurious identification or a spatially uniform signal such as the substrate; carries no spatial information |
| polymer | warn | NO-SPATIAL-CONTRAST | fine_area/EDS/element_map_Z12_Mg.tif | no spatial contrast (lag-1 autocorrelation 0.004): a spurious identification or a spatially uniform signal such as the substrate; carries no spatial information |
| polymer | warn | NO-SPATIAL-CONTRAST | fine_area/EDS/element_map_Z14_Si.tif | no spatial contrast (lag-1 autocorrelation 0.029): a spurious identification or a spatially uniform signal such as the substrate; carries no spatial information |
| polymer | warn | NO-SPATIAL-CONTRAST | fine_area/EDS/element_map_Z21_Sc.tif | no spatial contrast (lag-1 autocorrelation -0.015): a spurious identification or a spatially uniform signal such as the substrate; carries no spatial information |
| polymer | warn | NO-SPATIAL-CONTRAST | fine_area/EDS/element_map_Z26_Fe.tif | no spatial contrast (lag-1 autocorrelation -0.008): a spurious identification or a spatially uniform signal such as the substrate; carries no spatial information |
| polymer | warn | NO-SPATIAL-CONTRAST | fine_area/EDS/element_map_Z27_Co.tif | no spatial contrast (lag-1 autocorrelation 0.002): a spurious identification or a spatially uniform signal such as the substrate; carries no spatial information |
| polymer | warn | NO-SPATIAL-CONTRAST | fine_area/EDS/element_map_Z28_Ni.tif | no spatial contrast (lag-1 autocorrelation 0.007): a spurious identification or a spatially uniform signal such as the substrate; carries no spatial information |
| polymer | warn | NO-SPATIAL-CONTRAST | fine_area/EDS/element_map_Z30_Zn.tif | no spatial contrast (lag-1 autocorrelation -0.003): a spurious identification or a spatially uniform signal such as the substrate; carries no spatial information |
| polymer | warn | NO-SPATIAL-CONTRAST | fine_area/EDS/element_map_Z45_Rh.tif | no spatial contrast (lag-1 autocorrelation -0.007): a spurious identification or a spatially uniform signal such as the substrate; carries no spatial information |
| polymer | warn | NO-SPATIAL-CONTRAST | fine_area/EDS/element_map_Z54_Xe.tif | no spatial contrast (lag-1 autocorrelation 0.007): a spurious identification or a spatially uniform signal such as the substrate; carries no spatial information |
| polymer | warn | STARTER-PATHS | starter notebook | references data/Hackathon/, which is not in this package |
| polymer | warn | UNITS-PERCENT | fine_area/EDS/element_map_Z07_N.tif | labelled '%' but the largest value is 1.09e-06: not a concentration, use relative values only |
| polymer | warn | UNITS-PERCENT | fine_area/EDS/element_map_Z10_Ne.tif | labelled '%' but the largest value is 2.54e-07: not a concentration, use relative values only |
| polymer | warn | UNITS-PERCENT | fine_area/EDS/element_map_Z12_Mg.tif | labelled '%' but the largest value is 3.51e-07: not a concentration, use relative values only |
| polymer | warn | UNITS-PERCENT | fine_area/EDS/element_map_Z13_Al.tif | labelled '%' but the largest value is 5.58e-05: not a concentration, use relative values only |
| polymer | warn | UNITS-PERCENT | fine_area/EDS/element_map_Z14_Si.tif | labelled '%' but the largest value is 3.23e-07: not a concentration, use relative values only |
| polymer | warn | UNITS-PERCENT | fine_area/EDS/element_map_Z21_Sc.tif | labelled '%' but the largest value is 7.88e-07: not a concentration, use relative values only |
| polymer | warn | UNITS-PERCENT | fine_area/EDS/element_map_Z26_Fe.tif | labelled '%' but the largest value is 1.81e-06: not a concentration, use relative values only |
| polymer | warn | UNITS-PERCENT | fine_area/EDS/element_map_Z27_Co.tif | labelled '%' but the largest value is 2.00e-06: not a concentration, use relative values only |
| polymer | warn | UNITS-PERCENT | fine_area/EDS/element_map_Z28_Ni.tif | labelled '%' but the largest value is 1.89e-06: not a concentration, use relative values only |
| polymer | warn | UNITS-PERCENT | fine_area/EDS/element_map_Z30_Zn.tif | labelled '%' but the largest value is 1.77e-06: not a concentration, use relative values only |
| polymer | warn | UNITS-PERCENT | fine_area/EDS/element_map_Z45_Rh.tif | labelled '%' but the largest value is 1.84e-06: not a concentration, use relative values only |
| polymer | warn | UNITS-PERCENT | fine_area/EDS/element_map_Z54_Xe.tif | labelled '%' but the largest value is 2.68e-06: not a concentration, use relative values only |
| wire | error | ALIGN-OFFSET | wire: 'AFM 60 um' (as labelled) -> SE 60 um | stage coordinates are off by 8.3 um (+5.44, +6.33); use the registered offset (sigma 0.25 um, trust low) |
| wire | error | ALIGN-UNTRUSTED | wire: 'AFM 60 um' (as labelled) -> SE 60 um | alignment not trustworthy (best NCC 0.04): the channels may share no features, or the scan-size metadata may be wrong |
| wire | error | FOV-MISMATCH | AFM 'labelled 60 um' | scan-size metadata inconsistent with the content: the best field-of-view factor is 0.33 (20.0 um; NCC 0.43 against 0.05 at the stated size) |
| wire | warn | ALIGN-OFFSET | wire: AFM 20 um -> SE 60 um | stage coordinates are off by 19.4 um (+5.26, +18.69); use the registered offset (sigma 0.08 um, trust medium) |
| wire | warn | ALIGN-OFFSET | wire: EDS Nb 60 um -> SE 60 um | stage coordinates are off by 1.5 um (-1.38, -0.68); use the registered offset (sigma 0.08 um, trust high) |
| wire | warn | ALIGN-SIMILARITY | wire: AFM 20 um -> SE 60 um | translation is not enough: scale differs by -0.04% (sigma 0.32%) and rotation by +2.62 degrees (sigma 0.16); use the similarity transform |
| wire | warn | ALIGN-SIMILARITY | wire: EDS Nb 60 um -> SE 60 um | translation is not enough: scale differs by -0.57% (sigma 0.00%) and rotation by +0.26 degrees (sigma 0.12); use the similarity transform |
| wire | warn | EDS-MAP | wire EDS map Ta | element map not supported by the spectrum. The mapped 'Ta M-alpha' peak is the Si escape peak of Sn L-alpha (dedicated analysis). Generic test at 15 kV: residual counts at Ta L-alpha on the Cu K-alpha flank (z = 13.6), but the confirming Ta L-beta line is absent (z = 1.8); do not interpret this map |
| wire | warn | EDS-OVERLAP | Si maps | Si K-alpha (1.740 keV) overlaps Ta M-alpha (1.710 keV): 'Si' near a Ta barrier may be Ta |
| wire | warn | EMPTY-MAP | AFM_SEM_EDS/eds_C_700um_1000px.tif | element map is (nearly) empty |
| wire | warn | EMPTY-MAP | AFM_SEM_EDS/eds_N_700um_1000px.tif | element map is (nearly) empty |
| wire | warn | NO-CHECKSUMS | package | README references SHA256SUMS.txt, which is not shipped: integrity unverifiable |
| wire | warn | NO-SPATIAL-CONTRAST | AFM_SEM_EDS/eds_Ta_60um_1000px.tif | no spatial contrast (lag-1 autocorrelation 0.011): a spurious identification or a spatially uniform signal such as the substrate; carries no spatial information |
| wire | warn | STARTER-PATHS | starter notebook | references data/Hackathon/, which is not in this package |
| wire | warn | STARTER-PATHS | starter notebook | references data/Polymer/, which is not in this package |

Information-level checks are listed in results/checks.json.
