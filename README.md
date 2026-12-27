# DOOR-Track

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25675356.svg)](https://doi.org/10.5281/zenodo.25675356)

**Training-Free Depth-Ordered Occlusion Reasoning for Robust Multi-Person Tracking with YOLO26**

DOOR-Track extends a StrongSORT-like tracking-by-detection pipeline with two training-free,
parameter-free components that use the *depth order* of person boxes (the box whose bottom
edge is lower in the image is assumed to be in front):

- **OAN (M9), occlusion-adaptive measurement noise**: the Kalman measurement noise of a detection
  is scaled by `(1 + γn·o)(1 − s)`, where `o` is the fraction of the box covered by boxes in front of it
  and `s` the detection score, so truncated boxes move the state less.
- **OAL (M10), occlusion-aware track lifetime**: a lost track is kept `β` times longer only when its
  predicted box is occluded (`o > τocc`) by someone in front.

The repository also contains a controlled ablation of ten tracker modules (SORT → DeepSORT →
StrongSORT-like → DOOR-Track) with per-sequence paired t and Wilcoxon tests, stress tests and
external baselines.

## Main results (MOT17 half-split validation, YOLO26x COCO-pretrained, TrackEval)

| Tracker | HOTA | AssA | IDF1 | IDSW | FPS (e2e, T4) |
|---|---:|---:|---:|---:|---:|
| SORT | 46.11 | 54.14 | 53.02 | 222 | 16.5 |
| DeepSORT | 46.80 | 55.35 | 54.33 | 160 | 9.7 |
| ByteTrack-style | 49.59 | 58.39 | 57.04 | 209 | 16.4 |
| OC-SORT (official code) | 46.46 | 55.68 | 54.09 | 175 | 16.0 |
| StrongSORT-like (A8) | 52.10 | 61.65 | 60.07 | 121 | 3.9 |
| **DOOR-Track** | **52.73** | **62.96** | **61.28** | 124 | 3.9 |

- DOOR-Track vs StrongSORT-like, per sequence (7 sequences): HOTA +0.38, 95% t interval [−0.15, 0.91],
  p = 0.13; IDF1 +0.89 [−0.14, 1.92], p = 0.08. Positive in 5/7 (HOTA) and 6/7 (IDF1) sequences, **not
  statistically significant**.
- DOOR-Track vs ByteTrack-style and OC-SORT: significant (HOTA p = 0.008 and 0.005, Wilcoxon p = 0.016).
- Better than StrongSORT-like on 5 of 7 detectors; ties on MOT20 (24.32 vs 24.36 HOTA).
- ECC camera motion compensation costs about 158 ms per frame (CPU) and dominates end-to-end time; without it
  DOOR-Track runs at 9.8 FPS with 52.49 HOTA.
- Putting the same occlusion cue into appearance matching (M8) hurts (down to −3.46 HOTA).

Absolute numbers are lower than leaderboard results because no detector is fine-tuned on MOT data.
ByteTrack-style is a re-implementation inside the modular tracker (SORT + ByteTrack two-stage association,
high-score detections first); OC-SORT uses the authors' official code with default MOT17 parameters.
`results/per_sequence_results.csv` contains every TrackEval result per sequence, so all statistics can be
recomputed.

### Changelog

- **Dec 2026, run 7:** fixed the order of the low-score association stage (M6). Earlier versions matched
  low-score detections before the last high-score IoU stage; now high-score detections are always associated
  first and low-score detections only with still-unmatched active tracks, as in ByteTrack. Added paired t and
  Wilcoxon tests, per-sequence result export and ECC timing in end-to-end FPS. All results in this repository
  come from the corrected code.

## Repository layout

```
door_track/
  mottrack.py        modular tracker (M1-M10), DOOR components, GSI, TrackEval wrapper, paired tests
  extbaselines.py    adapter for the official OC-SORT implementation
notebooks/
  door_track_kaggle.ipynb   end-to-end experiment notebook (Kaggle, GPU T4)
results/
  tables/   CSV tables of all experiment groups (A-F)
  latex/    the same tables as LaTeX
  figures/  ablation and speed-accuracy plots
  videos/   MOT17-11 tracking examples (A0 SORT, A2 DeepSORT, A10 DOOR-Track)
  setup.json  detector, Re-ID model and tracker defaults of the final run
  per_sequence_results.csv  TrackEval metrics per sequence for every configuration
```

Experiment groups: **A** incremental ablation, **B** leave-one-out and design variants,
**C** hyper-parameter sensitivity (tuning half), **D** seven detectors, **E** hard conditions
(camera motion, occlusion level, small objects, detection dropout, frame skipping, MOT20),
**F** external baselines (ByteTrack-style, OC-SORT).

## Reproducing

1. Create a Kaggle notebook from `notebooks/door_track_kaggle.ipynb`
   (Settings → Accelerator: GPU T4; Internet: On).
2. Add the MOT17 training set (e.g. an SDP variant) and, optionally, MOT20 as Kaggle inputs. The notebook
   finds sequences under `/kaggle/input` automatically.
3. Run all. Detections, Re-ID embeddings and camera-motion warps are cached once per sequence, and every
   tracker variant runs on the same cache. All tables are written to `/kaggle/working/results`.

The notebook writes `mottrack.py` and `extbaselines.py` itself; the copies in `door_track/` are for reading
and reuse. Final configuration: `occ_src='all'`, `γn=2`, `τocc=0.3`, `β=3`, `τhigh=0.5`, `τlow=0.1`,
`max_age=30`, `λ=0.98`.

## Acknowledgements of third-party code

TrackEval, YOLOv7, Ultralytics YOLO, OSNet (deep-person-reid) and OC-SORT are used under their own
licences and are downloaded at run time; they are not redistributed here.

## License

Code in this repository is released under the MIT License (see `LICENSE`). Result tables, figures and videos may be reused with citation of the paper.

## Citation

Paper under review. Authors: Benny Sukma Negara and Ferda Ernawan.

Software archive: Negara, B. S., & Ernawan, F. (2026). *DOOR-Track* [Software]. Zenodo. https://doi.org/10.5281/zenodo.25675356 (see also `CITATION.cff`).
