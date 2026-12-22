# DOOR-Track

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25521721.svg)](https://doi.org/10.5281/zenodo.25521721)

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
StrongSORT-like → DOOR-Track) with paired bootstrap confidence intervals, stress tests and
external baselines.

## Main results (MOT17 half-split validation, YOLO26x COCO-pretrained, TrackEval)

| Tracker | HOTA | AssA | IDF1 | IDSW | FPS (e2e, T4) |
|---|---:|---:|---:|---:|---:|
| SORT | 46.11 | 54.14 | 53.02 | 222 | 16.5 |
| DeepSORT | 46.80 | 55.35 | 54.33 | 160 | 9.7 |
| ByteTrack-style | 49.63 | 58.05 | 57.34 | 226 | 16.4 |
| OC-SORT (official code) | 46.46 | 55.68 | 54.09 | 175 | 16.0 |
| StrongSORT-like (A8) | 52.14 | 61.71 | 59.96 | 119 | 9.8 |
| **DOOR-Track** | **52.79** | **63.13** | **61.45** | 125 | 9.7 |

- DOOR-Track vs StrongSORT-like (paired bootstrap over sequences, 95% CI): IDF1 +1.26 [0.02, 2.41]
  (significant), HOTA +0.36 [−0.31, 0.92] (not significant).
- Better than StrongSORT-like on 5 of 7 detectors (YOLO26n/s/m/x, YOLO11x, YOLOv7, YOLOv7-E6E).
- MOT20 (dense crowds, no re-tuning): DOOR-Track 24.40 HOTA ≈ StrongSORT-like 24.39; ByteTrack-style
  is best here (26.65).
- Putting the same occlusion cue into appearance matching (M8) hurts (down to −3.55 HOTA).

Absolute numbers are lower than leaderboard results because no detector is fine-tuned on MOT data.
ByteTrack-style is a re-implementation inside the modular tracker (SORT + low-score association);
OC-SORT uses the authors' official code with default MOT17 parameters.

## Repository layout

```
door_track/
  mottrack.py        modular tracker (M1-M10), DOOR components, GSI, TrackEval wrapper, bootstrap
  extbaselines.py    adapter for the official OC-SORT implementation
notebooks/
  door_track_kaggle.ipynb   end-to-end experiment notebook (Kaggle, GPU T4)
results/
  tables/   CSV tables of all experiment groups (A-F)
  latex/    the same tables as LaTeX
  figures/  ablation and speed-accuracy plots
  videos/   MOT17-11 tracking examples (A0 SORT, A2 DeepSORT, A10 DOOR-Track)
  setup.json  detector, Re-ID model and tracker defaults of the final run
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

Software archive: Negara, B. S., & Ernawan, F. (2026). *DOOR-Track* [Software]. Zenodo. https://doi.org/10.5281/zenodo.25521721 (see also `CITATION.cff`).
