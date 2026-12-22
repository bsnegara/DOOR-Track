"""Adapter for the official OC-SORT implementation (noahcao/OC_SORT).

Only the tracker core is used; detections come from the same cached
YOLO detections as every other tracker in this study, so the comparison
isolates the association logic.
"""
import sys
import numpy as np


def _import_ocsort(oc_root):
    if oc_root not in sys.path:
        sys.path.insert(0, oc_root)
    from trackers.ocsort_tracker.ocsort import OCSort
    return OCSort


def run_ocsort(oc_root, frames, det_by_frame, img_hw, det_thresh=0.5,
               max_age=30, min_hits=3, iou_threshold=0.3, delta_t=3,
               inertia=0.2):
    """Run official OC-SORT on one sequence.

    frames       : iterable of frame indices (1-based, MOT convention)
    det_by_frame : dict frame -> array (N, 5) [x1, y1, x2, y2, score]
    img_hw       : (height, width) of the sequence
    Returns a list of rows (frame, id, x, y, w, h, conf) in MOT format.
    """
    OCSort = _import_ocsort(oc_root)
    trk = OCSort(det_thresh=det_thresh, max_age=max_age, min_hits=min_hits,
                 iou_threshold=iou_threshold, delta_t=delta_t,
                 asso_func='iou', inertia=inertia, use_byte=False)
    img_hw = (int(img_hw[0]), int(img_hw[1]))
    rows = []
    for k in frames:
        d = det_by_frame.get(k)
        if d is None or len(d) == 0:
            d = np.empty((0, 5), dtype=np.float64)
        d = np.asarray(d, dtype=np.float64)[:, :5]
        out = trk.update(d.copy(), img_hw, img_hw)  # scale = 1
        if out is None or len(out) == 0:
            continue
        for x1, y1, x2, y2, tid in np.asarray(out)[:, :5]:
            rows.append((k, int(tid), float(x1), float(y1),
                         float(x2 - x1), float(y2 - y1), 1.0))
    return rows
