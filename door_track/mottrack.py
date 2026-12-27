"""mottrack: tracker modular SORT -> DeepSORT -> Enhanced SORT untuk ablation study.

Semua modul bisa dinyalakan/dimatikan lewat TrackerConfig sehingga perbedaan hasil
hanya berasal dari modul yang diuji. Tracker bekerja di atas detection cache
(deteksi + embedding Re-ID + matriks gerak kamera yang dihitung sekali).

Modul:
  M1 reid      : appearance Re-ID (cosine) + gating Mahalanobis
  M2 cascade   : matching cascade DeepSORT (prioritas track yang baru terlihat)
  M3 ema       : bank fitur EMA (bukan gallery 100 fitur)
  M4 nsa       : NSA Kalman (noise pengukuran diskalakan dengan 1 - confidence)
  M5 cmc       : camera motion compensation (ECC)
  M6 byte      : asosiasi kedua untuk deteksi low-score (ByteTrack)
  M7 gsi       : Gaussian-smoothed interpolation (post-processing offline)
  M8 oaf       : occlusion-aware appearance fusion (modul usulan): deteksi yang tertutup
                 orang lain di depannya mendapat bobot appearance lebih kecil dan fiturnya
                 tidak dipakai memperbarui memori appearance track
  M9 oan       : occlusion-adaptive Kalman noise (usulan): noise pengukuran diperbesar
                 untuk box yang tertutup, karena posisinya kurang akurat
  M10 oal      : occlusion-aware track lifetime (usulan): track yang hilang karena
                 tertutup orang di depannya disimpan lebih lama (max_age x occ_age_factor)
  M8+M9+M10 = DOOR (Depth-Ordered Occlusion Reasoning), training-free
"""
from __future__ import annotations

import configparser
import dataclasses
import os
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

CHI2_95_4DOF = 9.4877
INF = 1e6


# ----------------------------------------------------------------------------
# Konfigurasi
# ----------------------------------------------------------------------------
@dataclass
class TrackerConfig:
    reid: bool = False       # M1
    cascade: bool = False    # M2
    ema: bool = False        # M3
    nsa: bool = False        # M4
    cmc: bool = False        # M5
    byte: bool = False       # M6
    gsi: bool = False        # M7
    oaf: bool = False        # M8 (usulan)
    oan: bool = False        # M9 (usulan)
    oal: bool = False        # M10 (usulan)
    # hyperparameter (sama untuk semua varian kecuali disweep)
    det_thresh: float = 0.5      # deteksi "high"
    low_thresh: float = 0.1      # batas bawah deteksi "low" (M6)
    max_age: int = 30            # frame tanpa update sebelum track dihapus
    n_init: int = 3              # hit berturut-turut agar track terkonfirmasi
    lam: float = 0.98            # bobot appearance pada cost gabungan
    max_app_dist: float = 0.35   # cosine distance maksimum agar boleh dicocokkan
    max_iou_dist: float = 0.7    # 1 - IoU maksimum (IoU >= 0.3) tahap IoU
    byte_iou_dist: float = 0.5   # 1 - IoU maksimum tahap low-score
    gallery: int = 100           # ukuran gallery fitur bila EMA mati
    ema_alpha: float = 0.9
    gsi_max_gap: int = 20
    gsi_tau: float = 10.0
    occ_thresh: float = 0.3      # M8: porsi tertutup di atas ini -> fitur tidak dipercaya
    occ_gamma: float = 1.0       # M8: bobot appearance = lam * (1 - occ) ** gamma
    oaf_mode: str = 'memory'     # M8: 'memory' (lindungi memori fitur), 'memory+weight' (+ bobot appearance adaptif),
                                 #     'full' (+ gating appearance dilonggarkan; versi awal, terbukti merugikan di MOT17)
    occ_noise: float = 2.0       # M9: std pengukuran x (1 + occ_noise * occ)
    occ_age_factor: float = 3.0  # M10 (3.0 dipilih dari sweep paruh pertama MOT17): max_age untuk track yang hilang karena tertutup
    occ_track_thresh: float = 0.3  # M10: porsi track tertutup deteksi di depannya agar dianggap "tertutup"
    oal_min_hits: int = 0        # M10: OAL hanya untuk track dengan hits >= nilai ini (0 = semua track terkonfirmasi)
    occ_src: str = 'all'         # penutup: 'all' (semua deteksi, termasuk low-score; dipilih dari sweep paruh pertama run 4) atau 'high' (conf >= det_thresh)

    def replace(self, **kw):
        return dataclasses.replace(self, **kw)

    def modules(self):
        return '+'.join(k for k in ['reid', 'cascade', 'ema', 'nsa', 'cmc', 'byte', 'gsi', 'oaf', 'oan', 'oal'] if getattr(self, k)) or 'core'


# ----------------------------------------------------------------------------
# Utilitas bbox
# ----------------------------------------------------------------------------
def xyxy_to_xyah(b):
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2, b[1] + h / 2, w / max(h, 1e-6), h], dtype=float)


def xyah_to_tlwh(m):
    w = m[2] * m[3]
    return np.array([m[0] - w / 2, m[1] - m[3] / 2, w, m[3]])


def occlusion_ratio(boxes):
    """Porsi tiap bbox yang tertutup bbox lain yang berada DI DEPANNYA.

    Asumsi kamera standar: orang dengan tepi bawah (y2) lebih besar lebih dekat ke kamera,
    sehingga menutupi orang di belakangnya. Kembalikan array (N,) di [0, 1].
    """
    n = len(boxes)
    if n < 2:
        return np.zeros(n)
    x1 = np.maximum(boxes[:, None, 0], boxes[None, :, 0]); y1 = np.maximum(boxes[:, None, 1], boxes[None, :, 1])
    x2 = np.minimum(boxes[:, None, 2], boxes[None, :, 2]); y2 = np.minimum(boxes[:, None, 3], boxes[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    ratio = inter / (area[:, None] + 1e-9)
    in_front = boxes[None, :, 3] > boxes[:, None, 3]       # j di depan i
    ratio = np.where(in_front, ratio, 0.0)
    np.fill_diagonal(ratio, 0.0)
    return np.clip(ratio.max(axis=1), 0, 1)


def occluded_by(track_boxes, det_boxes):
    """Porsi tiap box track yang tertutup deteksi yang berada di depannya (M10)."""
    if len(track_boxes) == 0 or len(det_boxes) == 0:
        return np.zeros(len(track_boxes))
    a, b = track_boxes, det_boxes
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ratio = inter / (area[:, None] + 1e-9)
    ratio = np.where(b[None, :, 3] > a[:, None, 3], ratio, 0.0)
    return np.clip(ratio.max(axis=1), 0, 1)


def iou_xyxy(a, b):
    """IoU antara dua array bbox (N,4) dan (M,4) format x1y1x2y2."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


# ----------------------------------------------------------------------------
# Kalman filter (gaya DeepSORT, state x, y, a, h + kecepatan)
# ----------------------------------------------------------------------------
class KalmanXYAH:
    wp, wv = 1 / 20, 1 / 160

    def __init__(self):
        self.F = np.eye(8)
        for i in range(4):
            self.F[i, 4 + i] = 1.0
        self.H = np.eye(4, 8)

    def initiate(self, z):
        mean = np.r_[z, np.zeros(4)]
        h = z[3]
        std = [2 * self.wp * h, 2 * self.wp * h, 1e-2, 2 * self.wp * h,
               10 * self.wv * h, 10 * self.wv * h, 1e-5, 10 * self.wv * h]
        return mean, np.diag(np.square(std))

    def predict(self, mean, cov):
        h = mean[3]
        std = [self.wp * h, self.wp * h, 1e-2, self.wp * h, self.wv * h, self.wv * h, 1e-5, self.wv * h]
        Q = np.diag(np.square(std))
        return self.F @ mean, self.F @ cov @ self.F.T + Q

    def project(self, mean, cov, conf=None, noise_scale=1.0):
        h = mean[3]
        std = np.array([self.wp * h, self.wp * h, 1e-1, self.wp * h]) * noise_scale
        if conf is not None:           # NSA Kalman
            std = std * (1.0 - conf)
        R = np.diag(np.square(std))
        return self.H @ mean, self.H @ cov @ self.H.T + R

    def update(self, mean, cov, z, conf=None, noise_scale=1.0):
        pm, pc = self.project(mean, cov, conf, noise_scale)
        K = np.linalg.solve(pc, (cov @ self.H.T).T).T
        mean = mean + K @ (z - pm)
        cov = cov - K @ pc @ K.T
        return mean, cov

    def gating_distance(self, mean, cov, zs):
        pm, pc = self.project(mean, cov)
        L = np.linalg.cholesky(pc)
        d = (zs - pm).T
        y = np.linalg.solve(L, d)
        return np.sum(y * y, axis=0)


KF = KalmanXYAH()


def warp_track(mean, cov, W):
    """Terapkan transformasi kamera W (2x3) ke state Kalman (M5)."""
    A, t = W[:, :2], W[:, 2]
    s = float(np.sqrt(abs(np.linalg.det(A))))
    M = np.eye(8)
    M[0:2, 0:2] = A; M[3, 3] = s
    M[4:6, 4:6] = A; M[7, 7] = s
    mean = M @ mean
    mean[0:2] += t
    return mean, M @ cov @ M.T


# ----------------------------------------------------------------------------
# Track dan Tracker
# ----------------------------------------------------------------------------
class Track:
    TENTATIVE, CONFIRMED, DELETED = 0, 1, 2

    def __init__(self, tid, z, conf, feat, cfg: TrackerConfig):
        self.id = tid
        self.mean, self.cov = KF.initiate(z)
        self.conf = conf
        self.hits, self.tsu = 1, 0
        self.state = Track.TENTATIVE
        self.cfg = cfg
        self.ema_feat = None
        self.gallery = deque(maxlen=cfg.gallery)
        if feat is not None:
            self.add_feature(feat)

    def add_feature(self, f, occ=0.0):
        if self.cfg.ema:
            if self.ema_feat is None:
                self.ema_feat = f
            else:
                # M8: porsi fitur baru dikecilkan sebanding tingkat oklusi
                w_new = (1 - self.cfg.ema_alpha) * ((1.0 - occ) if self.cfg.oaf else 1.0)
                e = (1 - w_new) * self.ema_feat + w_new * f
                self.ema_feat = e / (np.linalg.norm(e) + 1e-12)
        else:
            self.gallery.append(f)

    def app_dist(self, feats):
        if self.cfg.ema:
            if self.ema_feat is None:
                return np.ones(len(feats))
            return 1.0 - feats @ self.ema_feat
        if not self.gallery:
            return np.ones(len(feats))
        G = np.stack(self.gallery)
        return (1.0 - feats @ G.T).min(axis=1)

    def predict(self):
        self.mean, self.cov = KF.predict(self.mean, self.cov)
        self.tsu += 1

    def update(self, z, conf, feat, occ=0.0):
        scale = 1.0 + self.cfg.occ_noise * occ if self.cfg.oan else 1.0
        self.mean, self.cov = KF.update(self.mean, self.cov, z, conf if self.cfg.nsa else None, scale)
        self.conf = conf
        self.hits += 1
        self.tsu = 0
        if feat is not None:
            self.add_feature(feat, occ)
        if self.state == Track.TENTATIVE and self.hits >= self.cfg.n_init:
            self.state = Track.CONFIRMED

    def mark_missed(self, occluded=False):
        use_oal = self.cfg.oal and occluded and self.hits >= self.cfg.oal_min_hits
        limit = self.cfg.max_age * (self.cfg.occ_age_factor if use_oal else 1.0)
        if self.state == Track.TENTATIVE or self.tsu > limit:
            self.state = Track.DELETED

    def xyxy(self):
        x, y, w, h = xyah_to_tlwh(self.mean)
        return np.array([x, y, x + w, y + h])


def _assign(cost, thresh):
    """Hungarian; kembalikan pasangan (r, c) dengan cost <= thresh."""
    if cost.size == 0:
        return []
    r, c = linear_sum_assignment(np.minimum(cost, INF))
    return [(i, j) for i, j in zip(r, c) if cost[i, j] <= thresh]


class ModularTracker:
    def __init__(self, cfg: TrackerConfig):
        self.cfg = cfg
        self.tracks: list[Track] = []
        self.next_id = 1

    # -- cost matrices -------------------------------------------------------
    def _combined_cost(self, tracks, Z, F, occ=None):
        """Cost appearance + motion (M1), digate Mahalanobis dan jarak appearance.

        Dengan M8, bobot appearance per deteksi = lam * (1 - occ) ** gamma, dan gating
        appearance tidak diterapkan pada deteksi yang tertutup berat (fiturnya tidak andal).
        """
        cfg = self.cfg
        lam = np.full(len(Z), cfg.lam)
        reliable = np.ones(len(Z), bool)
        if cfg.oaf and occ is not None and cfg.oaf_mode in ('memory+weight', 'full'):
            lam = cfg.lam * (1.0 - occ) ** cfg.occ_gamma
            if cfg.oaf_mode == 'full':
                reliable = occ <= cfg.occ_thresh
        C = np.full((len(tracks), len(Z)), INF)
        for i, t in enumerate(tracks):
            maha = KF.gating_distance(t.mean, t.cov, Z)
            app = t.app_dist(F)
            c = lam * app + (1 - lam) * (maha / CHI2_95_4DOF)
            c[(maha > CHI2_95_4DOF) | ((app > cfg.max_app_dist) & reliable)] = INF
            C[i] = c
        return C

    @staticmethod
    def _iou_cost(tracks, boxes):
        if not tracks or len(boxes) == 0:
            return np.zeros((len(tracks), len(boxes)))
        tb = np.stack([t.xyxy() for t in tracks])
        return 1.0 - iou_xyxy(tb, boxes)

    def _match(self, tracks, det_idx, cost_fn, thresh):
        """Cocokkan subset track dengan subset deteksi; kembalikan (matches, sisa track, sisa det)."""
        if not tracks or not det_idx:
            return [], list(tracks), list(det_idx)
        C = cost_fn(tracks, det_idx)
        pairs = _assign(C, thresh)
        mt = {i for i, _ in pairs}; md = {j for _, j in pairs}
        matches = [(tracks[i], det_idx[j]) for i, j in pairs]
        return (matches, [t for k, t in enumerate(tracks) if k not in mt],
                [d for k, d in enumerate(det_idx) if k not in md])

    # -- satu frame ----------------------------------------------------------
    def step(self, boxes, confs, feats=None, warp=None):
        """boxes (N,4) xyxy, confs (N,), feats (N,D) ter-normalisasi atau None, warp (2x3) atau None."""
        cfg = self.cfg
        for t in self.tracks:
            t.predict()
            if cfg.cmc and warp is not None:
                t.mean, t.cov = warp_track(t.mean, t.cov, warp)

        Z = np.array([xyxy_to_xyah(b) for b in boxes]).reshape(-1, 4)
        high = [i for i in range(len(boxes)) if confs[i] >= cfg.det_thresh]
        low = [i for i in range(len(boxes)) if cfg.low_thresh <= confs[i] < cfg.det_thresh] if cfg.byte else []
        use_reid = cfg.reid and feats is not None
        B = np.asarray(boxes, float).reshape(-1, 4)
        occluders = B if cfg.occ_src == 'all' else B[np.asarray(confs) >= cfg.det_thresh] if len(B) else B
        need_occ = (use_reid and cfg.oaf) or cfg.oan
        occ_all = occluded_by(B, occluders) if (need_occ and len(B)) else None
        occ = occ_all if (use_reid and cfg.oaf) else None

        matches = []
        confirmed = [t for t in self.tracks if t.state == Track.CONFIRMED]
        tentative = [t for t in self.tracks if t.state == Track.TENTATIVE]

        # Tahap 1: appearance + motion untuk track terkonfirmasi (M1, M2)
        if use_reid:
            cost_fn = lambda T, D: self._combined_cost(T, Z[D], feats[D], None if occ is None else occ[D])
            remaining = high
            if cfg.cascade:
                unmatched_conf = []
                pool = confirmed
                for level in range(1, cfg.max_age + 2):
                    if not remaining:
                        unmatched_conf += [t for t in pool if t.tsu >= level]
                        break
                    lvl = [t for t in pool if t.tsu == level]
                    m, um, remaining = self._match(lvl, remaining, cost_fn, 1.0)
                    matches += m; unmatched_conf += um
                    pool = [t for t in pool if t.tsu != level]
                unmatched_conf += [t for t in pool if t not in unmatched_conf]
            else:
                m, unmatched_conf, remaining = self._match(confirmed, remaining, cost_fn, 1.0)
                matches += m
            # kandidat tahap IoU: tentative + track terkonfirmasi yang baru hilang 1 frame (DeepSORT)
            iou_pool = tentative + [t for t in unmatched_conf if t.tsu == 1]
            lost = [t for t in unmatched_conf if t.tsu != 1]
        else:
            # SORT: semua track ikut tahap IoU
            remaining = high
            iou_pool = confirmed + tentative
            lost = []

        # Tahap 2: IoU antara deteksi high-score yang tersisa dan track kandidat
        m, um, remaining = self._match(iou_pool, remaining, lambda T, D: self._iou_cost(T, boxes[D]), cfg.max_iou_dist)
        matches += m

        # Tahap 3 (M6): track terkonfirmasi yang masih belum cocok vs deteksi low-score.
        # Sesuai ByteTrack: deteksi high-score selalu diasosiasikan lebih dulu, low-score hanya
        # dipakai untuk track yang tidak mendapat deteksi high-score.
        if cfg.byte and low:
            cand = [t for t in um if t.state == Track.CONFIRMED and t.tsu == 1]   # hanya track aktif, bukan lost
            m_low, _, _ = self._match(cand, low, lambda T, D: self._iou_cost(T, boxes[D]), cfg.byte_iou_dist)
            matches += m_low
            matched_low = {id(t) for t, _ in m_low}
            um = [t for t in um if id(t) not in matched_low]
        unmatched_tracks = um + lost

        for t, d in matches:
            is_high = confs[d] >= cfg.det_thresh
            trusted = occ is None or occ[d] <= cfg.occ_thresh     # M8: fitur tertutup tidak masuk memori
            t.update(Z[d], float(confs[d]), feats[d] if (use_reid and is_high and trusted) else None,
                     float(occ_all[d]) if occ_all is not None else 0.0)
        if cfg.oal and unmatched_tracks and len(boxes):
            tb = np.stack([t.xyxy() for t in unmatched_tracks])
            occl = occluded_by(tb, occluders) > cfg.occ_track_thresh
        else:
            occl = np.zeros(len(unmatched_tracks), bool)
        for t, o in zip(unmatched_tracks, occl):
            t.mark_missed(bool(o))
        for d in remaining:
            self.tracks.append(Track(self.next_id, Z[d], float(confs[d]), feats[d] if use_reid else None, cfg))
            self.next_id += 1
        self.tracks = [t for t in self.tracks if t.state != Track.DELETED]

        out = []
        for t in self.tracks:
            if t.state == Track.CONFIRMED and t.tsu == 0:
                x, y, w, h = xyah_to_tlwh(t.mean)
                out.append((t.id, x, y, w, h, t.conf))
        return out


def run_tracker(cfg: TrackerConfig, frames, det_by_frame, feat_by_frame=None, warp_by_frame=None):
    """Jalankan tracker pada daftar frame (indeks evaluasi 1..L).

    det_by_frame[k] -> array (n,5) [x1,y1,x2,y2,conf] untuk frame evaluasi k
    feat_by_frame[k] -> array (n,D) atau None
    warp_by_frame[k] -> 2x3 dari frame evaluasi k-1 ke k, atau None
    Kembalikan array baris MOT: frame, id, x, y, w, h, conf.
    """
    trk = ModularTracker(cfg)
    rows = []
    empty = np.zeros((0, 5))
    for k in frames:
        d = det_by_frame.get(k, empty)
        f = feat_by_frame.get(k) if (feat_by_frame is not None and cfg.reid) else None
        w = warp_by_frame.get(k) if (warp_by_frame is not None and cfg.cmc) else None
        for tid, x, y, ww, hh, c in trk.step(d[:, :4], d[:, 4], f, w):
            rows.append((k, tid, x, y, ww, hh, c))
    res = np.array(rows, dtype=float).reshape(-1, 7)
    if cfg.gsi and len(res):
        res = gsi_interpolate(res, cfg.gsi_max_gap, cfg.gsi_tau)
    return res


# ----------------------------------------------------------------------------
# M7: Gaussian-smoothed interpolation (StrongSORT)
# ----------------------------------------------------------------------------
def linear_interpolate(res, max_gap=20):
    out = [res]
    for tid in np.unique(res[:, 1]):
        tr = res[res[:, 1] == tid]
        tr = tr[np.argsort(tr[:, 0])]
        for a, b in zip(tr[:-1], tr[1:]):
            gap = int(b[0] - a[0])
            if 1 < gap <= max_gap:
                for s in range(1, gap):
                    r = a + (b - a) * (s / gap)
                    r[1] = tid
                    out.append(r[None])
    res = np.concatenate(out)
    return res[np.lexsort((res[:, 1], res[:, 0]))]


def gaussian_smooth(res, tau=10.0):
    from sklearn.gaussian_process import GaussianProcessRegressor as GPR
    from sklearn.gaussian_process.kernels import RBF
    out = []
    for tid in np.unique(res[:, 1]):
        tr = res[res[:, 1] == tid]
        tr = tr[np.argsort(tr[:, 0])].copy()
        n = len(tr)
        if n < 3:
            out.append(tr); continue
        ls = float(np.clip(tau * np.log(tau ** 3 / n), tau ** -1, tau ** 2))
        t = tr[:, 0:1]
        for c in range(2, 6):
            gpr = GPR(RBF(ls, 'fixed'))
            gpr.fit(t, tr[:, c])
            tr[:, c] = gpr.predict(t)
        out.append(tr)
    res = np.concatenate(out)
    return res[np.lexsort((res[:, 1], res[:, 0]))]


def gsi_interpolate(res, max_gap=20, tau=10.0):
    return gaussian_smooth(linear_interpolate(res, max_gap), tau)


# ----------------------------------------------------------------------------
# M5: camera motion (ECC), dihitung sekali per sekuens
# ----------------------------------------------------------------------------
def ecc_warp(prev_gray, cur_gray, scale=0.25, iters=100, eps=1e-5):
    """Warp 2x3 yang memetakan koordinat frame sebelumnya ke frame sekarang."""
    import cv2
    p = cv2.resize(prev_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    c = cv2.resize(cur_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    W = np.eye(2, 3, dtype=np.float32)
    try:
        _, W = cv2.findTransformECC(p, c, W, cv2.MOTION_EUCLIDEAN,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, eps), None, 1)
    except cv2.error:
        W = np.eye(2, 3, dtype=np.float32)
    W = W.astype(float)
    W[:, 2] /= scale
    return W


def compose_warps(warps):
    """Gabungkan beberapa warp berurutan (untuk frame skipping)."""
    H = np.eye(3)
    for W in warps:
        H = np.vstack([W, [0, 0, 1]]) @ H
    return H[:2]


# ----------------------------------------------------------------------------
# Data MOTChallenge dan split evaluasi
# ----------------------------------------------------------------------------
def read_seqinfo(seq_dir):
    cp = configparser.ConfigParser()
    cp.read(os.path.join(seq_dir, 'seqinfo.ini'))
    s = cp['Sequence']
    return dict(name=s['name'], length=int(s['seqLength']), fps=float(s.get('frameRate', 30)),
                width=int(s['imWidth']), height=int(s['imHeight']),
                img_dir=os.path.join(seq_dir, s.get('imDir', 'img1')), ext=s.get('imExt', '.jpg'), dir=seq_dir)


def load_gt(seq_dir):
    p = os.path.join(seq_dir, 'gt', 'gt.txt')
    return np.loadtxt(p, delimiter=',', ndmin=2) if os.path.exists(p) else np.zeros((0, 9))


def frames_half(info, part):
    """Protokol half-split ByteTrack/StrongSORT: 'first' untuk tuning, 'second' untuk validasi."""
    n = info['length']; h = n // 2
    return list(range(1, h + 1)) if part == 'first' else list(range(h + 1, n + 1))


def write_split(root, split, seqs, frame_sel):
    """Tulis GT ter-renumber untuk TrackEval.

    seqs: list info dict (dengan 'gt'), frame_sel(info) -> list frame asli terurut.
    Kembalikan dict seq -> list frame asli (indeks evaluasi k = posisi+1).
    """
    gt_root = os.path.join(root, 'gt', split)
    mapping = {}
    for info in seqs:
        frames = frame_sel(info)
        mapping[info['name']] = frames
        remap = {f: k + 1 for k, f in enumerate(frames)}
        d = os.path.join(gt_root, info['name'], 'gt'); os.makedirs(d, exist_ok=True)
        gt = info['gt']
        keep = np.isin(gt[:, 0].astype(int), frames)
        g = gt[keep].copy()
        g[:, 0] = [remap[int(f)] for f in g[:, 0]]
        np.savetxt(os.path.join(d, 'gt.txt'), g, fmt='%d,%d,%.2f,%.2f,%.2f,%.2f,%d,%d,%.5f')
        with open(os.path.join(gt_root, info['name'], 'seqinfo.ini'), 'w') as fh:
            fh.write(f"[Sequence]\nname={info['name']}\nimDir=img1\nframeRate={info['fps']}\n"
                     f"seqLength={len(frames)}\nimWidth={info['width']}\nimHeight={info['height']}\nimExt={info['ext']}\n")
    return mapping


def save_mot(res, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as fh:
        for r in res:
            fh.write(f'{int(r[0])},{int(r[1])},{r[2]:.2f},{r[3]:.2f},{r[4]:.2f},{r[5]:.2f},{r[6]:.3f},-1,-1,-1\n')


def trackeval_eval(root, split, trackers, seq_lengths, benchmark='MOT17'):
    """Evaluasi dengan TrackEval resmi. Kembalikan DataFrame (tracker, seq, metrik)."""
    import pandas as pd
    import trackeval
    ev_cfg = trackeval.Evaluator.get_default_eval_config()
    ev_cfg.update(dict(USE_PARALLEL=False, PRINT_RESULTS=False, PRINT_CONFIG=False, TIME_PROGRESS=False,
                       OUTPUT_SUMMARY=False, OUTPUT_DETAILED=False, PLOT_CURVES=False, PRINT_ONLY_COMBINED=True))
    ds_cfg = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    ds_cfg.update(dict(GT_FOLDER=os.path.join(root, 'gt', split), TRACKERS_FOLDER=os.path.join(root, 'trackers', split),
                       SKIP_SPLIT_FOL=True, SEQ_INFO=dict(seq_lengths), TRACKERS_TO_EVAL=list(trackers),
                       BENCHMARK=benchmark, SPLIT_TO_EVAL='train', TRACKER_SUB_FOLDER='data', PRINT_CONFIG=False))
    evaluator = trackeval.Evaluator(ev_cfg)
    dataset = trackeval.datasets.MotChallenge2DBox(ds_cfg)
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(dict(PRINT_CONFIG=False)),
               trackeval.metrics.Identity(dict(PRINT_CONFIG=False))]
    out, _ = evaluator.evaluate([dataset], metrics)
    rows = []
    for trk, seqres in out['MotChallenge2DBox'].items():
        for seq, r in seqres.items():
            p = r['pedestrian']
            rows.append(dict(tracker=trk, seq=seq,
                             HOTA=100 * p['HOTA']['HOTA'].mean(), DetA=100 * p['HOTA']['DetA'].mean(),
                             AssA=100 * p['HOTA']['AssA'].mean(), MOTA=100 * p['CLEAR']['MOTA'],
                             IDF1=100 * p['Identity']['IDF1'], IDSW=int(p['CLEAR']['IDSW']),
                             Frag=int(p['CLEAR']['Frag']), FP=int(p['CLEAR']['CLR_FP']), FN=int(p['CLEAR']['CLR_FN'])))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Analisis kondisi sulit berbasis anotasi GT (oklusi, objek kecil)
# ----------------------------------------------------------------------------
VIS_BINS = [(0.0, 0.4, 'berat (<0.4)'), (0.4, 0.8, 'sebagian (0.4-0.8)'), (0.8, 1.01, 'bebas (>0.8)')]


def condition_recall(gt, res, iou_thr=0.5, small_h=50):
    """Recall per level visibility dan objek kecil, plus ID switch yang terjadi pada GT terhalang.

    gt: baris MOT GT (frame,id,x,y,w,h,flag,cls,vis) sudah ter-renumber; res: hasil tracker.
    """
    g = gt[(gt[:, 6] == 1) & (gt[:, 7] == 1)]
    hit = np.zeros(len(g), bool)
    pred_id = np.full(len(g), -1)
    for f in np.unique(g[:, 0]):
        gi = np.where(g[:, 0] == f)[0]
        r = res[res[:, 0] == f]
        if len(r) == 0:
            continue
        gb = g[gi, 2:6].copy(); gb[:, 2:] += gb[:, :2]
        rb = r[:, 2:6].copy(); rb[:, 2:] += rb[:, :2]
        iou = iou_xyxy(gb, rb)
        rr, cc = linear_sum_assignment(-iou)
        for a, b in zip(rr, cc):
            if iou[a, b] >= iou_thr:
                hit[gi[a]] = True; pred_id[gi[a]] = r[b, 1]
    # ID switch per objek GT: id prediksi berubah dari kemunculan terakhir yang tertangkap
    idsw = np.zeros(len(g), bool)
    order = np.lexsort((g[:, 0], g[:, 1]))
    last = {}
    for i in order:
        if not hit[i]:
            continue
        gid = g[i, 1]
        if gid in last and last[gid] != pred_id[i]:
            idsw[i] = True
        last[gid] = pred_id[i]
    out = {}
    for lo, hi, name in VIS_BINS:
        m = (g[:, 8] >= lo) & (g[:, 8] < hi)
        out[f'recall vis {name}'] = 100 * hit[m].mean() if m.any() else np.nan
        out[f'IDSW vis {name}'] = int(idsw[m].sum())
    m = g[:, 5] < small_h
    out[f'recall kecil (<{small_h}px)'] = 100 * hit[m].mean() if m.any() else np.nan
    out[f'IDSW kecil (<{small_h}px)'] = int(idsw[m].sum())
    return out


# ----------------------------------------------------------------------------
# Kondisi sintetis
# ----------------------------------------------------------------------------
def drop_detections(det_by_frame, feat_by_frame, rate, seed):
    """Oklusi sintetis: buang acak `rate` porsi deteksi tiap frame."""
    if rate <= 0:
        return det_by_frame, feat_by_frame
    rng = np.random.default_rng(seed)
    d2, f2 = {}, {} if feat_by_frame is not None else None
    for k, d in det_by_frame.items():
        keep = rng.random(len(d)) >= rate
        d2[k] = d[keep]
        if feat_by_frame is not None and k in feat_by_frame:
            f2[k] = feat_by_frame[k][keep]
    return d2, f2


def paired_tests(a, b):
    """Uji berpasangan per sekuens untuk selisih (b - a): interval t 95% dan Wilcoxon signed-rank.
    Dengan sedikit sekuens, interval bootstrap persentil cenderung terlalu sempit; laporkan keduanya."""
    from scipy import stats
    d = np.asarray(b, float) - np.asarray(a, float)
    n = len(d)
    out = dict(t_low=np.nan, t_high=np.nan, t_p=np.nan, wilcoxon_p=np.nan, n_seq=n)
    if n < 2:
        return out
    se = d.std(ddof=1) / np.sqrt(n)
    if se > 0:
        h = stats.t.ppf(0.975, n - 1) * se
        out.update(t_low=d.mean() - h, t_high=d.mean() + h, t_p=float(stats.ttest_1samp(d, 0.0).pvalue))
    if np.any(d != 0):
        try:
            out['wilcoxon_p'] = float(stats.wilcoxon(d).pvalue)
        except ValueError:
            pass
    return out


def paired_bootstrap(a, b, n=1000, seed=0):
    """CI 95% selisih rata-rata (b - a) per sekuens, resample sekuens."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    d = b - a
    idx = rng.integers(0, len(d), size=(n, len(d)))
    bs = d[idx].mean(axis=1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
