"""
LSTM_gen_gui.py
===============
Guided trajectory reconstruction GUI (PyQt6 + LSTM VAE).

Audit-driven GUI rewrite of LSTM_gen.py.  Reuses the working ideas from
trajectory_player.py:
  * entry areas from terminal-point clustering  ->  route = (start E_i -> end E_j)
  * intersection region + branch zone overlay (same look as the player)
  * optional BEV background + occupancy projection (mvp-config.json, optional)
  * same JSON formats, same smoothing / arc-length resampling helpers

Audit fixes applied to the original LSTM_gen.py:
  [A1] ResidualDataset(samples, samples, templates): the first parameter was
       dead.  The dataset now takes (members, templates) explicitly.
  [A2] torch.load(..., weights_only=False) so checkpoints load on torch>=2.6.
  [A3] Autoregressive teacher-forced decoder (was: one constant vector repeated
       at every timestep).  Generation can now be conditioned on a user prefix.
  [A4] Spatial anchoring: generated trajectories are pinned to the start entry,
       to an exemplar start, or to a point clicked on the map.
  [A5] Per-feature mean/std standardization (was one global scalar for 4 feats).
  [A6] Exemplar conditioning: z ~ N(mu, sigma) of a selected real trajectory,
       scaled by temperature, instead of only z ~ N(0, I).
  [A7] Epoch loss is the batch mean (was the batch sum).
  [A8] Graceful degradation: missing config/BEV, empty routes, unknown
       exemplars no longer crash.
  [A9] Training runs in a QThread so the UI stays responsive.

Usage:
    python LSTM_gen_gui.py
    python LSTM_gen_gui.py --data path/to/trajectories.json

Workflow:
    1. Load + discover routes (entries from terminal clustering, like the player)
    2. Train VAE (progress bar, mean epoch loss)
    3. Pick a route, optionally an exemplar trajectory, prefix length k,
       anchor (start entry / click on map / exemplar start), temperature,
       number of samples  ->  Generate / Re-roll
    4. Play the primary sample, export trajectories as JSON (FORMAT 1,
       directly readable by trajectory_player.load_trajectories),
       save/load the model checkpoint.
"""
from __future__ import annotations

import argparse, json, os, sys, traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import math

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.figure import Figure
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

from scipy.signal import savgol_filter
from sklearn.cluster import KMeans

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pickle

try:
    import cv2
except Exception:
    cv2 = None

try:
    from PyQt6 import QtCore, QtWidgets
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
except Exception:
    print("PyQt6 is required:  pip install PyQt6 matplotlib")
    raise

# ==========================================================
# CONFIG (SEQ_LEN fixed; hidden/latent are GUI-tunable)
# ==========================================================
SEQ_LEN = 40
LATENT_DIM = 32
HIDDEN_DIM = 512
EMB_DIM = 16
BATCH_SIZE = 32
LR = 4e-4
EPOCHS = 150
BETA = 0.01
K_ENTRIES_DEFAULT = 5
ENTRY_MATCH_RADIUS = 4.0
TRAJ_GRID = 0.25
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ==========================================================
# Optional mvp-config.json (same as the player) + BEV/projection
# ==========================================================
CFG = {}
try:
    with open("mvp-config.json") as f:
        CFG = json.load(f)
except Exception:
    CFG = {}

_paths = CFG.get("paths", {}) if isinstance(CFG, dict) else {}
_extra = CFG.get("extra_paths", {}) if isinstance(CFG, dict) else {}
DATA_ROOT = Path(_paths.get("dataset_root", "."))
DEFAULT_DATA_PATH = (str(DATA_ROOT / _paths["save_path"])
                     if _paths.get("save_path")
                     else "./JSON-data/2026_02_27_final.json")
OCCUPANCY_PROJECTION = (str(DATA_ROOT / _extra["occupancy_projection"])
                        if _extra.get("occupancy_projection") else None)
BEV_FOLDER = (str(DATA_ROOT / _extra["mask_folder"])
              if _extra.get("mask_folder") else None)

bev_lookup: Dict[int, str] = {}
if BEV_FOLDER and os.path.isdir(BEV_FOLDER):
    for f in os.listdir(BEV_FOLDER):
        if f.lower().endswith(".jpg"):
            try:
                bev_lookup[int(Path(f).stem)] = f
            except ValueError:
                pass
elif BEV_FOLDER:
    print(f"[WARN] BEV folder not found: {BEV_FOLDER}")

P_OCC = None
P_OCC_ERROR = None

def _extract_matrix(obj):
    """Pull a (4,4) or (3,4) projection matrix out of common file layouts."""
    def as_mat(x):
        try:
            a = np.asarray(x, dtype=np.float64)
        except Exception:
            return None
        return a if a.shape in ((4, 4), (3, 4)) else None

    m = as_mat(obj)
    if m is not None:
        return m
    if isinstance(obj, dict):
        for key in ("P", "proj", "projection", "matrix", "T", "M",
                    "P_occ", "occupancy"):
            if key in obj:
                m = as_mat(obj[key])
                if m is not None:
                    return m
        for v in obj.values():            # one level deeper
            m = _extract_matrix(v)
            if m is not None:
                return m
    return None

def get_projection():
    """Load the occupancy projection once; report exactly why it failed."""
    global P_OCC, P_OCC_ERROR
    if P_OCC is not None or P_OCC_ERROR is not None:
        return P_OCC
    if not OCCUPANCY_PROJECTION:
        P_OCC_ERROR = ("no path configured - mvp-config.json missing or "
                       "extra_paths.occupancy_projection absent")
        print(f"[BEV] projection: {P_OCC_ERROR}")
        return None
    print(f"[BEV] trying occupancy projection: {OCCUPANCY_PROJECTION}")
    try:
        if OCCUPANCY_PROJECTION.lower().endswith((".npy", ".npz")):
            with np.load(OCCUPANCY_PROJECTION, allow_pickle=True) as z:
                obj = z[z.files[0]] if z.files else z
        elif OCCUPANCY_PROJECTION.lower().endswith(".json"):
            with open(OCCUPANCY_PROJECTION) as f:
                obj = json.load(f)
        else:
            with open(OCCUPANCY_PROJECTION, "rb") as f:
                obj = pickle.load(f)
        P = _extract_matrix(obj)
        if P is None:
            P_OCC_ERROR = f"no 4x4/3x4 matrix found inside {OCCUPANCY_PROJECTION}"
            print(f"[BEV] projection: {P_OCC_ERROR}")
        else:
            P_OCC = P
            print(f"[BEV] projection loaded: shape {P.shape}")
    except Exception as e:
        P_OCC_ERROR = f"{type(e).__name__}: {e}"
        print(f"[BEV] projection load FAILED: {P_OCC_ERROR}")
    return P_OCC

def set_projection_path(path):
    """GUI override for the config-derived path."""
    global OCCUPANCY_PROJECTION, P_OCC, P_OCC_ERROR
    OCCUPANCY_PROJECTION = path
    P_OCC = None
    P_OCC_ERROR = None


def world_to_occupancy(wx, wy):
    P = get_projection()
    if P is None:
        return wx, wy
    uvw = (P @ np.array([[wx], [wy], [0.0], [1.0]])).ravel()
    return float(uvw[0] / uvw[2]), float(uvw[1] / uvw[2])

def occupancy_to_world(u, v):
    """Inverse of world_to_occupancy on the z=0 plane (least squares)."""
    P = get_projection()
    if P is None:
        return np.array([float(u), float(v)])
    A = P[:3, :2].T
    b = np.array([u - P[0, 3], v - P[1, 3], -P[2, 3]])
    try:
        sol = np.linalg.lstsq(A, b, rcond=None)[0]
        return np.array([float(sol[0]), float(sol[1])])
    except Exception:
        return np.array([float(u), float(v)])

# ==========================================================
# Helpers copied verbatim from trajectory_player.py
# ==========================================================
def smooth_trajectory(arr, grid=TRAJ_GRID):
    arr = np.asarray(arr, dtype=float)
    if len(arr) < 7:
        return arr
    win = min(11, len(arr))
    win -= (1 - win % 2)
    xs = savgol_filter(arr[:, 0], win, 2)
    ys = savgol_filter(arr[:, 1], win, 2)
    sm = np.round(np.column_stack([xs, ys]) / grid) * grid
    keep = [0]
    for i in range(1, len(sm)):
        if not np.allclose(sm[i], sm[keep[-1]]):
            keep.append(i)
    return sm[keep]

def load_trajectories(json_path: str) -> Dict[int, np.ndarray]:
    """(A) {tid: [[x,y],...]} or (B) frame-based list -> {tid: ndarray(N,2)}."""
    with open(json_path) as f:
        raw = json.load(f)
    bucket: Dict[int, np.ndarray] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            try:
                tid = int(k)
            except Exception:
                continue
            arr = np.asarray(v, dtype=float)
            if arr.ndim == 2 and arr.shape[1] == 2 and arr.shape[0] >= 3:
                bucket[tid] = arr
    elif isinstance(raw, list):
        for frame in raw:
            for obj in frame.get("object_list", []):
                tid, pos = obj.get("track_id"), obj.get("position_3d")
                if tid is None or pos is None:
                    continue
                x, y = pos.get("x"), pos.get("y")
                if x is None or y is None:
                    continue
                bucket.setdefault(int(tid), []).append([float(x), float(y)])
    else:
        raise RuntimeError("Unrecognized JSON trajectory format.")
    trajs: Dict[int, np.ndarray] = {}
    for tid, pts in bucket.items():
        arr = smooth_trajectory(np.asarray(pts, dtype=float), grid=TRAJ_GRID)
        if len(arr) >= 3:
            trajs[tid] = arr
    if not trajs:
        raise RuntimeError("No valid trajectories found in JSON.")
    return trajs

def load_frame_timestamps(json_path: str) -> Optional[List]:
    """Timestamps for frame-based (list) JSON, else None."""
    try:
        with open(json_path) as f:
            raw = json.load(f)
    except Exception:
        return None
    if not isinstance(raw, list):
        return None
    return [fr.get("time_stamp") if isinstance(fr, dict) else None for fr in raw]


def resample_polyline(xy: np.ndarray, m: int = 32) -> np.ndarray:
    """Resample a polyline to m points by arc length."""
    xy = np.asarray(xy, dtype=float)
    if len(xy) <= 1:
        return np.repeat(xy[:1], m, axis=0)
    d = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    s = np.r_[0, np.cumsum(d)]
    if s[-1] < 1e-8:
        return np.repeat(xy[:1], m, axis=0)
    tgt = np.linspace(0, s[-1], m)
    out = np.zeros((m, 2))
    j = 0
    for i, si in enumerate(tgt):
        while j + 1 < len(s) and s[j + 1] < si:
            j += 1
        if j + 1 == len(s):
            j = len(s) - 2
        t = (si - s[j]) / (s[j + 1] - s[j] + 1e-12)
        out[i] = xy[j] + t * (xy[j + 1] - xy[j])
    return out

def ellipse_params(points: np.ndarray, n_std: float = 2.5):
    c = points.mean(axis=0)
    cov = np.cov(points.T) if points.shape[0] > 1 else np.eye(2) * 1e-3
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    w, h = 2 * n_std * np.sqrt(np.maximum(vals, 1e-12))
    ang = math.degrees(math.atan2(vecs[1, 0], vecs[0, 0]))
    return (c[0], c[1]), w, h, ang

def ellipse_poly(center, width, height, angle_deg, n=200):
    cx, cy = center
    t = np.linspace(0, 2 * np.pi, n)
    ca, sa = np.cos(np.deg2rad(angle_deg)), np.sin(np.deg2rad(angle_deg))
    R = np.array([[ca, -sa], [sa, ca]])
    return np.c_[width / 2 * np.cos(t), height / 2 * np.sin(t)] @ R.T + np.array([cx, cy])

def collect_terminal_points(trajs, tail_len=15, max_terminal_radius=2.5):
    terminals = []
    for arr in trajs.values():
        if len(arr) < tail_len:
            continue
        for seg in (arr[:tail_len], arr[-tail_len:]):
            c = seg.mean(axis=0)
            if np.max(np.linalg.norm(seg - c, axis=1)) < max_terminal_radius:
                terminals.append(c)
    return np.asarray(terminals)

# ---- geometry (topology overlay, as in the player) ----
def point_in_poly(pt, poly):
    x, y = pt[0], pt[1]
    inside, j = False, len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside

def _point_to_segment_distance(pt, a, b):
    pt, a, b = map(lambda x: np.asarray(x, dtype=float), (pt, a, b))
    ab = b - a
    t = np.clip(np.dot(pt - a, ab) / (np.dot(ab, ab) + 1e-12), 0.0, 1.0)
    return float(np.linalg.norm(pt - (a + t * ab)))

def _point_to_poly_distance(pt, poly):
    poly = np.asarray(poly, dtype=float)
    if point_in_poly(pt, poly):
        return 0.0
    return min(_point_to_segment_distance(pt, poly[i], poly[(i + 1) % len(poly)])
               for i in range(len(poly)))

def _cluster_entry_arms(entry_centers, n_arms=3, seed=0):
    entry_centers = np.asarray(entry_centers, dtype=float)
    k = max(2, min(int(n_arms), len(entry_centers)))
    z = (entry_centers - entry_centers.mean(axis=0)) / (entry_centers.std(axis=0) + 1e-9)
    return KMeans(n_clusters=k, random_state=seed, n_init="auto").fit_predict(z)

def _assign_entry_labels(trajs, entry_centers, entry_match_radius=4.0):
    labelled = []
    entry_centers = np.asarray(entry_centers, dtype=float)
    for tid, arr in trajs.items():
        arr = np.asarray(arr, dtype=float)
        if len(arr) < 6:
            continue
        sd = np.linalg.norm(entry_centers - arr[0], axis=1)
        ed = np.linalg.norm(entry_centers - arr[-1], axis=1)
        sidx, eidx = int(np.argmin(sd)), int(np.argmin(ed))
        if sd[sidx] > entry_match_radius or ed[eidx] > entry_match_radius or sidx == eidx:
            continue
        labelled.append((tid, sidx, eidx, arr))
    return labelled

def _ray_box_boundary_point(origin, target, poly):
    origin, target = np.asarray(origin, dtype=float), np.asarray(target, dtype=float)
    d = target - origin
    xmin, xmax = np.min(poly[:, 0]), np.max(poly[:, 0])
    ymin, ymax = np.min(poly[:, 1]), np.max(poly[:, 1])
    hits = []
    if abs(d[0]) > 1e-12:
        for x in (xmin, xmax):
            t = (x - origin[0]) / d[0]
            y = origin[1] + t * d[1]
            if 0.0 <= t <= 1.0 and ymin - 1e-9 <= y <= ymax + 1e-9:
                hits.append((t, np.array([x, y])))
    if abs(d[1]) > 1e-12:
        for y in (ymin, ymax):
            t = (y - origin[1]) / d[1]
            x = origin[0] + t * d[0]
            if 0.0 <= t <= 1.0 and xmin - 1e-9 <= x <= xmax + 1e-9:
                hits.append((t, np.array([x, y])))
    return min(hits, key=lambda z: z[0])[1] if hits else target

def detect_intersection_region(trajs, entry_centers, entry_match_radius=4.0):
    labelled = _assign_entry_labels(trajs, entry_centers, entry_match_radius)
    arms = _cluster_entry_arms(entry_centers, n_arms=3)
    eligible = [arr for _, s, e, arr in labelled if arms[s] != arms[e]]
    if len(eligible) < 3:
        raise RuntimeError("Too few cross-arm trajectories.")
    center = np.median(np.vstack([resample_polyline(t, 51)[25] for t in eligible]), axis=0)
    for _ in range(20):
        anchors = np.asarray([arr[np.argmin(np.linalg.norm(arr - center, axis=1))]
                              for arr in eligible])
        new_center = np.median(anchors, axis=0)
        if np.linalg.norm(new_center - center) < 1e-3:
            break
        center = new_center
    dx = np.clip(np.percentile(np.abs(anchors[:, 0] - center[0]), 75) + 0.5, 1.5, 3.0)
    dy = np.clip(np.percentile(np.abs(anchors[:, 1] - center[1]), 75) + 0.5, 1.5, 3.0)
    def rect():
        return np.array([[center[0] - dx, center[1] - dy], [center[0] + dx, center[1] - dy],
                         [center[0] + dx, center[1] + dy], [center[0] - dx, center[1] + dy]])
    poly = rect()
    for ec in entry_centers:
        while point_in_poly(ec, poly):
            dx, dy = dx * 0.95, dy * 0.95
            poly = rect()
    return poly

def build_branch_zones(entry_centers, intersection_poly, trajs):
    center = intersection_poly.mean(axis=0)
    labelled = _assign_entry_labels(trajs, entry_centers)
    zones = {}
    for zid, entry in enumerate(entry_centers):
        approach_pts = []
        for _, sidx, eidx, arr in labelled:
            if zid not in (sidx, eidx):
                continue
            n = max(10, len(arr) // 4)
            approach_pts.append(arr[:n] if sidx == zid else arr[-n:])
        if not approach_pts:
            continue
        pts = np.vstack(approach_pts)
        vals, vecs = np.linalg.eigh(np.cov(pts.T))
        v = vecs[:, int(np.argmax(vals))]
        if np.dot(center - entry, v) < 0:
            v = -v
        nvec = np.array([-v[1], v[0]])
        width = np.clip(np.percentile(np.abs((pts - entry) @ nvec), 95) + 0.25, 1.5, 3.5)
        end_pt = _ray_box_boundary_point(entry, center, intersection_poly)
        zones[zid] = np.array([entry + width * nvec, entry - width * nvec,
                               end_pt - width * nvec, end_pt + width * nvec])
    return zones

# ==========================================================
# Route discovery (player-style entries -> (start, end) pairs)
# ==========================================================
def discover_routes(trajs, K_ENTRIES=K_ENTRIES_DEFAULT,
                    match_radius=ENTRY_MATCH_RADIUS, seq_len=SEQ_LEN):
    """Entries via terminal clustering; routes = (start entry -> end entry).
    Returns dict: entry_centers (K,2), entry_ellipses, routes {rid:(s,e)},
    members {rid:[(tid,arr)]}, templates {rid:(seq_len,2)} (median)."""
    P = collect_terminal_points(trajs)
    if len(P) < 2:
        raise RuntimeError("Not enough terminal points to cluster entries.")
    K = max(2, min(int(K_ENTRIES), len(P)))
    km = KMeans(n_clusters=K, random_state=0, n_init="auto").fit(P)
    centers = km.cluster_centers_
    labels = km.labels_
    order = np.argsort(centers[:, 0])            # stable left->right numbering
    centers = centers[order]
    ellipses = []
    for ci in range(K):
        pts = P[labels == int(order[ci])]
        if len(pts) >= 3:
            ellipses.append(ellipse_params(pts, n_std=2.0))
        else:
            c = centers[ci]
            ellipses.append(((float(c[0]), float(c[1])), 2.0, 2.0, 0.0))
    key_to_rid: Dict[Tuple[int, int], int] = {}
    members: Dict[int, List[Tuple[int, np.ndarray]]] = {}
    for tid in sorted(trajs.keys()):
        arr = np.asarray(trajs[tid], dtype=float)
        if len(arr) < 6:
            continue
        s = int(np.argmin(np.linalg.norm(centers - arr[0], axis=1)))
        e = int(np.argmin(np.linalg.norm(centers - arr[-1], axis=1)))
        if (np.linalg.norm(centers[s] - arr[0]) > match_radius
                or np.linalg.norm(centers[e] - arr[-1]) > match_radius
                or s == e):
            continue
        key = (s, e)
        if key not in key_to_rid:
            key_to_rid[key] = len(key_to_rid)
        rid = key_to_rid[key]
        members.setdefault(rid, []).append((int(tid), arr))
    if not members:
        raise RuntimeError("No trajectory matched two distinct entries "
                           "(try more entries or a larger match radius).")
    routes = {rid: key for key, rid in key_to_rid.items()}
    templates = {}
    for rid, lst in members.items():
        stack = np.stack([resample_polyline(a, seq_len) for _, a in lst])
        templates[rid] = np.median(stack, axis=0)
    return {"entry_centers": centers, "entry_ellipses": ellipses,
            "routes": routes, "members": members, "templates": templates}

# ==========================================================
# Dataset  [A1] explicit (members, templates);  [A5] per-feature stats
# ==========================================================
class ResidualDataset(Dataset):
    """Per-route residual + velocity features, per-feature standardization."""

    def __init__(self, members, templates, seq_len=SEQ_LEN):
        raw, rids, tids = [], [], []
        for rid in sorted(templates.keys()):
            tpl = templates[rid]
            for tid, arr in members.get(rid, []):
                rs = resample_polyline(np.asarray(arr, dtype=float), seq_len)
                vel = np.gradient(rs, axis=0)
                raw.append(np.concatenate([rs - tpl, vel], axis=1))
                rids.append(int(rid))
                tids.append(int(tid))
        if not raw:
            raise RuntimeError("No resamplable trajectories for the dataset.")
        self._raw = np.asarray(raw, dtype=np.float64)
        self.rids = np.asarray(rids, dtype=np.int64)
        self.tids = np.asarray(tids, dtype=np.int64)
        # per-feature stats over BOTH trajectories and time steps -> shape (4,)
        self.mean = self._raw.mean(axis=(0, 1))
        self.std = self._raw.std(axis=(0, 1)) + 1e-6
        self.F = ((self._raw - self.mean) / self.std).astype(np.float32)

    def __len__(self):
        return int(self.rids.shape[0])

    def __getitem__(self, i):
        return (torch.from_numpy(self.F[i]),
                torch.tensor(int(self.rids[i]), dtype=torch.long))

    def set_stats(self, mean, std):
        self.mean = self._as_feature_vec(mean, "mean")
        self.std = self._as_feature_vec(std, "std") + 1e-9
        self.F = ((self._raw - self.mean) / self.std).astype(np.float32)


    def feature_of(self, tid):
        hit = np.where(self.tids == int(tid))[0]
        if len(hit) == 0:
            raise KeyError(f"tid {tid} not in dataset")
        return self.F[int(hit[0])]

    @staticmethod
    def _as_feature_vec(a, name):
        a = np.asarray(a, dtype=np.float64)
        if a.ndim == 1:
            return a
        if a.ndim == 2 and a.shape[-1] == 4:   # legacy (T, 4) from an old save
            print(f"[WARN] {name} has shape {a.shape}; collapsing over time to (4,).")
            return a.mean(axis=0)
        raise ValueError(f"{name} has unexpected shape {a.shape}")


# ==========================================================
# Model  [A3] autoregressive teacher-forced decoder
# ==========================================================
class LSTMVAE(nn.Module):
    def __init__(self, n_routes, feat_dim=4, latent_dim=LATENT_DIM,
                 hidden_dim=HIDDEN_DIM, emb_dim=EMB_DIM):
        super().__init__()
        self.latent_dim = latent_dim
        self.emb = nn.Embedding(n_routes, emb_dim)
        self.encoder = nn.LSTM(feat_dim, hidden_dim, batch_first=True)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.init_proj = nn.Linear(latent_dim + emb_dim, hidden_dim)  # u_0
        self.fb_proj = nn.Linear(feat_dim, hidden_dim)                # u_t = f(x_{t-1})
        self.decoder = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.out = nn.Linear(hidden_dim, feat_dim)

    def encode(self, x):
        _, (h, _) = self.encoder(x)
        h = h[-1]
        return self.fc_mu(h), self.fc_logvar(h)

    def _init(self, z, route_ids):
        return self.init_proj(torch.cat([z, self.emb(route_ids)], dim=1))

    def forward(self, x, route_ids):
        """Teacher forcing: u_0 = init(z, emb), u_t = fb(x_{t-1})."""
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        T = x.shape[1]
        u = torch.cat([self._init(z, route_ids).unsqueeze(1),
                       self.fb_proj(x[:, :-1, :])], dim=1)      # (B, T, H)
        y, _ = self.decoder(u)
        return self.out(y), mu, logvar

    @torch.no_grad()
    def generate(self, z, route_ids, seq_len, prefix=None):
        """
        Free-run decoding.

        prefix: (B, k, F)
        Returns exactly seq_len steps.
        """
        k = 0 if prefix is None else int(prefix.shape[1])

        u0 = self._init(z, route_ids)  # (B,H)

        if k >= 1:
            feed = torch.cat(
                [
                    u0.unsqueeze(1),
                    self.fb_proj(prefix[:, :-1, :])
                ],
                dim=1
            )  # (B,k,H)

            y, (h, c) = self.decoder(feed)

            # first k outputs
            outs = [self.out(y)]                     # (B,k,F)

            cur = self.fb_proj(prefix[:, -1:, :])

            produced = k

        else:
            y, (h, c) = self.decoder(u0.unsqueeze(1))

            # first output
            first = self.out(y)                      # (B,1,F)
            outs = [first]

            cur = self.fb_proj(first)
            produced = 1

        # Generate ONLY the remaining steps
        for _ in range(produced, seq_len):
            y, (h, c) = self.decoder(cur, (h, c))

            o = self.out(y)                          # (B,1,F)

            outs.append(o)
            cur = self.fb_proj(o)

        gen = torch.cat(outs, dim=1)

        if gen.shape[1] != seq_len:
            raise RuntimeError(
                f"Decoder produced {gen.shape[1]} steps "
                f"but expected {seq_len}"
            )

        if k >= 1:
            gen[:, :k, :] = prefix

        return gen

# ==========================================================
# Training thread  [A7] mean loss; [A9] non-blocking
# ==========================================================
class TrainWorker(QtCore.QThread):
    progress = QtCore.pyqtSignal(int, float)
    finished_ok = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, dataset, n_routes, cfg, parent=None):
        super().__init__(parent)
        self.dataset, self.n_routes, self.cfg = dataset, n_routes, cfg

    def run(self):
        try:
            torch.manual_seed(self.cfg.get("seed", 0))
            model = LSTMVAE(self.n_routes,
                            latent_dim=self.cfg["latent"],
                            hidden_dim=self.cfg["hidden"],
                            emb_dim=self.cfg["emb"]).to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=self.cfg["lr"])
            loader = DataLoader(self.dataset, batch_size=self.cfg["batch_size"],
                                shuffle=True)
            for epoch in range(self.cfg["epochs"]):
                model.train()
                tot, nb = 0.0, 0
                for x, rid in loader:
                    x = x.to(DEVICE)
                    rid = rid.to(DEVICE)
                    rec, mu, logvar = model(x, rid)
                    recon = F.mse_loss(rec, x)
                    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
                    loss = recon + self.cfg["beta"] * kl
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    tot += loss.item()
                    nb += 1
                self.progress.emit(epoch + 1, tot / max(1, nb))
            model.eval()
            self.finished_ok.emit(model)
        except Exception:
            self.failed.emit(traceback.format_exc())

# ==========================================================
# GUI
# ==========================================================
class GenWindow(QtWidgets.QMainWindow):
    def __init__(self, data_path: str):
        super().__init__()
        self.setWindowTitle("Guided Trajectory Reconstruction — LSTM VAE")
        self.data_path = data_path
        self.trajs: Dict[int, np.ndarray] = {}
        self.route_info = None
        self.dataset: Optional[ResidualDataset] = None
        self.stats_mean = np.zeros(4)
        self.stats_std = np.ones(4)
        self.model: Optional[LSTMVAE] = None
        self.entry_centers = None
        self.entry_ellipses = []
        self.intersection_poly = None
        self.zone_polys: Dict[int, np.ndarray] = {}
        self.tid2rid: Dict[int, int] = {}
        # generation state
        self.gen_trajs = None          # (B, T, 2) world coords
        self.gen_rid = None
        self.anchor = None
        self.exemplar_tid = None
        self.clicked_anchor = None
        self.anchor_mode = "entry"
        self.anom_state = None       # last per-step analysis
        self.anom_stats = {}         # per-route calibration {rid: {...}}
        self._field_cache = {}       # VAE residual fields: (id(model), rid, G) -> (G,T,4)
        # BEV
        self.bev_img = None
        self.bev_img_ts = None
        self.use_bev = False
        self.frame_ts = None          # source timestamps (frame-based JSON)
        # misc
        self._worker = None
        self._build_ui()
        self.load_data(self.data_path)
        self._draw()

    # ---------------- UI ----------------
    def _build_ui(self):
        central = QtWidgets.QWidget(self)
        self.setCentralWidget(central)
        root = QtWidgets.QHBoxLayout(central)

        # ---- left: map + generation controls ----
        left = QtWidgets.QVBoxLayout()
        self.fig_main = Figure(figsize=(6, 7), dpi=100, tight_layout=True)
        self.ax_main = self.fig_main.add_subplot(111)
        self.ax_main.set_aspect("equal", adjustable="datalim")
        self.canvas_main = FigureCanvas(self.fig_main)
        self.canvas_main.mpl_connect("button_press_event", self._on_map_click)
        left.addWidget(self.canvas_main, stretch=5)

        row1 = QtWidgets.QHBoxLayout()
        row1.addWidget(QtWidgets.QLabel("Route:"))
        self.cb_route = QtWidgets.QComboBox()
        self.cb_route.setMinimumWidth(160)
        self.cb_route.currentIndexChanged.connect(self._route_changed)
        row1.addWidget(self.cb_route, stretch=1)
        row1.addWidget(QtWidgets.QLabel("Exemplar:"))
        self.cb_exemplar = QtWidgets.QComboBox()
        self.cb_exemplar.setMinimumWidth(140)
        row1.addWidget(self.cb_exemplar, stretch=1)
        left.addLayout(row1)

        row2 = QtWidgets.QHBoxLayout()
        row2.addWidget(QtWidgets.QLabel("Anchor:"))
        self.rb_entry = QtWidgets.QRadioButton("Start entry")
        self.rb_click = QtWidgets.QRadioButton("Click on map")
        self.rb_exemplar = QtWidgets.QRadioButton("Exemplar start")
        self.rb_entry.setChecked(True)
        self.rb_entry.toggled.connect(self._anchor_mode_changed)
        self.rb_click.toggled.connect(self._anchor_mode_changed)
        self.rb_exemplar.toggled.connect(self._anchor_mode_changed)
        for rb in (self.rb_entry, self.rb_click, self.rb_exemplar):
            row2.addWidget(rb)
        row2.addStretch(1)
        left.addLayout(row2)

        row3 = QtWidgets.QHBoxLayout()
        row3.addWidget(QtWidgets.QLabel("Prefix k:"))
        self.sld_prefix = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.sld_prefix.setRange(0, SEQ_LEN - 1)
        self.sld_prefix.setValue(0)
        self.sld_prefix.setTickInterval(5)
        self.sld_prefix.setTickPosition(QtWidgets.QSlider.TickPosition.TicksBelow)
        self.lbl_prefix = QtWidgets.QLabel("0")
        self.sld_prefix.valueChanged.connect(self._prefix_changed)
        row3.addWidget(self.sld_prefix, stretch=1)
        row3.addWidget(self.lbl_prefix)
        row3.addWidget(QtWidgets.QLabel("  Temp:"))
        self.spn_temp = QtWidgets.QDoubleSpinBox()
        self.spn_temp.setRange(0.0, 3.0)
        self.spn_temp.setSingleStep(0.1)
        self.spn_temp.setValue(1.0)
        row3.addWidget(self.spn_temp)
        row3.addWidget(QtWidgets.QLabel("Samples:"))
        self.spn_nsamp = QtWidgets.QSpinBox()
        self.spn_nsamp.setRange(1, 64)
        self.spn_nsamp.setValue(8)
        row3.addWidget(self.spn_nsamp)
        row3.addWidget(QtWidgets.QLabel("Seed:"))
        self.spn_seed = QtWidgets.QSpinBox()
        self.spn_seed.setRange(0, 1000000)
        self.spn_seed.setValue(0)
        row3.addWidget(self.spn_seed)
        left.addLayout(row3)

        row4 = QtWidgets.QHBoxLayout()
        self.btn_gen = QtWidgets.QPushButton("Generate")
        self.btn_gen.clicked.connect(self.generate)
        self.btn_gen.setEnabled(False)
        self.btn_reroll = QtWidgets.QPushButton("Re-roll (next seed)")
        self.btn_reroll.clicked.connect(self._reroll)
        self.btn_reroll.setEnabled(False)
        row4.addWidget(self.btn_gen)
        row4.addWidget(self.btn_reroll)
        row4.addStretch(1)
        left.addLayout(row4)

        row5 = QtWidgets.QHBoxLayout()
        self.btn_play = QtWidgets.QPushButton("Play")
        self.btn_play.clicked.connect(self._toggle_play)
        self.btn_play.setEnabled(False)
        self.sld_play = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.sld_play.setRange(0, SEQ_LEN - 1)
        self.sld_play.setValue(SEQ_LEN - 1)
        self.sld_play.valueChanged.connect(self._play_slider_changed)
        self.sld_play.setEnabled(False)
        self.lbl_play = QtWidgets.QLabel("")
        row5.addWidget(self.btn_play)
        row5.addWidget(self.sld_play, stretch=1)
        row5.addWidget(self.lbl_play)
        left.addLayout(row5)
        root.addLayout(left, stretch=3)

        # ---- right: data / training / files (scrollable so the anomaly
        right_host = QtWidgets.QWidget()
        right = QtWidgets.QVBoxLayout(right_host)

        g_data = QtWidgets.QGroupBox("Data")
        f_data = QtWidgets.QFormLayout(g_data)
        rowd = QtWidgets.QHBoxLayout()
        self.ed_data = QtWidgets.QLineEdit(self.data_path)
        rowd.addWidget(self.ed_data, stretch=1)
        self.btn_browse = QtWidgets.QPushButton("Browse")
        self.btn_browse.clicked.connect(self._browse_data)
        rowd.addWidget(self.btn_browse)
        f_data.addRow("JSON", rowd)
        self.spn_entries = QtWidgets.QSpinBox()
        self.spn_entries.setRange(2, 12)
        self.spn_entries.setValue(K_ENTRIES_DEFAULT)
        f_data.addRow("Entry clusters K", self.spn_entries)
        self.chk_bev = QtWidgets.QCheckBox("BEV background")
        self.chk_bev.toggled.connect(self._load_bev)
        self.cb_bev_ts = QtWidgets.QComboBox()
        self.cb_bev_ts.currentIndexChanged.connect(self._bev_ts_changed)
        rowbev = QtWidgets.QHBoxLayout()
        rowbev.addWidget(self.chk_bev)
        rowbev.addWidget(self.cb_bev_ts, stretch=1)
        f_data.addRow("Map", rowbev)
        rowproj = QtWidgets.QHBoxLayout()
        self.ed_proj = QtWidgets.QLineEdit(OCCUPANCY_PROJECTION or "")
        self.ed_proj.setToolTip("Occupancy projection file (world -> BEV pixels)")
        rowproj.addWidget(self.ed_proj, stretch=1)
        self.btn_proj = QtWidgets.QPushButton("Browse")
        self.btn_proj.clicked.connect(self._browse_proj)
        rowproj.addWidget(self.btn_proj)
        f_data.addRow("Projection", rowproj)
        self.lbl_proj = QtWidgets.QLabel("status: -")
        self.lbl_proj.setWordWrap(True)
        f_data.addRow("", self.lbl_proj)
        self.btn_discover = QtWidgets.QPushButton("Load + discover routes")
        self.btn_discover.clicked.connect(self._on_discover)
        f_data.addRow("", self.btn_discover)
        self.lbl_data = QtWidgets.QLabel("")
        self.lbl_data.setWordWrap(True)
        f_data.addRow("Status", self.lbl_data)
        right.addWidget(g_data)

        g_train = QtWidgets.QGroupBox("VAE training")
        f_train = QtWidgets.QFormLayout(g_train)
        self.spn_epochs = QtWidgets.QSpinBox(); self.spn_epochs.setRange(1, 500); self.spn_epochs.setValue(EPOCHS)
        self.spn_batch = QtWidgets.QSpinBox(); self.spn_batch.setRange(4, 256); self.spn_batch.setValue(BATCH_SIZE)
        self.spn_hidden = QtWidgets.QSpinBox(); self.spn_hidden.setRange(32, 1024); self.spn_hidden.setValue(HIDDEN_DIM)
        self.spn_latent = QtWidgets.QSpinBox(); self.spn_latent.setRange(2, 128); self.spn_latent.setValue(LATENT_DIM)
        self.spn_beta = QtWidgets.QDoubleSpinBox(); self.spn_beta.setRange(0.0, 5.0); self.spn_beta.setSingleStep(0.05); self.spn_beta.setValue(BETA)
        self.spn_lr = QtWidgets.QDoubleSpinBox(); self.spn_lr.setRange(1e-5, 1e-2); self.spn_lr.setSingleStep(1e-4); self.spn_lr.setDecimals(5); self.spn_lr.setValue(LR)
        f_train.addRow("Epochs", self.spn_epochs)
        f_train.addRow("Batch", self.spn_batch)
        f_train.addRow("Hidden", self.spn_hidden)
        f_train.addRow("Latent", self.spn_latent)
        f_train.addRow("Beta (KL)", self.spn_beta)
        f_train.addRow("LR", self.spn_lr)
        self.btn_train = QtWidgets.QPushButton("Train")
        self.btn_train.clicked.connect(self._on_train)
        f_train.addRow("", self.btn_train)
        self.pbar = QtWidgets.QProgressBar()
        self.pbar.setValue(0)
        f_train.addRow("Progress", self.pbar)
        self.lbl_loss = QtWidgets.QLabel("loss: -")
        f_train.addRow("", self.lbl_loss)
        right.addWidget(g_train)

        g_anom = QtWidgets.QGroupBox("Anomaly detection (vs VAE residual field)")
        f_anom = QtWidgets.QFormLayout(g_anom)
        self.cb_anom = QtWidgets.QComboBox()
        self.cb_anom.setToolTip("All trajectories in the loaded JSON; a tid is "
                                "always scored against the route it belongs to.")
        f_anom.addRow("Trajectory (all)", self.cb_anom)
        self.spn_field_samples = QtWidgets.QSpinBox()
        self.spn_field_samples.setRange(8, 256)
        self.spn_field_samples.setSingleStep(8)
        self.spn_field_samples.setValue(96)
        self.spn_field_samples.setToolTip("G = residual sequences sampled from the "
                                          "VAE prior to build the per-route "
                                          "plausibility field (cached)")
        f_anom.addRow("Field samples G", self.spn_field_samples)
        self.spn_recon_samples = QtWidgets.QSpinBox()
        self.spn_recon_samples.setRange(1, 32)
        self.spn_recon_samples.setValue(8)
        f_anom.addRow("Recon samples (overlay)", self.spn_recon_samples)
        row_thr = QtWidgets.QHBoxLayout()
        self.rb_thr_auto = QtWidgets.QRadioButton("auto: route p95 x")
        self.rb_thr_man = QtWidgets.QRadioButton("manual")
        self.rb_thr_auto.setChecked(True)
        self.spn_thr_mult = QtWidgets.QDoubleSpinBox()
        self.spn_thr_mult.setRange(0.5, 10.0)
        self.spn_thr_mult.setSingleStep(0.1)
        self.spn_thr_mult.setValue(1.0)
        self.spn_thr_m = QtWidgets.QDoubleSpinBox()
        self.spn_thr_m.setRange(0.5, 50.0)
        self.spn_thr_m.setSingleStep(0.5)
        self.spn_thr_m.setValue(5.0)
        self.spn_thr_m.setToolTip("Manual threshold in Mahalanobis score units")
        row_thr.addWidget(self.rb_thr_auto)
        row_thr.addWidget(self.spn_thr_mult)
        row_thr.addWidget(self.rb_thr_man)
        row_thr.addWidget(self.spn_thr_m)
        f_anom.addRow("Threshold", row_thr)
        self.btn_detect = QtWidgets.QPushButton("Detect anomalies")
        self.btn_detect.clicked.connect(self._detect_anomalies)
        f_anom.addRow("", self.btn_detect)
        self.btn_score_all = QtWidgets.QPushButton("Score all in route")
        self.btn_score_all.clicked.connect(self._score_all_route)
        f_anom.addRow("", self.btn_score_all)
        self.fig_strip = Figure(figsize=(4, 3), dpi=100, tight_layout=True)
        self.ax_strip_heat = self.fig_strip.add_subplot(211)
        self.ax_strip_line = self.fig_strip.add_subplot(212)
        self.canvas_strip = FigureCanvas(self.fig_strip)
        self.canvas_strip.setMinimumSize(380, 260)   # never squashed away
        f_anom.addRow("", self.canvas_strip)
        self.tbl_anom = QtWidgets.QTableWidget(0, 5)
        self.tbl_anom.setHorizontalHeaderLabels(
            ["tid", "max score", "p95 score", "n_anom steps", "verdict"])
        self.tbl_anom.horizontalHeader().setStretchLastSection(True)
        self.tbl_anom.setMaximumHeight(150)
        f_anom.addRow("", self.tbl_anom)
        self.lbl_anom = QtWidgets.QLabel("no analysis yet")
        self.lbl_anom.setWordWrap(True)
        f_anom.addRow("Result", self.lbl_anom)
        right.addWidget(g_anom)

        g_file = QtWidgets.QGroupBox("Model / export")
        f_file = QtWidgets.QFormLayout(g_file)
        self.btn_save = QtWidgets.QPushButton("Save model (.pt)")
        self.btn_save.clicked.connect(self._save_model)
        self.btn_load = QtWidgets.QPushButton("Load model (.pt)")
        self.btn_load.clicked.connect(self._load_model)
        self.btn_export = QtWidgets.QPushButton("Export trajectories JSON")
        self.btn_export.clicked.connect(self._export_traj)
        f_file.addRow("", self.btn_save)
        f_file.addRow("", self.btn_load)
        f_file.addRow("", self.btn_export)
        right.addWidget(g_file)

        self.lbl_info = QtWidgets.QLabel("")
        self.lbl_info.setWordWrap(True)
        self.lbl_info.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
        right.addWidget(self.lbl_info, stretch=1)
        scroll_right = QtWidgets.QScrollArea()
        scroll_right.setWidget(right_host)
        scroll_right.setWidgetResizable(True)
        scroll_right.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        root.addWidget(scroll_right, stretch=2)

        self.setStatusBar(QtWidgets.QStatusBar(self))
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(120)
        self.timer.timeout.connect(self._tick_play)

    # ---------------- data ----------------
    def load_data(self, path: str) -> bool:
        try:
            self.trajs = load_trajectories(path)
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Data",
                                           f"Could not load trajectories:\n{e}")
            self.lbl_data.setText("no data")
            return False
        self._on_discover()
        return True

    def _browse_data(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select trajectories JSON", "", "JSON (*.json)")
        if path:
            self.ed_data.setText(path)
            self.load_data(path)

    def _on_discover(self):
        path = self.ed_data.text().strip()
        if not path:
            return
        self.setCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            self.trajs = load_trajectories(path)
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Data", f"Could not load:\n{e}")
            self.setCursor(QtCore.Qt.CursorShape.ArrowCursor)
            return
        self.data_path = path
        self.frame_ts = load_frame_timestamps(path)
        try:
            info = discover_routes(self.trajs, K_ENTRIES=self.spn_entries.value())
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Routes", f"Route discovery failed:\n{e}")
            self.setCursor(QtCore.Qt.CursorShape.ArrowCursor)
            return
        self.route_info = info
        self.entry_centers = info["entry_centers"]
        self.entry_ellipses = info["entry_ellipses"]
        self.intersection_poly = None
        self.zone_polys = {}
        try:  # topology overlay is optional (needs cross-arm trajectories)
            self.intersection_poly = detect_intersection_region(
                self.trajs, self.entry_centers)
            self.zone_polys = build_branch_zones(
                self.entry_centers, self.intersection_poly, self.trajs)
        except Exception:
            pass
        self.tid2rid = {tid: rid
                        for rid, lst in info["members"].items()
                        for tid, _ in lst}
        # stale generation / model after a reload
        self.model = None
        self.dataset = None
        self.gen_trajs = None
        self.anchor = None
        self.clicked_anchor = None
        self.exemplar_tid = None
        self._refresh_route_combo()
        self.lbl_data.setText(
            f"{len(self.trajs)} trajs | {len(info['routes'])} routes | "
            f"{sum(len(v) for v in info['members'].values())} labelled")
        try:
            self.dataset = ResidualDataset(info["members"], info["templates"])
            self.stats_mean = self.dataset.mean
            self.stats_std = self.dataset.std
        except Exception as e:
            self.dataset = None
            self.lbl_loss.setText(f"dataset error: {e}")
        self._field_cache = {}
        self.anom_stats = {}
        self.anom_state = None
        self._enable_generation(False)
        self.sld_play.setValue(SEQ_LEN - 1)
        self._draw()
        self.lbl_info.setText(self._info_text())
        self.setCursor(QtCore.Qt.CursorShape.ArrowCursor)
        self.statusBar().showMessage(f"Loaded {path}", 5000)

    def _browse_proj(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Occupancy projection file", "",
            "All files (*.pkl *.pickle *.npy *.npz *.json);;All files (*)")
        if path:
            self.ed_proj.setText(path)
            self._apply_proj_path()

    def _apply_proj_path(self):
        set_projection_path(self.ed_proj.text().strip())
        P = get_projection()
        self.lbl_proj.setText(
            f"P {P.shape} OK" if P is not None else f"NOT LOADED: {P_OCC_ERROR}")
        if self.chk_bev.isChecked():
            self._draw()

    # ---------------- combos ----------------
    def _current_rid(self):
        if self.route_info is not None and self.cb_route.count() > 0:
            return self.cb_route.currentData()
        return None

    def _refresh_route_combo(self):
        cur = self.cb_route.currentText()
        self.cb_route.blockSignals(True)
        self.cb_route.clear()
        if self.route_info is not None:
            for rid in sorted(self.route_info["routes"].keys()):
                s, e = self.route_info["routes"][rid]
                n = len(self.route_info["members"][rid])
                self.cb_route.addItem(f"E{s} \u2192 E{e}   (n={n})", int(rid))
        self.cb_route.blockSignals(False)
        if self.cb_route.count():
            idx = self.cb_route.findText(cur)
            self.cb_route.setCurrentIndex(max(0, idx))
        self._refresh_exemplar_combo()
        self._refresh_anom_combo()

    def _refresh_anom_combo(self):
        """List ALL trajectories of the loaded JSON, tagged with their route.
        A tid is always scored against the route it belongs to, so this combo
        no longer depends on (or has to sync with) the route selection."""
        cur = self.cb_anom.currentData()
        self.cb_anom.blockSignals(True)
        self.cb_anom.clear()
        if self.route_info is not None:
            routes = self.route_info["routes"]
            for tid in sorted(self.trajs.keys()):
                rid = self.tid2rid.get(tid)
                if rid is not None and rid in routes:
                    s, e = routes[rid]
                    tag = f"E{s}\u2192E{e}"
                else:
                    tag = "unrouted"
                self.cb_anom.addItem(f"tid {tid}  [{tag}]", int(tid))
        self.cb_anom.blockSignals(False)
        if self.cb_anom.count():
            i = self.cb_anom.findData(int(cur)) if cur is not None else -1
            self.cb_anom.setCurrentIndex(max(0, i))
        self.anom_state = None
        self._draw_anomaly_strip()


    # ---------------- anomaly detection ----------------
    def _resample_arc(self, arr):
        d = np.linalg.norm(np.diff(arr, axis=0), axis=1)
        return np.r_[0.0, np.cumsum(d)]

    def _scores_to_original(self, arr, dist):
        """Interpolate resampled-grid error onto the original waypoints."""
        s = self._resample_arc(arr)
        total = float(s[-1])
        if total < 1e-9:
            return np.zeros(len(arr))
        s_res = np.linspace(0.0, total, SEQ_LEN)
        return np.interp(s, s_res, dist)

    def _reconstruct(self, rid, arr, n_samples=1):
        """Free-run VAE reconstruction (regenerates from the posterior, no
        teacher forcing). Returns (recon (SEQ_LEN,2), orig_resampled (SEQ_LEN,2))."""
        arr = np.asarray(arr, dtype=float)
        rs = resample_polyline(arr, SEQ_LEN)
        tpl = self.route_info["templates"][rid]
        vel = np.gradient(rs, axis=0)
        feat_np = np.concatenate([rs - tpl, vel], axis=1)
        feat = torch.from_numpy(
            ((feat_np - self.stats_mean) / self.stats_std).astype(np.float32)
        ).unsqueeze(0).to(DEVICE)
        recs = []
        with torch.no_grad():
            mu, logvar = self.model.encode(feat)
            if n_samples <= 1:
                zs = [mu]                                        # (1, L) MAP
            else:
                eps = torch.randn(n_samples, self.model.latent_dim, device=DEVICE)
                zs = [mu + torch.exp(0.5 * logvar) * eps]        # (S, L)
            for z in zs:
                rid_b = torch.full((z.shape[0],), int(rid),
                                   dtype=torch.long, device=DEVICE)
                rec = self.model.generate(z, rid_b, SEQ_LEN, prefix=None)   # (B, T, F)
                rec_np = rec.cpu().numpy()
                rec_res = (rec_np * self.stats_std + self.stats_mean)[:, :, :2]
                recs.append(tpl[None] + rec_res)                 # (B, T, 2)
        recon = np.mean(np.concatenate(recs, axis=0), axis=0)    # (T, 2)
        return recon, rs

    # ---------------- anomaly detection (model-field based) ----------------
    def _residual_field(self, rid, G):
        """G residual feature sequences the trained VAE deems plausible for
        route rid, sampled from the prior z ~ N(0, I). Shape (G, T, 4) =
        [dx, dy, vx, vy], unstandardized (residuals relative to the template).
        These are the 'realistic residual variations' the score is based on.
        Cached per (model, rid, G)."""
        key = (id(self.model), int(rid), int(G))
        hit = self._field_cache.get(key)
        if hit is not None:
            return hit
        G = int(G)
        with torch.no_grad():
            z = torch.randn(G, self.model.latent_dim, device=DEVICE)
            rids_t = torch.full((G,), int(rid), dtype=torch.long, device=DEVICE)
            gen = self.model.generate(z, rids_t, SEQ_LEN, prefix=None)   # (G,T,4)
        field = gen.cpu().numpy() * self.stats_std + self.stats_mean
        self._field_cache[key] = field
        return field

    def _score_against_field(self, rid, arr, field):
        """Per-grid-step Mahalanobis distance of the trajectory's residual
        features [dx, dy, vx, vy] from the VAE-generated field at the same arc
        position. Returns (scores (SEQ_LEN,), resampled (SEQ_LEN, 2))."""
        tpl = self.route_info["templates"][rid]
        rs = resample_polyline(np.asarray(arr, dtype=float), SEQ_LEN)
        vel = np.gradient(rs, axis=0)
        obs = np.concatenate([rs - tpl, vel], axis=1)        # (T, 4)
        G = field.shape[0]
        mu = field.mean(axis=0)                              # (T, 4)
        reg = 1e-4 * np.eye(4)
        scores = np.empty(SEQ_LEN)
        for t in range(SEQ_LEN):
            X = field[:, t, :] - mu[t]
            C = X.T @ X / max(1, G - 1) + reg
            d = obs[t] - mu[t]
            scores[t] = math.sqrt(max(0.0, float(d @ np.linalg.solve(C, d))))
        return scores, rs

    def _calibrate_route(self, rid, G):
        """Baseline: distribution of per-trajectory MAX scores of the route's
        own (normal) trajectories against the VAE residual field."""
        field = self._residual_field(rid, G)
        maxes = []
        for tid, arr in self.route_info["members"][rid]:
            sc, _ = self._score_against_field(rid, arr, field)
            maxes.append(float(sc.max()))
        if not maxes:
            return {"p95": 0.0, "max": 0.0, "n": 0}
        a = np.asarray(maxes)
        return {"p95": float(np.percentile(a, 95)),
                "max": float(a.max()),
                "n": int(a.size)}

    def _current_threshold(self, rid):
        if self.rb_thr_auto.isChecked():
            stat = self.anom_stats.get(int(rid)) if rid is not None else None
            base = stat["p95"] if (stat is not None and stat["n"] > 0) else 5.0
            return base * float(self.spn_thr_mult.value()), \
                   f"auto: route p95 max-score {base:.2f} x {self.spn_thr_mult.value():.2f}"
        return float(self.spn_thr_m.value()), "manual"

    def _detect_anomalies(self):
        if self.model is None:
            QtWidgets.QMessageBox.information(self, "Anomaly", "Train or load a model first.")
            return
        tid = self.cb_anom.currentData()
        if tid is None:
            return
        tid = int(tid)
        rid = self.tid2rid.get(tid)
        if rid is None:
            QtWidgets.QMessageBox.information(
                self, "Anomaly",
                f"tid {tid} is not assigned to any route (its endpoints don't "
                "match two distinct entries), so there is no template/residual "
                "field to score it against. Re-run 'Load + discover routes' "
                "(more entries / larger match radius) if it should be routed.")
            return
        sel_rid = self._current_rid()
        self.setCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            G = int(self.spn_field_samples.value())
            if rid not in self.anom_stats:
                self.anom_stats[rid] = self._calibrate_route(rid, G)
            stat = self.anom_stats[rid]
            arr = self.trajs[tid]
            field = self._residual_field(rid, G)
            scores_grid, rs = self._score_against_field(rid, arr, field)
            scores = self._scores_to_original(arr, scores_grid)
            recon, _ = self._reconstruct(rid, arr, self.spn_recon_samples.value())
            thr, thr_desc = self._current_threshold(rid)
            anom_grid = scores_grid > thr
            anom = scores > thr
            s, e = self.route_info["routes"][rid]
            i_max = int(np.argmax(scores_grid))
            i_w = int(np.argmax(scores))
            note = ("  [uses the selected route]" if sel_rid == rid
                    else "  [scored on its own route, which differs from the "
                         "currently selected one]")
            self.anom_state = {
                "rid": int(rid), "tid": tid, "arr": arr, "rs": rs,
                "field": field, "recon": recon,
                "scores": scores, "scores_grid": scores_grid,
                "thr": float(thr), "anom": anom, "anom_grid": anom_grid,
                "stat": stat,
            }
            verdict = ("ADMISSIBLE — all residual variations inside the VAE "
                       f"field (max score {scores_grid.max():.2f} <= thr {thr:.2f})"
                       if not anom_grid.any()
                       else f"ANOMALOUS — {int(anom_grid.sum())}/{SEQ_LEN} grid steps "
                            f"(and {int(anom.sum())}/{len(scores)} waypoints) outside "
                            f"the VAE field (score > {thr:.2f})")
            self.lbl_anom.setText(
                f"tid {tid} | E{s}\u2192E{e}{note}\n"
                f"calibration ({stat['n']} route trajs, max score each): "
                f"p95={stat['p95']:.2f}, max={stat['max']:.2f}\n"
                f"threshold = {thr:.2f} ({thr_desc}) | field: G={G} prior samples\n"
                f"max score = {scores_grid.max():.2f} @ grid step {i_max} "
                f"(waypoint {i_w} at {arr[i_w][0]:.2f}, {arr[i_w][1]:.2f})\n"
                f"{verdict}")
            self._draw()
            self._draw_anomaly_strip()
            self.statusBar().showMessage(
                f"Anomaly: tid {tid} max score {scores_grid.max():.2f} "
                f"(thr {thr:.2f}), {int(anom_grid.sum())} anomalous steps.", 8000)
        except Exception:
            QtWidgets.QMessageBox.critical(self, "Anomaly", traceback.format_exc())
        finally:
            self.setCursor(QtCore.Qt.CursorShape.ArrowCursor)

    def _score_all_route(self):
        if self.model is None:
            QtWidgets.QMessageBox.information(self, "Anomaly", "Train or load a model first.")
            return
        rid = self._current_rid()
        if rid is None:
            return
        self.setCursor(QtCore.Qt.CursorShape.WaitCursor)
        rows = []
        try:
            G = int(self.spn_field_samples.value())
            field = self._residual_field(rid, G)
            if rid not in self.anom_stats:
                self.anom_stats[rid] = self._calibrate_route(rid, G)
            thr, _ = self._current_threshold(rid)
            for tid, arr in self.route_info["members"][rid]:
                sc, _ = self._score_against_field(rid, arr, field)
                rows.append((int(tid), float(sc.max()),
                             float(np.percentile(sc, 95)), int((sc > thr).sum())))
            rows.sort(key=lambda r: -r[1])
        except Exception:
            QtWidgets.QMessageBox.critical(self, "Anomaly", traceback.format_exc())
            self.setCursor(QtCore.Qt.CursorShape.ArrowCursor)
            return
        self.tbl_anom.setRowCount(len(rows))
        for r, row in enumerate(rows):
            vals = [str(row[0]), f"{row[1]:.2f}", f"{row[2]:.2f}", str(row[3]),
                    "ANOM" if row[3] else "ok"]
            for c, v in enumerate(vals):
                self.tbl_anom.setItem(r, c, QtWidgets.QTableWidgetItem(v))
        self.setCursor(QtCore.Qt.CursorShape.ArrowCursor)
        if rows:  # auto-analyze the worst trajectory on the map
            i = self.cb_anom.findData(rows[0][0])
            if i >= 0:
                self.cb_anom.setCurrentIndex(i)
                self._detect_anomalies()
            s, e = self.route_info["routes"][rid]
            self.statusBar().showMessage(
                f"Scored {len(rows)} trajectories of E{s}\u2192E{e} "
                f"(worst: tid {rows[0][0]}, max score {rows[0][1]:.2f})", 8000)

    def _draw_anomaly_strip(self):
        axh, axl = self.ax_strip_heat, self.ax_strip_line
        axh.clear()
        axl.clear()
        st = self.anom_state
        if st is None:
            axl.set_title("no analysis yet")
            self.canvas_strip.draw()
            return
        sc = st["scores_grid"]
        n = len(sc)
        vmax = max(float(st["thr"]) * 1.5, float(sc.max()), 1e-6)
        axh.pcolormesh(np.arange(n + 1), [0.0, 1.0], sc[np.newaxis, :],
                       cmap="magma", vmin=0.0, vmax=vmax, shading="flat")
        axh.set_yticks([])
        axh.set_xticks([])
        axh.set_xlim(0, n)
        axh.set_title("anomaly score (Mahalanobis vs VAE field)")
        axl.plot(np.arange(n), sc, color="tab:blue", lw=1.2)
        axl.axhline(st["thr"], color="red", ls="--", lw=1.2,
                    label=f"threshold {st['thr']:.2f}")
        if st["anom_grid"].any():
            ai = np.where(st["anom_grid"])[0]
            axl.fill_between(ai, st["thr"], sc[ai], color="red", alpha=0.4)
            axl.scatter(ai, sc[ai], color="red", s=16, zorder=5)
        axl.set_xlabel(f"resampled grid step (0..{SEQ_LEN - 1})")
        axl.set_ylabel("score")
        axl.legend(fontsize=7, loc="upper left")
        self.canvas_strip.draw()


    def _refresh_exemplar_combo(self):
        cur = self.cb_exemplar.currentText()
        self.cb_exemplar.blockSignals(True)
        self.cb_exemplar.clear()
        self.cb_exemplar.addItem("\u2014 none (prior) \u2014", None)
        rid = self._current_rid()
        if self.route_info is not None and rid is not None:
            for tid, _ in self.route_info["members"][rid]:
                self.cb_exemplar.addItem(f"tid {tid}", int(tid))
        self.cb_exemplar.blockSignals(False)
        idx = self.cb_exemplar.findText(cur)
        self.cb_exemplar.setCurrentIndex(max(0, idx))

    def _route_changed(self, _idx):
        self.gen_trajs = None
        self.exemplar_tid = None
        self.anchor = None
        self._refresh_exemplar_combo()
        self._refresh_anom_combo()
        self._enable_generation(self.model is not None)
        self._draw()

    # ---------------- small handlers ----------------
    def _anchor_mode_changed(self, _v=None):
        self.anchor_mode = ("click" if self.rb_click.isChecked()
                            else "exemplar" if self.rb_exemplar.isChecked()
                            else "entry")
        self._draw()

    def _prefix_changed(self, v):
        self.lbl_prefix.setText(str(v))

    def _on_map_click(self, ev):
        if ev.x is None or ev.button != 1:
            return
        wx, wy = self.ax_main.transData.inverted().transform((ev.x, ev.y))
        if self.use_bev and self.bev_img is not None:
            wx, wy = occupancy_to_world(wx, wy)
        self.clicked_anchor = np.array([float(wx), float(wy)])
        self.rb_click.setChecked(True)
        self._draw()
        self.statusBar().showMessage(f"Anchor set: ({wx:.2f}, {wy:.2f})", 4000)

    # ---------------- BEV (player-style: ts-matched image + projection) ----------------
    def _bev_available_ts(self):
        return sorted(bev_lookup.keys())

    def _pick_bev_ts(self):
        ts = self._bev_available_ts()
        if not ts:
            return None
        cur = self.cb_bev_ts.currentData()
        if cur is not None:
            return int(cur)
        # default: nearest to the median source timestamp (frame-based data)
        if self.frame_ts:
            vals = np.asarray([t for t in self.frame_ts if t is not None], dtype=float)
            if len(vals):
                target = float(np.median(vals))
                keys = np.asarray(ts, dtype=np.float64)
                return int(ts[int(np.argmin(np.abs(keys - target)))])
        return ts[0]

    def _load_bev_image(self, ts):
        keys = np.asarray(sorted(bev_lookup.keys()), dtype=np.int64)
        ts = int(ts)
        if ts not in bev_lookup:                      # nearest, like the player
            ts = int(keys[np.argmin(np.abs(keys - ts))])
        path = os.path.join(BEV_FOLDER, bev_lookup[ts])
        try:
            if cv2 is not None:
                img = cv2.imread(path)
                return (cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        if img is not None else None), ts
            img = mpimg.imread(path)
            return (img if img is not None else None), ts
        except Exception:
            return None, ts

    def _load_bev(self, _checked=None):
        self.use_bev = self.chk_bev.isChecked()
        cur = self.cb_bev_ts.currentData()
        self.cb_bev_ts.blockSignals(True)
        self.cb_bev_ts.clear()
        for t in self._bev_available_ts():
            self.cb_bev_ts.addItem(f"ts {t}", int(t))
        if cur is not None:
            i = self.cb_bev_ts.findData(int(cur))
            if i >= 0:
                self.cb_bev_ts.setCurrentIndex(i)
        self.cb_bev_ts.setEnabled(self.use_bev and self.cb_bev_ts.count() > 0)
        self.cb_bev_ts.blockSignals(False)
        if self.use_bev:
            ts = self._pick_bev_ts()
            if ts is not None:
                self.bev_img, self.bev_img_ts = self._load_bev_image(ts)
        else:
            self.bev_img = None
            self.bev_img_ts = None
        if self.use_bev:
            if get_projection() is None:
                self.statusBar().showMessage(
                    "BEV ON but occupancy projection missing - trajectories are NOT "
                    "aligned to the image (world coords shown).", 10000)
            else:
                self.statusBar().showMessage(
                    f"BEV on: ts={self.bev_img_ts}, projection loaded.", 5000)
        self._draw()

    def _bev_ts_changed(self, _idx):
        if not self.chk_bev.isChecked():
            return
        cur = self.cb_bev_ts.currentData()
        if cur is None:
            return
        img, used = self._load_bev_image(int(cur))
        if img is not None:
            self.bev_img = img
            self.bev_img_ts = used
        self._draw()

    def _bev_sanity_warning(self):
        """With P loaded, trajectory points must project onto the BEV image;
        if they don't, the projection file / config is misconfigured."""
        if get_projection() is None:
            return ("occupancy projection NOT loaded - no coordinate transform; "
                    "trajectories are in world coords and NOT aligned to the BEV image")
        if self.bev_img is None or not self.trajs:
            return None
        h, w = self.bev_img.shape[:2]
        pts = np.vstack(list(self.trajs.values()))
        step = max(1, len(pts) // 500)
        uv = np.array([world_to_occupancy(float(x), float(y)) for x, y in pts[::step]])
        inside = float(np.mean((uv[:, 0] >= -0.1 * w) & (uv[:, 0] <= 1.1 * w)
                               & (uv[:, 1] >= -0.1 * h) & (uv[:, 1] <= 1.1 * h)))
        if inside < 0.5:
            return (f"only {inside:.0%} of trajectory points project inside the BEV "
                    f"image - check mvp-config.json / occupancy projection file")
        return None


    def _info_text(self):
        if self.route_info is None:
            return "No routes."
        lines = [f"Entries: {len(self.entry_centers)}", ""]
        for rid in sorted(self.route_info["routes"].keys()):
            s, e = self.route_info["routes"][rid]
            n = len(self.route_info["members"][rid])
            tpl = self.route_info["templates"][rid]
            length = float(np.linalg.norm(np.diff(tpl, axis=0), axis=1).sum())
            lines.append(f"E{s}\u2192E{e}: {n} trajs, template {length:.1f} m")
        if self.dataset is not None:
            lines.append("")
            lines.append(f"Dataset: {len(self.dataset)} samples x {SEQ_LEN} steps")
        return "\n".join(lines)

    # ---------------- training ----------------
    def _on_train(self):
        if self.dataset is None or self.route_info is None:
            QtWidgets.QMessageBox.information(self, "Train", "Discover routes first.")
            return
        cfg = {"epochs": self.spn_epochs.value(),
               "batch_size": self.spn_batch.value(),
               "hidden": self.spn_hidden.value(),
               "latent": self.spn_latent.value(),
               "emb": EMB_DIM,
               "beta": float(self.spn_beta.value()),
               "lr": float(self.spn_lr.value()),
               "seed": self.spn_seed.value()}
        n_routes = len(self.route_info["templates"])
        self.pbar.setRange(0, cfg["epochs"])
        self.pbar.setValue(0)
        self.btn_train.setEnabled(False)
        self._worker = TrainWorker(self.dataset, n_routes, cfg, self)
        self._worker.progress.connect(self._train_progress)
        self._worker.finished_ok.connect(self._train_done)
        self._worker.failed.connect(self._train_failed)
        self._worker.start()

    def _train_progress(self, epoch, loss):
        self.pbar.setValue(epoch)
        self.lbl_loss.setText(f"epoch {epoch}  loss={loss:.4f}")

    def _train_done(self, model):
        self.model = model
        self.btn_train.setEnabled(True)
        self._enable_generation(True)
        self.statusBar().showMessage("Training complete.", 5000)
        self.generate()

    def _train_failed(self, msg):
        self.btn_train.setEnabled(True)
        self.pbar.setRange(0, 1)
        self.pbar.setValue(0)
        QtWidgets.QMessageBox.critical(self, "Training failed", msg)

    # ---------------- generation (guided) ----------------
    def _resolve_anchor(self, rid, exemplar_tid):
        if self.anchor_mode == "click" and self.clicked_anchor is not None:
            return self.clicked_anchor.copy()
        if self.anchor_mode == "exemplar" and exemplar_tid is not None \
                and exemplar_tid in self.trajs:
            arr = np.asarray(self.trajs[exemplar_tid], dtype=float)
            return arr[0].copy()
        s, e = self.route_info["routes"][rid]
        return self.entry_centers[s].copy()

    def generate(self):
        if self.model is None or self.route_info is None:
            return
        rid = self._current_rid()
        if rid is None:
            return
        tpl = self.route_info["templates"][rid]
        if tpl.shape[0] != SEQ_LEN:
            self.timer.stop()
            QtWidgets.QMessageBox.warning(
                self, "SEQ_LEN mismatch",
                f"Templates were built with SEQ_LEN={tpl.shape[0]} but the current "
                f"SEQ_LEN is {SEQ_LEN}. Re-run 'Load + discover routes' (and retrain, "
                f"or load a matching model) after changing SEQ_LEN.")
            return
        mean = ResidualDataset._as_feature_vec(self.stats_mean, "stats_mean")
        std = ResidualDataset._as_feature_vec(self.stats_std, "stats_std")
        if self.stats_std is None:
            return
        self.model.eval()
        seed = self.spn_seed.value()
        torch.manual_seed(seed)
        if DEVICE == "cuda":
            torch.cuda.manual_seed_all(seed)
        B = max(1, self.spn_nsamp.value())
        temp = float(self.spn_temp.value())
        k = int(self.sld_prefix.value())
        exemplar_tid = self.cb_exemplar.currentData()
        device = DEVICE
        rids_t = torch.full((B,), int(rid), dtype=torch.long, device=device)
        prefix = None
        with torch.no_grad():
            if exemplar_tid is not None and self.dataset is not None:
                try:  # [A6] posterior of the exemplar
                    ex = torch.from_numpy(
                        self.dataset.feature_of(int(exemplar_tid))
                    ).unsqueeze(0).to(device)                     # (1, T, F)
                    mu, logvar = self.model.encode(ex)            # (1, L)
                    eps = torch.randn(B, self.model.latent_dim, device=device)
                    z = (mu.repeat(B, 1)
                         + temp * torch.exp(0.5 * logvar).repeat(B, 1) * eps)
                    if k >= 1:
                        prefix = ex.repeat(B, 1, 1)[:, :k, :]
                except Exception:
                    exemplar_tid = None
            if exemplar_tid is None:
                z = torch.randn(B, self.model.latent_dim, device=device) * temp
                if k >= 1:  # guide along the template itself
                    tpl_np = self.route_info["templates"][rid]
                    vel_np = np.gradient(tpl_np, axis=0)
                    feat_np = np.concatenate([tpl_np, vel_np], axis=1)
                    feat = torch.from_numpy(
                        ((feat_np - mean) / std).astype(np.float32)).to(device)
                    prefix = feat.unsqueeze(0).repeat(B, 1, 1)[:, :k, :]
            gen = self.model.generate(z, rids_t, SEQ_LEN, prefix)  # (B, T, F)
        gen_np = gen.cpu().numpy()
        res_xy = (gen_np * std + mean)[..., :2]
        tpl = self.route_info["templates"][rid]
        trajs = tpl[None, :, :] + res_xy
        anchor = self._resolve_anchor(rid, exemplar_tid)           # [A4]
        trajs += (anchor - trajs[:, 0, :])[:, None, :]
        self.gen_trajs = trajs
        self.gen_rid = int(rid)
        self.anchor = anchor
        self.exemplar_tid = exemplar_tid
        self.sld_play.setValue(SEQ_LEN - 1)
        self._enable_generation(True)
        self._draw()
        s, e = self.route_info["routes"][rid]
        self.statusBar().showMessage(
            f"Generated {B} trajectory(ies) for E{s}\u2192E{e} (k={k}, T={temp:.1f})",
            6000)

    def _reroll(self):
        self.spn_seed.setValue((self.spn_seed.value() + 1) % 1000000)
        self.generate()

    def _enable_generation(self, b):
        self.btn_gen.setEnabled(b)
        self.btn_reroll.setEnabled(b)
        self.btn_play.setEnabled(b and self.gen_trajs is not None)
        self.sld_play.setEnabled(b and self.gen_trajs is not None)

    # ---------------- playback ----------------
    def _toggle_play(self):
        if self.gen_trajs is None:
            return
        if self.timer.isActive():
            self.timer.stop()
            self.btn_play.setText("Play")
        else:
            if self.sld_play.value() >= SEQ_LEN - 1:
                self.sld_play.setValue(0)
            self.btn_play.setText("Pause")
            self.timer.start()

    def _tick_play(self):
        v = self.sld_play.value() + 1
        if v >= SEQ_LEN:
            v = SEQ_LEN - 1
        self.sld_play.setValue(v)
        if v >= SEQ_LEN - 1:
            self.timer.stop()
            self.btn_play.setText("Play")

    def _play_slider_changed(self, v):
        if self.gen_trajs is not None:
            self._draw(play_cut=v)
        self._update_play_label()

    def _update_play_label(self):
        if self.gen_trajs is None:
            self.lbl_play.setText("")
            return
        v = int(self.sld_play.value())
        g = self.gen_trajs[0][v]
        self.lbl_play.setText(f"t={v}/{SEQ_LEN - 1}  ({g[0]:.1f}, {g[1]:.1f})")

    # ---------------- drawing ----------------
    def _draw(self, play_cut=None):
        ax = self.ax_main
        ax.clear()
        bev_on = self.use_bev and self.bev_img is not None
        if bev_on:
            h, w = self.bev_img.shape[:2]
            ax.imshow(self.bev_img, extent=(0, w, h, 0), zorder=0)
            ax.set_xlim(0, w)
            ax.set_ylim(h, 0)
            ax.grid(False)
            warn = self._bev_sanity_warning()
            if warn:
                ax.text(0.5, 0.03, warn, transform=ax.transAxes, ha="center",
                        va="bottom", color="red", fontsize=8,
                        bbox=dict(boxstyle="round,pad=0.3", fc="black", alpha=0.6))
        else:
            if self.trajs:
                pts = np.vstack(list(self.trajs.values()))
            elif self.entry_centers is not None:
                pts = self.entry_centers
            else:
                pts = np.zeros((1, 2))
            xmin, ymin = pts.min(axis=0)
            xmax, ymax = pts.max(axis=0)
            pad_x = 0.05 * (xmax - xmin + 1e-9)
            pad_y = 0.05 * (ymax - ymin + 1e-9)
            ax.set_xlim(xmin - pad_x, xmax + pad_x)
            ax.set_ylim(ymin - pad_y, ymax + pad_y)
            ax.grid(True, alpha=0.3)
        ax.set_aspect("equal")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")

        if self.route_info is None:
            ax.set_title("No data loaded")
            self.canvas_main.draw()
            return

        def V(p):
            x, y = p
            if bev_on:
                return world_to_occupancy(x, y)
            return x, y

        # topology overlay (player look)
        if self.zone_polys:
            for zid, poly in sorted(self.zone_polys.items()):
                poly = np.asarray(poly)
                q = np.array([V(xy) for xy in np.vstack([poly, poly[0]])])
                ax.plot(q[:, 0], q[:, 1], color="deepskyblue", lw=1.0,
                        ls="--", alpha=0.5, zorder=1)
        if self.intersection_poly is not None and len(self.intersection_poly) >= 3:
            poly = np.asarray(self.intersection_poly)
            q = np.array([V(xy) for xy in np.vstack([poly, poly[0]])])
            ax.fill(q[:, 0], q[:, 1], color="gold", alpha=0.15, zorder=1)
            ax.plot(q[:, 0], q[:, 1], color="gold", lw=2.0, zorder=2)

        # entries
        colors = plt.cm.tab10.colors
        for cid, (center, w, h, ang) in enumerate(self.entry_ellipses):
            q = np.array([V(xy) for xy in ellipse_poly(center, w, h, ang)])
            ax.plot(q[:, 0], q[:, 1], color=colors[cid % 10], lw=2, alpha=0.9, zorder=2)
            cx, cy = V(center)
            ax.scatter([cx], [cy], c=[colors[cid % 10]], s=55, edgecolor="k", zorder=5)
            ax.text(cx, cy, f"E{cid}", fontsize=9, ha="center", va="bottom", zorder=6)

        rid = self._current_rid()
        # other templates faintly
        for r, t in self.route_info["templates"].items():
            if r == rid:
                continue
            tp = np.array([V(xy) for xy in t])
            ax.plot(tp[:, 0], tp[:, 1], color="0.75", lw=1.0, alpha=0.6, zorder=1)
        if rid is not None:
            tpl = self.route_info["templates"][rid]
            tp = np.array([V(xy) for xy in tpl])
            ax.plot(tp[:, 0], tp[:, 1], color="purple", lw=2.0, ls="--",
                    alpha=0.9, zorder=3, label="route template")
            for tid, arr in self.route_info["members"][rid][:12]:
                m = np.array([V(xy) for xy in arr])
                ax.plot(m[:, 0], m[:, 1], color="tab:gray", lw=0.8,
                        alpha=0.45, zorder=2)
            if self.exemplar_tid is not None and self.exemplar_tid in self.trajs:
                m = np.array([V(xy) for xy in self.trajs[self.exemplar_tid]])
                ax.plot(m[:, 0], m[:, 1], color="tab:green", lw=1.5,
                        alpha=0.9, zorder=3, label=f"exemplar {self.exemplar_tid}")

        # generated fan
        if self.gen_trajs is not None:
            B = self.gen_trajs.shape[0]
            cut = SEQ_LEN - 1 if play_cut is None else int(play_cut)
            for i in range(B):
                g = np.array([V(xy) for xy in self.gen_trajs[i]])
                if i == 0:
                    ax.plot(g[:cut + 1, 0], g[:cut + 1, 1], color="red", lw=2.5,
                            alpha=0.95, zorder=4, label="generated (primary)")
                    if cut < SEQ_LEN - 1:
                        ax.plot(g[cut:, 0], g[cut:, 1], color="red", lw=1.0,
                                alpha=0.35, ls=":", zorder=3)
                    ax.scatter([g[cut, 0]], [g[cut, 1]], c="yellow",
                               edgecolor="k", s=70, zorder=6)
                    ax.annotate("", xy=g[-1], xytext=g[-6],
                                arrowprops=dict(arrowstyle="->", color="red", lw=2),
                                zorder=5)
                else:
                    ax.plot(g[:, 0], g[:, 1], color="orange", lw=1.2,
                            alpha=0.30, zorder=3)
            if self.anchor is not None:
                ax_, ay_ = V(self.anchor)
                ax.scatter([ax_], [ay_], marker="*", s=180, c="yellow",
                           edgecolor="k", zorder=7, label="anchor")
        # anomaly overlay: VAE field fan + score-colored observed line +
        # deviation arrows at anomalous grid steps. Drawn for the analyzed
        # trajectory's OWN route, independent of the currently selected one.
        if self.anom_state is not None:
            st = self.anom_state
            atpl = self.route_info["templates"][st["rid"]]
            # (a) fan of trajectories the model considers normal (field subset)
            nfan = min(12, st["field"].shape[0])
            for j in range(nfan):
                p = np.array([V(xy) for xy in atpl + st["field"][j, :, :2]])
                ax.plot(p[:, 0], p[:, 1], color="0.75", lw=0.6, alpha=0.35, zorder=2)
            # (b) observed trajectory, line colored by per-waypoint score
            a = st["arr"]
            sc = st["scores"]
            vmax = max(float(st["thr"]) * 1.5, float(sc.max()), 1e-6)
            if len(a) >= 2:
                segs = np.stack([a[:-1], a[1:]], axis=1)
                lc = LineCollection(segs, cmap="coolwarm",
                                    norm=Normalize(vmin=0.0, vmax=vmax))
                lc.set_array((sc[:-1] + sc[1:]) / 2.0)
                lc.set_linewidth(1.8)
                ax.add_collection(lc)
            # (c) model's best-guess reconstruction (dashed)
            r = np.array([V(xy) for xy in st["recon"]])
            ax.plot(r[:, 0], r[:, 1], color="cyan", ls="--", lw=1.6, zorder=4,
                    label="MAP reconstruction")
            # (d) deviation arrows at anomalous grid steps: template -> observed
            if st["anom_grid"].any():
                ai = np.where(st["anom_grid"])[0]
                tp = np.array([V(xy) for xy in atpl])
                rp = np.array([V(xy) for xy in st["rs"]])
                for i in ai:
                    ax.annotate("", xy=rp[i], xytext=tp[i],
                                arrowprops=dict(arrowstyle="-|>", color="red",
                                                lw=1.2, alpha=0.9),
                                zorder=6)
                ax.scatter(rp[ai, 0], rp[ai, 1], s=18, facecolors="none",
                           edgecolors="red", linewidths=1.0, zorder=6,
                           label="off VAE field (deviation)")
            ax.plot([], [], color="0.75", lw=0.6, alpha=0.6,
                    label="VAE field (normal variation)")
            ax.plot([], [], color="tab:red", lw=1.8,
                    label=f"tid {st['tid']} (color = score)")
        ax.legend(loc="best", fontsize=8)
        self.canvas_main.draw()
        self._update_play_label()

    # ---------------- model files ----------------
    def _save_model(self):
        if self.model is None or self.route_info is None or self.dataset is None:
            QtWidgets.QMessageBox.information(self, "Save", "Train or load a model first.")
            return
        default = f"gen_vae_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pt"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save model", default, "PyTorch (*.pt)")
        if not path:
            return
        d = os.path.dirname(os.path.abspath(path))
        if d:
            os.makedirs(d, exist_ok=True)
        obj = {
            "model": self.model.state_dict(),
            "templates": self.route_info["templates"],
            "routes": {int(k): tuple(v) for k, v in self.route_info["routes"].items()},
            "members": {int(rid): [int(t) for t, _ in lst]
                        for rid, lst in self.route_info["members"].items()},
            "entry_centers": self.entry_centers,
            "entry_ellipses": np.array(
                [[e[0][0], e[0][1], e[1], e[2], e[3]] for e in self.entry_ellipses]),
            "mean": self.stats_mean,
            "std": self.stats_std,
            "config": {"latent": self.model.latent_dim,
                       "hidden": self.spn_hidden.value(),
                       "emb": EMB_DIM,
                       "feat_dim": 4},
        }
        torch.save(obj, path)
        self.statusBar().showMessage(f"Saved {path}", 5000)

    def _load_model(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load model", "", "PyTorch (*.pt)")
        if not path:
            return
        # [A2] weights_only=False: checkpoint contains numpy arrays
        obj = torch.load(path, map_location=DEVICE, weights_only=False)
        cfg = obj["config"]
        n_routes = len(obj["templates"])
        self.model = LSTMVAE(n_routes, latent_dim=int(cfg["latent"]),
                             hidden_dim=int(cfg["hidden"]),
                             emb_dim=int(cfg["emb"])).to(DEVICE)
        self.model.load_state_dict(obj["model"])
        self.model.eval()
        self._field_cache = {}
        self.anom_stats = {}
        templates = {int(k): np.asarray(v, dtype=np.float64)
                     for k, v in obj["templates"].items()}
        routes = {int(k): (int(v[0]), int(v[1]))
                  for k, v in obj["routes"].items()}
        members = {}
        for rid, tids in obj["members"].items():
            rid = int(rid)
            members[rid] = [(int(t), self.trajs[int(t)])
                            for t in tids if int(t) in self.trajs]
        self.route_info = {
            "entry_centers": np.asarray(obj["entry_centers"], dtype=np.float64),
            "entry_ellipses": [((float(r[0]), float(r[1])), float(r[2]),
                                float(r[3]), float(r[4]))
                               for r in obj["entry_ellipses"]],
            "routes": routes,
            "members": members,
            "templates": templates,
        }
        self.entry_centers = self.route_info["entry_centers"]
        self.entry_ellipses = self.route_info["entry_ellipses"]
        self.tid2rid = {tid: rid for rid, lst in members.items()
                        for tid, _ in lst}
        try:
            self.dataset = ResidualDataset(members, templates)
            self.dataset.set_stats(obj["mean"], obj["std"])
        except Exception:
            self.dataset = None
        self.stats_mean = np.asarray(obj["mean"], dtype=np.float64)
        self.stats_std = np.asarray(obj["std"], dtype=np.float64)
        self.intersection_poly = None
        self.zone_polys = {}
        self.gen_trajs = None
        self.anchor = None
        self.clicked_anchor = None
        self.exemplar_tid = None
        self._refresh_route_combo()
        self._enable_generation(True)
        self._draw()
        self.lbl_info.setText(self._info_text())
        self.statusBar().showMessage(
            f"Loaded {path} (model stats applied to current data)", 6000)

    # ---------------- export ----------------
    def _export_traj(self):
        if self.gen_trajs is None or self.gen_rid is None:
            QtWidgets.QMessageBox.information(self, "Export", "Generate first.")
            return
        s, e = self.route_info["routes"][self.gen_rid]
        default = f"gen_E{s}_E{e}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export trajectories", default, "JSON (*.json)")
        if not path:
            return
        out = {}
        for i, g in enumerate(self.gen_trajs):
            out[f"gen_{i}"] = [[round(float(x), 3), round(float(y), 3)]
                               for x, y in g]
        with open(path, "w") as f:
            json.dump(out, f, indent=2)
        self.statusBar().showMessage(
            f"Exported {len(out)} trajectories to {path} "
            "(readable by trajectory_player.load_trajectories)", 8000)


# ==========================================================
def main():
    parser = argparse.ArgumentParser(
        description="Guided trajectory reconstruction (LSTM VAE + PyQt6)")
    parser.add_argument("--data", type=str, default=DEFAULT_DATA_PATH,
                        help="Path to trajectories JSON")
    parser.add_argument("--gui", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    w = GenWindow(args.data)
    w.resize(1500, 950)
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
