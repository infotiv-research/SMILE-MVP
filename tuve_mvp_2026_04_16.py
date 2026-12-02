# ==========================================================
# TUVE MVP 
# ==========================================================
import sys, os, json, math, pickle
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# Scenario replay is deliberately isolated from the ordinary MVP viewer;
# the default invocation below is unchanged.
if "--scenario" in sys.argv:
    sys.argv.remove("--scenario")
    from scenario_replay_viewer import run as run_scenario_replay_viewer
    sys.exit(run_scenario_replay_viewer())

from PyQt6.QtCore import QTimer, Qt
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QSlider, QLabel, QComboBox, QGridLayout, QScrollArea
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse

from trajectory_player import MLModel
from safety_framework import (
    SceneContext, Supervisor, SupervisorManager, SupervisorResult,
    BBoxUncertaintySupervisor, TrajectoryUncertaintySupervisor,
    RouteUncertaintySupervisor, ManeuverUncertaintySupervisor,
    DecisionEngine,
)

# ==========================================================
# CONFIG
# ==========================================================
CONFIG_FILE = "mvp-config.json"
with open(CONFIG_FILE) as _f:
    CFG = json.load(_f)

DATA_ROOT = Path(CFG["paths"]["dataset_root"])
EXTRA = CFG["extra_paths"]

MASK_FOLDER        = str(DATA_ROOT / EXTRA["mask_folder"])
SAVE_PATH          = str(DATA_ROOT / CFG["paths"]["save_path"])
PRED_PATH          = str(DATA_ROOT / EXTRA["predictions"])
OOD_ROOT           = str(DATA_ROOT / CFG["paths"]["ood_root"])
CAMERA_LOOKUP_PATH = str(DATA_ROOT / CFG["paths"]["camera_lookup_table"])
OCCUPANCY_PATH     = str(DATA_ROOT / EXTRA["occupancy_projection"])
PATH_DB            = str(DATA_ROOT / EXTRA["robot_paths"])
MODEL_PATH         = str(EXTRA["model_path"])

OOD_CACHE = {}

MODEL = MLModel.load(MODEL_PATH)
ENTRY_ELLIPSES = MODEL.entry_ellipses


def load_scenario_polygon(path):
    with open(path) as f:
        return np.asarray(json.load(f)["polygon_image_px"], dtype=float)


SCENARIO_PATHS = CFG["scenario_paths"]
INTERSECTION_AREA_PX    = load_scenario_polygon(Path(SCENARIO_PATHS["intersection_area"]))
ROBOT_OPERATING_AREA_PX = load_scenario_polygon(Path(SCENARIO_PATHS["robot_operating_area"]))

# ==========================================================
# SAFETY POLICY
# ==========================================================
TRUST_TARGET = 0.85
TRUST_UNSAFE = 0.25
FAIL_TTC_SEC = 2.0
TTC_HORIZON_BASE = 4.0
INTERSECTION_LOOKAHEAD_SEC = 15.0
# TTC decision thresholds (s) - overridable via mvp-config.json:
#     "ttc_alert_sec": 5.0,   # nearest-forklift TTC below this -> ALERT (unconditional)
#     "ttc_avoid_sec": 3.0    # ahead-route TTC below this     -> AVOID_LEFT
TTC_ALERT_SEC = float(CFG.get("ttc_alert_sec", 5.0))
TTC_AVOID_SEC = float(CFG.get("ttc_avoid_sec", 3.0))
# Intersection entry gate (see MVPViewer.intersection_entry_check):
#     "intersection_entry_margin_sec": 1.0
INTERSECTION_ENTRY_MARGIN_SEC = float(CFG.get("intersection_entry_margin_sec", 1.0))
INTERSECTION_ENTRY_SAMPLE_PX = 5.0    # route sampling step for entry/exit detection
INTERSECTION_AREA_SAMPLE_S = 0.25     # forklift presence sampling step (s)


def safety_policy(trust):
    factor = min(1.0, max(0.0, TRUST_TARGET - trust) / max(1e-6, TRUST_TARGET - TRUST_UNSAFE))
    threshold = (1.0 - factor) * TRUST_TARGET
    return {
        "ttc_horizon": TTC_HORIZON_BASE * (1.0 + factor),
        "risk_threshold": threshold,
        "topology_threshold": threshold,
    }


def trust_levels():
    span = TRUST_TARGET - TRUST_UNSAFE
    return {"warning": TRUST_UNSAFE + span / 2.0, "normal": TRUST_TARGET - span / 4.0}

# ==========================================================
# STATIC DATA
# ==========================================================
CACHE_FILE = "tuve_cache.pkl"

mask_lookup = {}
for f in os.listdir(MASK_FOLDER):
    if f.lower().endswith(".jpg"):
        try:
            mask_lookup[int(Path(f).stem)] = f
        except ValueError:
            pass

with open(CAMERA_LOOKUP_PATH, "rb") as f:
    lookup_table = pickle.load(f)

with open(OCCUPANCY_PATH, "rb") as f:
    occ_proj = pickle.load(f)
P = np.asarray(occ_proj["P"], dtype=np.float64)
K = np.asarray(occ_proj["K"], dtype=np.float64)   # kept for API; unused here
R = np.asarray(occ_proj["R"], dtype=np.float64)   # kept for API; unused here
t = np.asarray(occ_proj["t"], dtype=np.float64).reshape(3, 1)  # kept for API

# ==========================================================
# HELPERS
# ==========================================================
def world_to_occupancy(wx, wy):
    uvw = (P @ np.array([[wx], [wy], [0.0], [1.0]])).ravel()
    return float(uvw[0] / uvw[2]), float(uvw[1] / uvw[2])


def heading_from_velocity(vx, vy):
    if math.hypot(vx, vy) < 1e-6:
        return 0.0
    return math.degrees(math.atan2(vy, vx))


def getcamid(pos):
    return list(lookup_table.get((int(pos[0]), int(pos[1])), {}).keys())


def normalize_cam_id(cam):
    if isinstance(cam, (list, tuple)):
        return str(cam[0]) if cam else None
    return str(cam) if cam else None


def get_occ_center(obj):
    c = obj.get("occ_center")
    if c is None:
        c = world_to_occupancy(*obj["center_world"])
        obj["occ_center"] = c
    return c


def point_in_polygon(point, poly):
    x, y = point
    inside, j = False, len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def make_rotated_bbox(cx, cy, width, length, angle_deg):
    hw, hl = width * 0.5, length * 0.5
    pts = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw], [-hl, -hw]])
    a = np.deg2rad(angle_deg)
    Rm = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pts = pts @ Rm.T
    pts[:, 0] += cx
    pts[:, 1] += cy
    return pts


def world_poly_to_occ(poly):
    if poly is None:
        return None
    return np.asarray([world_to_occupancy(float(x), float(y)) for x, y in np.asarray(poly)])


def load_ood(cam_id):
    cam_id = str(cam_id)
    cached = OOD_CACHE.get(cam_id)
    if cached is not None:
        return cached
    npz = Path(OOD_ROOT) / cam_id / "ood_score.npz"
    if not npz.exists():
        result = ({}, np.empty(0, dtype=np.int64))
    else:
        dtype = np.dtype([("id", np.uint64), ("ood_score", np.float32), ("pred", np.uint8)])
        arr = np.fromfile(npz, dtype=dtype)
        result = ({int(i): (float(s), bool(p)) for i, s, p in arr},
                  arr["id"].astype(np.int64))
    OOD_CACHE[cam_id] = result
    return result

# ==========================================================
# DATA ADAPTORS
# ==========================================================
def build_track_cache(tracks):
    track_unc, track_hist, bbox_stats = {}, {}, {}
    for frame_idx, frame in enumerate(tracks):
        ts = frame["timestamp"]
        for obj in frame["objects"]:
            tid = obj["track_id"]
            cx, cy = world_to_occupancy(*obj["center_world"])
            obj["occ_center"] = (cx, cy)
            track_hist.setdefault(tid, []).append((frame_idx, cx, cy))
            poly = np.asarray(obj["polygon"], dtype=float)
            if len(poly) < 3:
                continue
            center = poly.mean(0)
            track_unc.setdefault(tid, []).append({
                "center": center,
                "area": cv2.contourArea(poly.astype(np.float32)),
                "frame": ts,
            })
            a = np.deg2rad(obj["angle"])
            Rm = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
            local = (poly - center) @ Rm.T
            bbox_stats.setdefault(tid, []).append((
                max(0.0, np.ptp(local[:, 0]) - float(obj["bbox_length"])),
                max(0.0, np.ptp(local[:, 1]) - float(obj["bbox_width"])),
            ))
    return track_unc, track_hist, bbox_stats


def load_tracks_auto(path):
    with open(path) as f:
        data = json.load(f)
    if "object_tracks" in data:                      # legacy
        return data["object_tracks"], data.get("uncertainty_boxes"), "legacy"
    if isinstance(data, list) and "object_list" in data[0]:
        return adapt_2026_format(data), None, "2026"
    raise ValueError("Unknown JSON format")


def adapt_2026_format(frames):
    tracks = []
    for frame in frames:
        timestamp = frame.get("time_stamp")
        objects = []
        for obj in frame.get("object_list", []):
            pos = obj.get("position_3d", {})
            vel = obj.get("velocity_3d", {})
            bbox = obj.get("bbox_moving_avg", {})
            heading = obj.get("heading", {})
            angle = heading.get("deg")
            if angle is None:
                angle = heading_from_velocity(float(vel.get("x", 0.0)), float(vel.get("y", 0.0)))
            objects.append({
                "track_id": obj.get("track_id"),
                "timestamp": timestamp,
                "center_world": [float(pos.get("x", 0.0)), float(pos.get("y", 0.0))],
                "velocity_world": [float(vel.get("x", 0.0)), float(vel.get("y", 0.0))],
                "bbox_width": float(bbox.get("width", 0.0)),
                "bbox_length": float(bbox.get("length", 0.0)),
                "polygon": obj.get("associated_polygon", []),
                "angle": float(angle),
            })
        tracks.append({"timestamp": timestamp, "objects": objects})
    return tracks


def estimate_track_uncertainty(frame_idx, track_id):
    """Speed jitter (std/mean over the last 10 fixes, unit-free).

    NOTE: deliberately derives everything from the *current* contents of
    TRACK_HISTORY.  The live dict is shared with the safety framework
    (scene.extra["track_history"]); a precomputed index array built at
    import can go stale if the history is ever trimmed/replaced, which
    previously produced a 1-D-array indexing error in this supervisor."""
    recent = [h for h in TRACK_HISTORY.get(track_id, []) if h[0] <= frame_idx][-10:]
    if len(recent) < 3:
        return 0.0
    pts = np.asarray([(h[1], h[2]) for h in recent])
    speed = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    if len(speed) < 2:
        return 0.0
    mean_speed = float(speed.mean())
    if mean_speed <= 1e-6:
        return 0.0
    return float(np.clip(speed.std() / mean_speed, 0.0, 1.0))

# ==========================================================
# DATA LOAD
# ==========================================================
if Path(CACHE_FILE).exists():
    with open(CACHE_FILE, "rb") as f:
        cache = pickle.load(f)
    tracks = cache["tracks"]
    TRACK_HISTORY, TRACK_UNCERTAINTY, TRACK_BBOX_STATS = cache["history"], cache["unc"], cache["bbox"]
else:
    tracks, _uncertainties, _data_mode = load_tracks_auto(SAVE_PATH)
    TRACK_UNCERTAINTY, TRACK_HISTORY, TRACK_BBOX_STATS = build_track_cache(tracks)
    with open(CACHE_FILE, "wb") as f:
        pickle.dump({"tracks": tracks, "history": TRACK_HISTORY,
                     "unc": TRACK_UNCERTAINTY, "bbox": TRACK_BBOX_STATS}, f)

TRACK_HISTORY_IDX = {tid: np.asarray([h[0] for h in hist], dtype=np.int32)
                     for tid, hist in TRACK_HISTORY.items()}

first_ts = tracks[0]["timestamp"]
mask_file = mask_lookup.get(first_ts)
if mask_file is None:
    # Headless scenario precompute never renders BEV frames; the normal
    # viewer stays strict.
    if os.environ.get("TUVE_HEADLESS_REPLAY") == "1":
        mask0 = np.zeros((600, 1500), dtype=np.uint8)
    else:
        raise RuntimeError(f"No BEV image for timestamp {first_ts}")
else:
    mask0 = cv2.imread(os.path.join(MASK_FOLDER, mask_file), cv2.IMREAD_GRAYSCALE)
H, W = mask0.shape
NUM_FRAMES = len(tracks)

# ==========================================================
# PRECOMPUTED ROUTE + MANEUVER PREDICTIONS
# ==========================================================
with open(PRED_PATH) as f:
    pred_data = json.load(f)

prediction_lookup = {
    frame.get("time_stamp"): {pred["track_id"]: pred for pred in frame.get("predictions", [])}
    for frame in pred_data
}

# ==========================================================
# BBOX UNCERTAINTY MODEL
# ==========================================================
def _ci95_overhang(samples):
    arr = np.asarray(samples)
    return float(np.percentile(arr[:, 0], 95)), float(np.percentile(arr[:, 1], 95))


# 95th-percentile polygon overhang (m) per track, precomputed once:
# uncertainty_bbox() is called for every drawn object every frame.
TRACK_BBOX_CI95 = {tid: _ci95_overhang(s) for tid, s in TRACK_BBOX_STATS.items() if s}


def uncertainty_bbox(track_id):
    """(length, width) 95th-pct CI95 overhang in metres for a track."""
    return TRACK_BBOX_CI95.get(track_id, (0.0, 0.0))


TRACK_BBOX_MODEL = {}
for tid, samples in TRACK_BBOX_STATS.items():
    arr = np.asarray(samples)
    if len(arr) >= 5:
        TRACK_BBOX_MODEL[tid] = {"mean": arr.mean(0), "cov": np.cov(arr.T)}

# ==========================================================
# LOCAL SUPERVISORS
# ==========================================================
class OODSupervisor(Supervisor):
    name, category = "camera_ood", "input_anomaly"

    def evaluate(self, scene):
        alert = scene.extra.get("alert_ood")
        score = float(alert[0]) if alert is not None else 0.0
        flag = bool(alert[1]) if alert is not None else False
        return SupervisorResult(self.name, self.category, score,
                                max(0.0, 1.0 - score), flag,
                                details={"ood_score": score, "ood_flag": flag})


class LegacyTrackUncertaintySupervisor(Supervisor):
    name, category = "track_uncertainty", "uncertainty"

    def evaluate(self, scene):
        score = 0.0
        if scene.active_track_id is not None:
            score = estimate_track_uncertainty(scene.frame_idx, scene.active_track_id)
        return SupervisorResult(self.name, self.category, score,
                                max(0.0, 1.0 - score), flag=(score > 0.7))

# ==========================================================
# CI95 BBOX UNCERTAINTY SUPERVISOR
# ==========================================================
BBX_CI95_CFG = {
    "flag_at": 0.6,      # uncertainty (1 - IoU) at which the target is "too uncertain"
    "min_samples": 10,   # polygon samples for full confidence in the CI95 estimate
}


class CI95BBoxUncertaintySupervisor(Supervisor):
    """Uncertainty of the *target* forklift from its CI95 bounding box.

    The CI95 box is the nominal (mean) bbox expanded by 2x the 95th-
    percentile polygon deviation on each axis - the orange outer box the
    viewer draws.  The nominal box is fully contained in its CI95 box, so

        IoU(nominal, CI95) = A_nominal / A_ci95

    is scale-free: 1.0 means the boxes coincide (zero uncertainty).  The
    reported score is the uncertainty itself,

        score = 1 - IoU      ->  0 = 100 % certain, lower is better.

    Using the IoU instead of the absolute deviation (m) removes the
    saturation at 1.0: the score now measures how much larger the
    uncertainty envelope is *relative to the object itself*."""

    name = "bbox_uncertainty"   # supersedes the framework version downstream
    category = "uncertainty"

    def evaluate(self, scene):
        details = {"target": None, "ci95_overhang_m": None,
                   "iou": None, "n_samples": 0}
        tid = scene.active_track_id
        if tid is None:
            return SupervisorResult(self.name, self.category, 0.0, 1.0, False, details)

        obj = next((o for o in scene.frame.get("objects", [])
                    if o["track_id"] == tid), None)
        if obj is None:
            # target not in this frame: no uncertainty statement to make
            details["target"] = tid
            details["note"] = "target not in frame"
            return SupervisorResult(self.name, self.category, 0.0, 0.5, False, details)

        length = float(obj["bbox_length"])
        width = float(obj["bbox_width"])
        dev_l, dev_w = uncertainty_bbox(tid)          # 95th-pct deviation, m (L/W)
        n_samples = len(TRACK_BBOX_STATS.get(tid, []))

        a_nom = length * width
        a_ci95 = (length + 2.0 * dev_l) * (width + 2.0 * dev_w)
        if a_ci95 <= 1e-9:
            iou = 1.0 if a_nom <= 1e-9 else 0.0       # both degenerate => nothing to say
        else:
            iou = float(np.clip(a_nom / a_ci95, 0.0, 1.0))
        score = 1.0 - iou                              # 0 = 100 % certain

        details.update({
            "target": tid,
            "ci95_overhang_m": [round(dev_l, 3), round(dev_w, 3)],
            "iou": round(iou, 3),
            "n_samples": n_samples,
        })

        # a CI95 built from few samples is itself uncertain
        sample_conf = float(np.clip(n_samples / BBX_CI95_CFG["min_samples"], 0.0, 1.0))
        confidence = float(np.clip((1.0 - score) * (0.5 + 0.5 * sample_conf), 0.0, 1.0))
        flag = bool(score >= BBX_CI95_CFG["flag_at"])   # ⇔ IoU <= 0.4
        return SupervisorResult(self.name, self.category, score, confidence, flag, details)


class TTCStabilitySupervisor(Supervisor):
    """The TTC must not flicker.  N/A <-> value flips or large one-frame
    swings mean the collision estimate is not trustworthy (tracking /
    perception instability) even when the instantaneous value looks safe -
    the supervisor then drags the overall trust down (trustworthiness
    alert: WARNING/DEGRADED) until the estimate stabilizes."""
    name = "ttc_stability"
    category = "perception_anomaly"

    def evaluate(self, scene):
        v = scene.extra.get("viewer")
        hist = list(getattr(v, "ttc_history", ())) if v is not None else []
        jumps = flips = 0
        for a, b in zip(hist[:-1], hist[1:]):
            fa, fb = np.isfinite(a), np.isfinite(b)
            if fa != fb:
                jumps += 1
                flips += 1
            elif fa and abs(a - b) > TTC_FLIK_CFG["jump_s"]:
                jumps += 1
        unstable = (len(hist) >= TTC_FLIK_CFG["min_samples"]
                    and jumps > TTC_FLIK_CFG["max_jumps"])
        score = 0.0
        if unstable:
            score = float(np.clip(0.5 + 0.25 * (jumps - TTC_FLIK_CFG["max_jumps"]),
                                  0.0, 1.0))
        details = {"samples": len(hist), "jumps": jumps, "flips": flips,
                   "last_ttc": float(hist[-1]) if hist and np.isfinite(hist[-1]) else None}
        return SupervisorResult(self.name, self.category, score,
                                max(0.0, 1.0 - score), unstable, details)

# ==========================================================
# OPTICAL-FLOW DETECTION SUPERVISOR  (surrogate-style OF map)
# ==========================================================
OF_CFG = {
    "max_frame_gap_ms": 3000,      # Farneback unreliable beyond this gap
    "dead_gray": 12,               # BEV px darker than this ≈ camera off
    "dead_min_area_frac": 0.005,   # dead region must cover ≥0.5 % of the frame
    "dead_dilate_px": 6,           # swallow the flow halo at the hole edge
    "motion_min_mps": 0.15,        # flow speed that counts as motion (flicker floor)
    "motion_window": 5,            # frames a motion must persist (surrogate)
    "stationary_mps": 0.2,         # object speed below this ⇒ no flow expected
    "min_valid_inside_frac": 0.30, # box mostly inside dead region ⇒ unverifiable
    "dead_frac_ok": 0.3,           # ≤3 % dead area is harmless
    "dead_frac_bad": 0.25,         # 25 % dead area ⇒ full input-anomaly score
    "iou_ref": 0.25,               # IoU(persistent motion, box) that = full support
    "motion_frac_max": 0.30,       # >30 % of valid frame "moving" ⇒ corrupted OF map
    "median_max_samples": 100,   # cap of BEV frames used for the median background
    "presence_thresh": 18,       # |gray - median| (gray levels) that counts as foreground
    "bg_min_coverage": 0.30,     # pixel seen in <30 % of samples => no model there
    "presence_min": 0.20,        # box fraction of foreground below this => "nothing there"
    "presence_ref": 0.50,        # box fraction that fully backs a slow/partially-moving object
}


_bev_gray_cache: dict = {}   # ts → uint8 gray BEV (insertion-ordered mini-LRU)


def _load_bev_gray(timestamp):
    key = int(timestamp)
    img = _bev_gray_cache.get(key)
    if img is not None:
        return img
    fname = mask_lookup.get(key)
    if fname is None:
        return None
    img = cv2.imread(os.path.join(MASK_FOLDER, fname), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    if len(_bev_gray_cache) >= 4:
        _bev_gray_cache.pop(next(iter(_bev_gray_cache)))
    _bev_gray_cache[key] = img
    return img


def _estimate_occ_px_per_m():
    """World→occupancy scale from P (median over 4 sample directions)."""
    try:
        xs, ys = [], []
        for frame in tracks[: min(len(tracks), 200)]:
            for o in frame["objects"]:
                xs.append(o["center_world"][0])
                ys.append(o["center_world"][1])
        if not xs:
            return 1.0
        cx0, cy0 = float(np.median(xs)), float(np.median(ys))
        ratios = []
        for dx, dy in ((1.0, 0.0), (0.0, 1.0), (0.5, 0.5), (-0.5, 0.5)):
            u0 = world_to_occupancy(cx0, cy0)
            u1 = world_to_occupancy(cx0 + dx, cy0 + dy)
            d_px = math.hypot(u1[0] - u0[0], u1[1] - u0[1])
            if d_px > 1e-9:
                ratios.append(d_px / math.hypot(dx, dy))
        return float(np.median(ratios)) if ratios else 1.0
    except Exception:
        return 1.0


OCC_PX_PER_M = _estimate_occ_px_per_m()
_MEDIAN_BG = None    # (H, W) uint8, per-pixel median over a sample of the BEV clip
_BG_VALID = None     # (H, W) bool, coverage >= bg_min_coverage


def _load_median_bg(shape):
    """Lazy one-shot: per-pixel median over a strided sample of the BEV
    sequence.  Consecutive-frame flow only sees motion *between two frames*;
    a forklift parked/creeping for a long time produces no flow even though
    the object is there.  Against the clip median, any forklift that moved
    at any point is absent from the background, so |frame - median| still
    reveals it.  A forklift parked for the entire clip is baked into the
    median and invisible to this check (that case is covered by the
    tracker's speed: stationary => no motion claim to verify).

    Memory note: the sample stack is kept as int16 (-1 = invalid) and the
    median is computed in row chunks, so the peak stays at ~stack + one
    chunk instead of a full-size float32 NaN matrix plus np.nanmedian's
    masked-array temporaries.  The result matches np.nanmedian exactly
    (two-middle average for even sample counts, same coverage rule)."""
    global _MEDIAN_BG, _BG_VALID
    if _MEDIAN_BG is not None:
        return _MEDIAN_BG, _BG_VALID
    h, w = shape
    have = [f["timestamp"] for f in tracks if mask_lookup.get(f["timestamp"]) is not None]
    if not have:
        _MEDIAN_BG, _BG_VALID = None, None
        return _MEDIAN_BG, _BG_VALID
    step = max(1, len(have) // int(OF_CFG["median_max_samples"]))
    have = have[::step]
    n = len(have)
    stack = np.full((n, h, w), -1, dtype=np.int16)   # -1 = no camera coverage
    for i, ts in enumerate(have):
        img = _load_bev_gray(int(ts))
        if img is None:
            continue
        if img.shape != (h, w):
            img = cv2.resize(img, (w, h))
        v = img >= OF_CFG["dead_gray"]
        stack[i][v] = img[v]

    med = np.zeros((h, w), dtype=np.float64)
    cov = np.zeros((h, w), dtype=np.float64)
    chunk = 128
    for r0 in range(0, h, chunk):
        r1 = min(h, r0 + chunk)
        blk = stack[:, r0:r1, :]
        c = (blk >= 0).sum(axis=0)                   # valid samples per pixel
        cov[r0:r1] = c / n
        ok = c > 0
        if not ok.any():
            continue
        arr = np.where(blk >= 0, blk, 255).astype(np.int32)   # invalids sort last
        srt = np.sort(arr, axis=0)
        c3 = np.where(ok, c, 1)
        lo = n - c3 + (c3 - 1) // 2                  # j-th valid value = srt[n - c + j]
        hi = n - c3 + c3 // 2
        m = 0.5 * (np.take_along_axis(srt, lo[None], axis=0)[0]
                   + np.take_along_axis(srt, hi[None], axis=0)[0])
        m[~ok] = 0.0
        med[r0:r1] = m
    _BG_VALID = cov >= OF_CFG["bg_min_coverage"]
    _MEDIAN_BG = med.astype(np.uint8)
    return _MEDIAN_BG, _BG_VALID


class OpticalFlowDetectionSupervisor(Supervisor):
    """The surrogate-style OF map must back the detections: flow
    density is higher inside each moving forklift box than around
    it, and the OF map is not corrupted by a camera dropout."""

    name = "of_detection_agreement"
    # if DecisionEngine uses a closed category set, map to "uncertainty"
    category = "perception_anomaly"

    # ---- state (lazy, so no dependency on Supervisor.__init__ signature) ----
    def _ensure_state(self):
        if not hasattr(self, "_prev_gray"):
            self._prev_gray = None
            self._prev_ts = None
            self.motion_accum = None
            self.motion_count = 0
            k = 2 * OF_CFG["dead_dilate_px"] + 1
            self._dead_kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            self._out_kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
            self._open3 = np.ones((3, 3), np.uint8)

    def _no_flow(self, ts, details, confidence, note):
        """Early exit: no usable flow this frame (single place for the
        bookkeeping previously duplicated across the early returns)."""
        details["note"] = note
        self._last = {"ts": int(ts), "mag_mps": None, "accum": None,
                      "dead": None, "presence": None,
                      "score": 0.0, "flag": False, "details": details}
        return SupervisorResult(self.name, self.category, 0.0, confidence, False, details)

    def _compute_flow(self, ts):
        self._ensure_state()
        curr = _load_bev_gray(ts)
        if curr is None:
            return None
        if self._prev_gray is None:
            self._prev_gray, self._prev_ts = curr, int(ts)
            return None
        dt_ms = int(ts) - self._prev_ts
        if dt_ms < 1 or dt_ms > OF_CFG["max_frame_gap_ms"]:
            # out-of-order seek / big gap → no flow, break the accumulation
            self._prev_gray, self._prev_ts = curr, int(ts)
            if self.motion_accum is not None:
                self.motion_accum[...] = 0
            self.motion_count = 0
            return None

        flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray, curr, None,
            pyr_scale=0.5, levels=3, winsize=21,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
        prev = self._prev_gray
        self._prev_gray, self._prev_ts = curr, int(ts)

        mag_mps = (np.hypot(flow[..., 0], flow[..., 1]) / max(dt_ms, 1)) \
            * 1000.0 / OCC_PX_PER_M

        # ---- camera-off hole: a LARGE coherent black region, not noise ----
        raw_dead = (curr < OF_CFG["dead_gray"]) & (prev >= OF_CFG["dead_gray"])
        dead = np.zeros(curr.shape, dtype=bool)
        if raw_dead.any():
            n, labels, stats, _ = cv2.connectedComponentsWithStats(
                raw_dead.astype(np.uint8), 8)
            min_area = max(500, int(OF_CFG["dead_min_area_frac"] * curr.size))
            for i in range(1, n):
                if stats[i, cv2.CC_STAT_AREA] >= min_area:
                    dead |= (labels == i)
        dead = cv2.dilate(dead.astype(np.uint8), self._dead_kern).astype(bool)

        # ---- persistent-motion filter (surrogate.py accumulation) ----
        # Single-frame flicker dies with the window; a moving forklift
        # keeps accumulating.
        motion = (mag_mps > OF_CFG["motion_min_mps"]) & ~dead
        motion = cv2.morphologyEx(motion.astype(np.uint8), cv2.MORPH_OPEN,
                                  self._open3).astype(bool)
        H, W = motion.shape
        if self.motion_accum is None or self.motion_accum.shape != (H, W):
            self.motion_accum = np.zeros((H, W), dtype=np.float32)
            self.motion_count = 0
        self.motion_accum += motion.astype(np.float32)
        self.motion_count += 1
        accum = (self.motion_accum / min(self.motion_count, OF_CFG["motion_window"])) > 0.5
        if self.motion_count >= OF_CFG["motion_window"]:
            self.motion_accum *= (OF_CFG["motion_window"] - 1) / OF_CFG["motion_window"]
            self.motion_count -= 1

        return mag_mps, accum, dead

    # ---- detection box in occupancy px (polygon or rotated-bbox fallback) ----
    def _object_mask(self, obj, shape):
        m = np.zeros(shape, dtype=np.uint8)
        cx, cy = get_occ_center(obj)
        pts = np.round(make_rotated_bbox(
            cx, cy,
            float(obj.get("bbox_width", 0.0)),
            float(obj.get("bbox_length", 0.0)),
            float(obj.get("angle", 0.0)))).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(m, [pts], 1)
        return m

    # ---- supervisor API ----
    def evaluate(self, scene):
        details = {
            "flow_computed": False, "objects_checked": 0,
            "camera_off_frac": 0.0, "motion_frac": 0.0,
            "of_corrupted": False, "active_unverified": False,
            "per_object": [], "note": "", "median_bg": False,
        }
        res = self._compute_flow(scene.timestamp)
        if res is None:
            return self._no_flow(scene.timestamp, details, 0.3, "no_flow")

        mag_mps, accum, dead = res
        valid = ~dead
        dead_frac = 1.0 - float(valid.mean())
        if dead_frac > 0.5:
            details["camera_off_frac"] = round(dead_frac, 4)
            return self._no_flow(scene.timestamp, details, 0.2, "mostly_dead")

        details["flow_computed"] = True
        details["camera_off_frac"] = round(dead_frac, 4)

        if dead.any():
            details["spurious_flow_in_dead"] = round(
                float((mag_mps[dead] > OF_CFG["stationary_mps"]).mean()), 3)

        if dead_frac > OF_CFG["dead_frac_ok"]:
            artifact = float(np.clip(
                (dead_frac - OF_CFG["dead_frac_ok"])
                / max(1e-6, OF_CFG["dead_frac_bad"] - OF_CFG["dead_frac_ok"]),
                0.0, 1.0))
        else:
            artifact = 0.0

        # ---- global corruption guard: "heatmap highlighted everywhere" ----
        motion = accum.astype(bool) & valid
        motion_frac = float(motion.sum()) / max(int(valid.sum()), 1)
        corrupted = motion_frac > OF_CFG["motion_frac_max"]
        details["motion_frac"] = round(motion_frac, 4)
        details["of_corrupted"] = corrupted
        if not corrupted:
            details["note"] = "ok"

        # ---- presence vs. long-term median background ----
        self._ensure_state()
        bg, bg_valid = _load_median_bg(mag_mps.shape)
        presence = None
        if bg is not None:
            gray = _load_bev_gray(int(scene.timestamp))
            if gray is not None and gray.shape == mag_mps.shape:
                presence = (cv2.absdiff(gray, bg) > OF_CFG["presence_thresh"]) & bg_valid
                presence = cv2.morphologyEx(presence.astype(np.uint8), cv2.MORPH_OPEN,
                                            self._open3).astype(bool)
        details["median_bg"] = presence is not None

        # ---- per-object support: IoU(heatmap, box) + presence ----
        worst = 0.0
        for obj in scene.frame.get("objects", []):
            tid = obj.get("track_id")
            vx, vy = (float(v) for v in obj.get("velocity_world", (0.0, 0.0)))
            speed = math.hypot(vx, vy)

            m = self._object_mask(obj, mag_mps.shape)
            box = m.astype(bool)
            total = int(m.sum())
            inside = box & valid
            n_inside = int(inside.sum())

            entry = {"track": tid, "speed_mps": round(speed, 2), "box_px": total}
            if total == 0 or n_inside < max(20, 0.05 * total):
                entry.update(status="unverifiable", iou=None)
                deficit = 0.5
            elif n_inside / total < OF_CFG["min_valid_inside_frac"]:
                entry.update(status="camera_off_overlap", iou=None,
                             valid_frac=round(n_inside / total, 3))
                deficit = 0.6
            elif corrupted:
                entry.update(status="of_corrupted", iou=None)
                deficit = 0.7
            else:
                inter = int((motion & box).sum())
                union = int((motion | box).sum())
                iou = inter / union if union > 0 else 0.0
                entry.update(iou=round(iou, 3), coverage=round(inter / max(total, 1), 3))
                # presence fraction over the part of the box where the
                # background model actually exists (stitched coverage varies)
                if presence is not None:
                    box_bg = box & bg_valid
                    n_bg = int(box_bg.sum())
                    pfrac = (float((presence & box_bg).sum()) / n_bg
                             if n_bg >= max(20, int(0.05 * total)) else None)
                else:
                    pfrac = None
                entry["presence"] = round(pfrac, 3) if pfrac is not None else None

                if pfrac is None:
                    # no background model here: flow-only scoring
                    if speed <= OF_CFG["stationary_mps"]:
                        entry["status"] = "stationary"
                        deficit = 0.0
                    else:
                        entry["status"] = "moving"
                        support = float(np.clip(iou / OF_CFG["iou_ref"], 0.0, 1.0))
                        entry["support"] = round(support, 3)
                        deficit = 1.0 - support
                elif pfrac < OF_CFG["presence_min"]:
                    # box is (nearly) empty vs. the long-term median:
                    # nothing is there to back the detection
                    if speed <= OF_CFG["stationary_mps"]:
                        entry["status"] = "absent"      # ghost box, no motion claimed
                        deficit = 0.6
                    else:
                        entry["status"] = "phantom"     # moving claim, empty box
                        deficit = 1.0
                elif speed <= OF_CFG["stationary_mps"]:
                    entry["status"] = "stationary"      # real, parked: fine
                    deficit = 0.0
                else:
                    entry["status"] = "moving"
                    support = float(np.clip(iou / OF_CFG["iou_ref"], 0.0, 1.0))
                    entry["support"] = round(support, 3)
                    # object content IS there; an unbacked *motion* claim is
                    # only half as damning (slow mover / flow under the floor)
                    deficit = (1.0 - support) * (0.5 if pfrac >= OF_CFG["presence_ref"] else 1.0)

            if tid == scene.active_track_id and \
                    entry["status"] in ("unverifiable", "camera_off_overlap", "of_corrupted",
                                        "phantom", "absent"):
                details["active_unverified"] = True
            details["per_object"].append(entry)
            details["objects_checked"] += 1
            worst = max(worst, (1.0 if tid == scene.active_track_id else 0.6) * deficit)

        score = float(np.clip(max(worst, 0.8 * artifact), 0.0, 1.0))
        flag = bool(score >= 0.6 or artifact >= 0.5 or corrupted)
        confidence = float(np.clip(1.0 - dead_frac, 0.0, 1.0))
        if corrupted:
            confidence = min(confidence, 0.4)

        self._last = {"ts": int(scene.timestamp), "mag_mps": mag_mps,
                      "accum": accum, "dead": dead, "presence": presence,
                      "score": score, "flag": flag, "details": details}
        if os.environ.get("TUVE_OF_DEBUG"):
            self._dump_debug(scene, mag_mps, accum, dead)

        return SupervisorResult(self.name, self.category, score, confidence, flag, details)

    # ---- optional heatmap for validating the dead-region handling ----
    def _dump_debug(self, scene, mag_mps, accum, dead):
        try:
            img = _load_bev_gray(scene.timestamp)
            if img is None:
                return
            base = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            floor = OF_CFG["motion_min_mps"]
            heat_src = (np.clip((mag_mps - floor) / (1.0 - floor), 0, 1)
                        * 255).astype(np.uint8)
            dbg = cv2.addWeighted(base, 0.4,
                                  cv2.applyColorMap(heat_src, cv2.COLORMAP_JET), 0.6, 0)
            dbg[accum] = (0, 220, 0)      # persistent motion → green
            dbg[dead] = (255, 0, 0)       # camera-off hole → blue
            for obj in scene.frame.get("objects", []):
                m = self._object_mask(obj, img.shape)
                ys, xs = np.nonzero(m)
                if len(xs):
                    cv2.rectangle(dbg, (int(xs.min()), int(ys.min())),
                                  (int(xs.max()), int(ys.max())), (0, 255, 0), 2)
            cv2.imwrite(f"of_debug_{int(scene.timestamp)}.png", dbg)
        except Exception:
            pass


# ==========================================================
# SCENARIOS
# ==========================================================
@dataclass
class ScenarioResult:
    name: str
    score: float
    flag: bool
    details: dict = field(default_factory=dict)


class ScenarioEngine:
    def __init__(self):
        self.scenarios = []

    def register(self, scenario):
        self.scenarios.append(scenario)

    def evaluate(self, scene):
        return [s.evaluate(scene) for s in self.scenarios]


class IntersectionOccupancyScenario:
    name, category = "intersection_occupancy", "scenario"
    OCCUPANCY_TIME = 1.5 * FAIL_TTC_SEC

    @staticmethod
    def _robot_speed_px_s(viewer, path):
        """Robot ground speed in px/s.  path.speed is px per video frame,
        so it must be divided by the frame period to be comparable with
        the forklift ETAs (which are in seconds)."""
        speed = max(0.5, (path.speed if path is not None else 1.0) * viewer.agent_speed_factor)
        dt = None
        if len(tracks) >= 2:
            i = min(viewer.frame_idx, len(tracks) - 1)
            if i == 0:
                dt = (tracks[1]["timestamp"] - tracks[0]["timestamp"]) / 1000.0
            else:
                dt = (tracks[i]["timestamp"] - tracks[i - 1]["timestamp"]) / 1000.0
        if dt is None or dt <= 0:
            return speed * 10.0                 # fall back to a 10 Hz assumption
        return speed / dt

    @classmethod
    def distance_to_intersection_along_path(cls, viewer, poly_occ):
        path = get_path(viewer.current_path_name)
        if path is None or viewer.current_waypoint_idx >= len(path.waypoints):
            return np.inf
        route = [(viewer.agent_x, viewer.agent_y), *path.waypoints[viewer.current_waypoint_idx:]]
        travelled = 0.0
        for i in range(len(route) - 1):
            p0, p1 = np.asarray(route[i]), np.asarray(route[i + 1])
            seg = p1 - p0
            seg_len = np.linalg.norm(seg)
            if seg_len < 1e-6:
                continue
            steps = max(2, int(seg_len / 25))
            for k in range(steps + 1):
                if point_in_polygon(p0 + seg * k / steps, poly_occ):
                    return travelled
                travelled += seg_len / steps
        return np.inf

    def evaluate(self, scene):
        viewer = scene.extra.get("viewer")
        poly_world = scene.extra.get("INTERSECTION_AREA_PX")
        if viewer is None or poly_world is None:
            return ScenarioResult(self.name, 0.0, False)
        poly_occ = np.asarray(poly_world, dtype=float)
        if len(poly_occ) < 3:
            return ScenarioResult(self.name, 0.0, False)

        center = poly_occ.mean(axis=0)

        robot_distance = self.distance_to_intersection_along_path(viewer, poly_occ)
        if not np.isfinite(robot_distance):
            return ScenarioResult(self.name, 0.0, False)

        path = get_path(viewer.current_path_name)
        robot_speed = self._robot_speed_px_s(viewer, path)        # px/s (was px/frame)
        robot_eta = robot_distance / robot_speed

        if robot_eta > INTERSECTION_LOOKAHEAD_SEC:
            return ScenarioResult(self.name, 0.0, False, details={"robot_eta": float(robot_eta)})

        best_risk, conflict_track = 0.0, None
        for obj in scene.frame["objects"]:
            cx, cy = get_occ_center(obj)
            vx, vy = obj["velocity_world"]
            speed = np.hypot(vx, vy)
            if speed < 0.2:                     # stationary forklift
                continue
            to_center = center - np.array([cx, cy])
            if np.dot(to_center, [vx, vy]) <= 0:   # not heading toward intersection
                continue
            forklift_eta = np.linalg.norm(to_center) / speed
            risk = np.clip(1.0 - abs(robot_eta - forklift_eta) / self.OCCUPANCY_TIME, 0.0, 1.0)
            if risk > best_risk:
                best_risk, conflict_track = risk, obj["track_id"]

        return ScenarioResult(self.name, float(best_risk), best_risk > 0.5,
                              details={"robot_eta": float(robot_eta),
                                       "occupancy_risk": float(best_risk),
                                       "conflicting_track": conflict_track})


class TrajectoryConflictScenario:
    name, category = "trajectory_conflict", "scenario"
    SAFE_DISTANCE, CRITICAL_DISTANCE, LOOKAHEAD_POINTS = 80, 40, 10

    def evaluate(self, scene):
        viewer = scene.extra.get("viewer")
        if viewer is None:
            return ScenarioResult(self.name, 0.0, False)
        path = get_path(viewer.current_path_name)
        if path is None or viewer.current_waypoint_idx >= len(path.waypoints):
            return ScenarioResult(self.name, 0.0, False)

        end = min(len(path.waypoints), viewer.current_waypoint_idx + self.LOOKAHEAD_POINTS)
        future = [np.array([viewer.agent_x, viewer.agent_y])]
        future += [np.array(p) for p in path.waypoints[viewer.current_waypoint_idx:end]]

        highest_risk, conflicting, min_dist = 0.0, [], np.inf
        for obj in scene.frame["objects"]:
            cx, cy = get_occ_center(obj)
            pos = np.array([cx, cy])
            if (ROBOT_OPERATING_AREA_PX is not None
                    and not point_in_polygon(pos, ROBOT_OPERATING_AREA_PX)):
                continue
            for p in future:
                d = np.linalg.norm(p - pos)
                if d >= self.SAFE_DISTANCE:
                    continue
                dist_risk = np.clip((self.SAFE_DISTANCE - d)
                                    / (self.SAFE_DISTANCE - self.CRITICAL_DISTANCE), 0.0, 1.0)
                ttc = scene.ttc
                ttc_factor = (np.clip(1.0 - ttc / (5.0 * FAIL_TTC_SEC), 0.0, 1.0)
                              if np.isfinite(ttc) else 1.0)
                risk = dist_risk * ttc_factor
                if risk > 0.25:
                    conflicting.append(obj["track_id"])
                if risk > highest_risk:
                    highest_risk, min_dist = risk, d

        uniq = set(conflicting)
        return ScenarioResult(self.name, float(highest_risk), highest_risk > 0.50,
                              details={"conflicting_tracks": list(uniq),
                                       "conflict_count": len(uniq),
                                       "minimum_distance": float(min_dist),
                                       "avoid_side": "LEFT"})

# ==========================================================
# ROBOT PATH LIBRARY
# ==========================================================
class RobotPath:
    def __init__(self, name):
        self.name, self.speed = name, 2.0
        self.waypoints, self.start_frame = [], 0
        self.end_frame, self.associated_track = None, None


DEFAULT_PATHS = {"Path_1": RobotPath("Path_1")}


def get_path(name):
    """RobotPath registered under `name`, or None."""
    return DEFAULT_PATHS.get(name)


def remove_duplicate_waypoints(waypoints, eps=1e-6):
    cleaned = []
    for pt in waypoints:
        if not cleaned or abs(pt[0] - cleaned[-1][0]) > eps or abs(pt[1] - cleaned[-1][1]) > eps:
            cleaned.append(tuple(pt))
    return cleaned


def make_robot_path(name, p, dedup=True):
    path = RobotPath(name)
    path.speed = p.get("speed", 2.0)
    path.start_frame = p.get("start_frame", 0)
    path.end_frame = p.get("end_frame", None)
    path.associated_track = p.get("associated_track", None)
    wps = [tuple(x) for x in p.get("waypoints", [])]
    path.waypoints = remove_duplicate_waypoints(wps) if dedup else wps
    return path


def save_paths():
    data = {n: {"speed": p.speed, "start_frame": p.start_frame, "end_frame": p.end_frame,
                "associated_track": p.associated_track, "waypoints": p.waypoints}
            for n, p in DEFAULT_PATHS.items()}
    with open(PATH_DB, "w") as f:
        json.dump(data, f, indent=2)


def load_paths():
    if os.path.exists(PATH_DB):
        with open(PATH_DB) as f:
            data = json.load(f)
        DEFAULT_PATHS.clear()
        for name, p in data.items():
            DEFAULT_PATHS[name] = make_robot_path(name, p)
    if not DEFAULT_PATHS:
        DEFAULT_PATHS["Path_1"] = RobotPath("Path_1")


load_paths()

# ==========================================================
# BOX-BASED COLLISION GEOMETRY (occupancy px)
# ==========================================================
AMR_FOOTPRINT_PX = (20.0, 28.0)  # AMR box (width, length), same px units as the
                                 # forklift bboxes / path waypoints - tune to real robot
TTC_HORIZON_MAX = 10.0           # no box contact within this horizon (s) => inf
TTC_STEP_S = 0.05                # simulation step (s); contact refined by bisection
TTC_USE_CI95 = False             # True: grow forklift box by its CI95 deviation
TTC_OBJ_VEL_SCALE = 1.0          # velocity_world -> px/s (1.0 here; use OCC_PX_PER_M
                                 # if your dataset gives velocity in world m/s)
TTC_FLIK_CFG = {
    "window": 20,       # frames (~2 s at 10 Hz) of TTC history
    "min_samples": 5,   # samples needed before judging stability
    "jump_s": 0.75,     # one-frame |Δttc| (finite-finite) that counts as a swing
    "max_jumps": 2,     # more swings/flips in the window => unstable
}
# ---- fast (vectorized) TTC scan ------------------------------------------
# Exact by construction: SAT strict overlap for two rectangles is equivalent
# to _boxes_intersect except at measure-zero exact-touching steps; those are
# caught by the margin guard and by verifying the hit step with the original
# predicate, then refining with the original bisection.  Default ON in
# headless replay (precompute); set TUVE_TTC_FAST=1 to force on, =0 to force
# the original loops.
TTC_FAST_SCAN = (os.environ.get("TUVE_HEADLESS_REPLAY") == "1"
                 or os.environ.get("TUVE_TTC_FAST") == "1")
_AMBIGUOUS = object()          # "fast path cannot decide: run original"

_TTC_GRID_CACHE = {}

def _ttc_step_grid(horizon):
    """The exact t values the original while-loop tests (same recurrence)."""
    grid = _TTC_GRID_CACHE.get(horizon)
    if grid is None:
        out, t = [], 0.0
        while t < horizon - 1e-9:
            t += TTC_STEP_S
            out.append(t)
        grid = np.asarray(out, dtype=np.float64)
        _TTC_GRID_CACHE[horizon] = grid
    return grid


def _forklift_sat_axes(obj):
    """Forklift box axes/half-extents, mirroring _forklift_box() dimensions."""
    w = float(obj.get("bbox_width", 0.0))
    l = float(obj.get("bbox_length", 0.0))
    if TTC_USE_CI95:
        el, ew = uncertainty_bbox(obj["track_id"])
        l += 2.0 * el
        w += 2.0 * ew
    a = np.deg2rad(float(obj.get("angle", 0.0)))
    f1 = np.array([math.cos(a), math.sin(a)])
    f2 = np.array([-math.sin(a), math.cos(a)])
    return f1, f2, 0.5 * l, 0.5 * w


def _sat_first_contact(robot_centers, robot_r1, robot_r2, T, fc, vel,
                       hw_r, hl_r, f1, f2, hw_f, hl_f):
    """Vectorized SAT over the step grid.  robot_centers/r1/r2: (n,2) per step.
    Returns (first_contact_index or -1, ambiguous)."""
    diff = robot_centers - (fc + vel * T[:, None])
    d1 = np.einsum("ij,ij->i", diff, robot_r1)
    d2 = np.einsum("ij,ij->i", diff, robot_r2)
    df1 = diff @ f1
    df2 = diff @ f2
    # projected half-widths of EACH box on ALL FOUR SAT axes
    r_on_f1 = hl_r * np.abs(robot_r1 @ f1) + hw_r * np.abs(robot_r2 @ f1)
    r_on_f2 = hl_r * np.abs(robot_r1 @ f2) + hw_r * np.abs(robot_r2 @ f2)
    f_on_r1 = hl_f * np.abs(robot_r1 @ f1) + hw_f * np.abs(robot_r2 @ f1)
    f_on_r2 = hl_f * np.abs(robot_r1 @ f2) + hw_f * np.abs(robot_r2 @ f2)
    Hr1 = hl_r + f_on_r1
    Hr2 = hw_r + f_on_r2
    Hf1 = hl_f + r_on_f1
    Hf2 = hw_f + r_on_f2
    contact = ((np.abs(d1) < Hr1) & (np.abs(d2) < Hr2)
               & (np.abs(df1) < Hf1) & (np.abs(df2) < Hf2))
    if contact.any():
        return int(np.argmax(contact)), False
    margin = min(float((Hr1 - np.abs(d1)).min()),
                 float((Hr2 - np.abs(d2)).min()),
                 float((Hf1 - np.abs(df1)).min()),
                 float((Hf2 - np.abs(df2)).min()))
    return (-1, True) if margin < 1e-9 else (-1, False)


def _seg_ccw(a, b, c):
    return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])


def _segments_intersect(p1, p2, p3, p4):
    return (_seg_ccw(p1, p3, p4) != _seg_ccw(p2, p3, p4)
            and _seg_ccw(p1, p2, p3) != _seg_ccw(p1, p2, p4))


def _boxes_intersect(poly_a, poly_b):
    """Convex polygon intersection: vertex containment or edge crossing."""
    if point_in_polygon(poly_a[0], poly_b) or point_in_polygon(poly_b[0], poly_a):
        return True
    a, b = list(poly_a), list(poly_b)
    for i in range(len(a)):
        p1, p2 = a[i], a[(i + 1) % len(a)]
        for j in range(len(b)):
            p3, p4 = b[j], b[(j + 1) % len(b)]
            if _segments_intersect(p1, p2, p3, p4):
                return True
    return False


def _point_seg_dist(p, a, b):
    """Distance from point p to the line segment a-b."""
    ab = b - a
    l2 = float(np.dot(ab, ab))
    if l2 < 1e-12:
        return float(np.linalg.norm(p - a))
    t = np.clip(float(np.dot(p - a, ab)) / l2, 0.0, 1.0)
    return float(np.linalg.norm(p - (a + ab * t)))


def _route_geometry(route):
    """Precomputed polyline data so poses can be looked up in O(log n)."""
    pts = np.asarray(route, dtype=float)
    segs = np.diff(pts, axis=0)
    seg_len = np.linalg.norm(segs, axis=1)
    cum = np.concatenate(([0.0], np.cumsum(seg_len)))
    vidx = np.nonzero(seg_len >= 1e-9)[0]
    ang = np.zeros(len(seg_len))
    if len(vidx):
        ang[vidx] = np.rad2deg(np.arctan2(segs[vidx, 1], segs[vidx, 0]))
    return pts, segs, seg_len, cum, vidx, ang


def _pose_along_route(route, dist, geo=None):
    """Robot center (x, y) and heading (deg) after traveling `dist` px along
    the waypoint polyline.  Beyond the last waypoint the robot stays put.

    `geo` is a precomputed _route_geometry(route); when omitted the pose is
    resolved by walking the polyline (original behavior, single-call sites).
    Boundary semantics match the original walk exactly, including duplicate
    (zero-length) waypoints."""
    if geo is None:
        geo = _route_geometry(route)
    pts, segs, seg_len, cum, vidx, ang = geo
    n = len(seg_len)
    if n == 0:
        return (float(pts[0][0]), float(pts[0][1])), 0.0
    first = int(vidx[0]) if len(vidx) else None
    last = int(vidx[-1]) if len(vidx) else None
    dist = float(dist)
    if dist >= float(cum[-1]):
        return (float(pts[-1][0]), float(pts[-1][1])), (float(ang[last]) if last is not None else 0.0)
    if dist <= 0.0 or first is None:
        return (float(pts[0][0]), float(pts[0][1])), (float(ang[first]) if first is not None else 0.0)
    i = int(np.searchsorted(cum, dist, side="left")) - 1
    if seg_len[i] < 1e-9:                       # landed on a degenerate segment
        k = int(np.searchsorted(vidx, i, side="left"))
        if k >= len(vidx):                      # degenerate tail
            return (float(pts[-1][0]), float(pts[-1][1])), (float(ang[last]) if last is not None else 0.0)
        i = int(vidx[k])
    frac = (dist - float(cum[i])) / float(seg_len[i])
    pos = pts[i] + segs[i] * frac
    return (float(pos[0]), float(pos[1])), float(ang[i])


def _route_slice(route, geo, d0, d1, sample_px=10.0):
    """Sampled route points between arc lengths d0 and d1 (inclusive)."""
    pts, segs, seg_len, cum, vidx, ang = geo
    total = float(cum[-1])
    if d1 <= d0:
        p, _ = _pose_along_route(route, d0, geo=geo)
        return [np.array(p, dtype=float)]
    out, d = [], d0
    while d < d1 - 1e-9:
        p, _ = _pose_along_route(route, min(d, total), geo=geo)
        out.append(np.array(p, dtype=float))
        d += sample_px
    p, _ = _pose_along_route(route, min(d1, total), geo=geo)
    out.append(np.array(p, dtype=float))
    return out


def _route_min_dist(route, max_dist, point, sample_px=10.0):
    """Min distance from `point` to the part of the route reachable within
    `max_dist`.  Samples lie on the route; the true minimum is at most
    ~sample_px away, so the caller subtracts a margin."""
    p_f = np.asarray(point, dtype=float)
    best = float(np.linalg.norm(np.asarray(route[0], dtype=float) - p_f))
    travelled = 0.0
    for i in range(len(route) - 1):
        p0 = np.asarray(route[i], dtype=float)
        p1 = np.asarray(route[i + 1], dtype=float)
        seg = p1 - p0
        seg_len = float(np.linalg.norm(seg))
        if seg_len < 1e-9:
            continue
        n = max(1, int(seg_len / sample_px))
        for k in range(1, n + 1):
            travelled += seg_len / n
            if travelled > max_dist:
                return best
            dd = float(np.linalg.norm(p0 + seg * (k / n) - p_f))
            if dd < best:
                best = dd
    return best

# ==========================================================
# VIEWER
# ==========================================================
class MVPViewer(FigureCanvasQTAgg):

    def __init__(self):
        self.fig = Figure(figsize=(8, 8), tight_layout=True)
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)

        self.img = self.ax.imshow(mask0, cmap="gray")
        self.vehicle_dot, = self.ax.plot([], [], "bo", markersize=10)
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(H, 0)

        self.entry_artists = []
        self.object_artists = {}
        self.trajectory_artist = None
        self.path_line = self.path_points = self.path_target = None
        self.intersection_patch = self.intersection_label = None
        self.operating_area_patch = None
        self.frame_idx = 0

        self.alert_collision = False
        self.alert_cam = None
        self.alert_ood = None
        self.active_track_id = None
        self.current_lane_offset = 0.0
        self.target_lane_offset = 0.0
        self.route_info = None
        self.mode_info = None
        self.topology_info = {}
        self.display_label = None
        self.track_ids_current = []
        self.current_traj_len = 0
        self.minimum_ttc = 999.0
        self.ttc_front = np.inf        # ahead-route TTC (forced AVOID_LEFT)
        self.ttc_stationary = np.inf   # forklift -> AMR-at-current-pose TTC
        self.ttc_nearest = np.inf      # min of the two: unconditional alert basis
        self.intersection_entry_info = {}
        self.intersection_blocked = False
        self.current_trust = 1.0
        self.runtime_state = "NORMAL"
        self.decision_action = "GO"
        self.near_miss = False
        self.failed_test = False
        self.evidence_log = deque(maxlen=10000)
        self.ttc_history = deque(maxlen=TTC_FLIK_CFG["window"])
        self._ttc_box_cache = {}     
        self._robot_box_memo = None  
        self._ttc_pose_memo = None

        self.supervisor_manager = SupervisorManager()
        self.of_supervisor = OpticalFlowDetectionSupervisor()
        for s in (OODSupervisor(),
                  LegacyTrackUncertaintySupervisor(),
                  CI95BBoxUncertaintySupervisor(),
                  TTCStabilitySupervisor(),
                  TrajectoryUncertaintySupervisor(),
                  RouteUncertaintySupervisor(),
                  ManeuverUncertaintySupervisor()):
            self.supervisor_manager.register(s)

        # PlausibilitySupervisor / SafetyMarginSupervisor intentionally disabled.

        self.scenario_engine = ScenarioEngine()
        self.scenario_engine.register(TrajectoryConflictScenario())
        self.scenario_engine.register(IntersectionOccupancyScenario())

        self.supervisor_results = []
        self.decision_engine = DecisionEngine()

        self.route_history = deque(maxlen=10)
        self.mode_history = deque(maxlen=10)
        self.route_consistency = self.mode_consistency = 1.0
        self.prediction_trust = 1.0
        self._last_lookup_key = None

        # ------------------------ AGENT STATE ------------------------
        self.current_path_name = "Path_1" if "Path_1" in DEFAULT_PATHS else next(iter(DEFAULT_PATHS))
        if not DEFAULT_PATHS[self.current_path_name].waypoints:
            DEFAULT_PATHS[self.current_path_name].waypoints = [(100, 240), (700, 240)]
        self.agent_x = self.agent_y = 0.0
        self.agent_start_x = self.agent_start_y = 0.0
        self.agent_speed_factor = 1.0
        self.current_waypoint_idx = 1
        self.snap_agent_to_active_path()

        self.path_edit_mode = False
        self.dragging = False
        self.mpl_connect("button_press_event", self.on_press)
        self.mpl_connect("button_release_event", self.on_release)
        self.mpl_connect("motion_notify_event", self.on_motion)

        self.draw_entry_points()
        self.draw_operating_area()
        self.draw_intersection()

    def _path(self):
        """RobotPath currently followed by the AMR (or None)."""
        return DEFAULT_PATHS.get(self.current_path_name)

    def _heading_vec(self):
        """Unit heading vector of the AMR toward its next waypoint (or None)."""
        path = self._path()
        if path is None or self.current_waypoint_idx >= len(path.waypoints):
            return None
        tx, ty = path.waypoints[self.current_waypoint_idx]
        h = np.array([tx - self.agent_x, ty - self.agent_y])
        n = np.linalg.norm(h)
        return h / n if n >= 1e-6 else None

    def _frame_dt(self):
        """Seconds per video frame at the current position (or None)."""
        if len(tracks) < 2:
            return None
        frame_idx = min(self.frame_idx, len(tracks) - 1)
        if frame_idx == 0:
            dt = (tracks[1]["timestamp"] - tracks[0]["timestamp"]) / 1000.0
        else:
            dt = (tracks[frame_idx]["timestamp"] - tracks[frame_idx - 1]["timestamp"]) / 1000.0
        return float(dt) if dt > 0 else None

    # ==================================================
    # Ground truth (supervisor-independent)
    # ==================================================
    def evaluate_groundtruth_action(self, frame):
        """Action that SHOULD be taken based purely on physical risk."""
        h = self.evaluate_raw_hazards(frame)
        if h["collision"]:
            return {"expected_action": "EMERGENCY_STOP", "reason": "COLLISION", "hazards": h}
        if h["corridor_conflict_count"] >= 2:
            return {"expected_action": "YIELD", "reason": "CORRIDOR_MULTI", "hazards": h}
        if h["corridor_conflict_count"] == 1:
            return {"expected_action": "AVOID_LEFT", "reason": "CORRIDOR_CONFLICT", "hazards": h}
        if h["intersection_conflict"]:
            return {"expected_action": "YIELD", "reason": "INTERSECTION_BLOCKAGE", "hazards": h}
        return {"expected_action": "PROCEED", "reason": "NONE", "hazards": h}

    def evaluate_raw_hazards(self, frame):
        """Hazard extraction without trust/uncertainty/topology gating."""
        self.minimum_ttc = min((self.compute_ttc(o) for o in frame["objects"]), default=np.inf)
        scene = SceneContext(
            timestamp=self.current_timestamp, frame_idx=self.frame_idx,
            active_track_id=self.active_track_id, frame=frame,
            route_prediction=None, maneuver_prediction=None, ttc=self.minimum_ttc,
            extra={"viewer": self, "INTERSECTION_AREA_PX": INTERSECTION_AREA_PX,
                   "track_history": TRACK_HISTORY, "track_bbox_model": TRACK_BBOX_MODEL},
        )
        results = {r.name: r for r in self.scenario_engine.evaluate(scene)}
        traj, inter = results.get("trajectory_conflict"), results.get("intersection_occupancy")
        conflict_count = traj.details.get("conflict_count", 0) if traj else 0
        return {
            "collision": bool(self.alert_collision),
            "minimum_ttc": float(self.minimum_ttc) if np.isfinite(self.minimum_ttc) else None,
            "corridor_conflict": conflict_count > 0,
            "corridor_conflict_count": conflict_count,
            "corridor_risk": float(traj.score) if traj else 0.0,
            "corridor_tracks": traj.details.get("conflicting_tracks", []) if traj else [],
            "corridor_distance": traj.details.get("minimum_distance") if traj else None,
            "intersection_conflict": (float(inter.score) if inter else 0.0) > 0.0,
            "intersection_risk": float(inter.score) if inter else 0.0,
        }

    # ==================================================
    # Static overlays
    # ==================================================
    def draw_operating_area(self):
        if ROBOT_OPERATING_AREA_PX is None:
            return
        poly = np.asarray(ROBOT_OPERATING_AREA_PX, dtype=float)
        if self.operating_area_patch is None:
            self.operating_area_patch = self.ax.fill(poly[:, 0], poly[:, 1],
                                                     color="limegreen", alpha=0.12, zorder=5)[0]
        else:
            self.operating_area_patch.set_xy(poly)

    def draw_intersection(self):
        if INTERSECTION_AREA_PX is None:
            return
        poly = np.asarray(INTERSECTION_AREA_PX, dtype=float)
        if poly is None:
            return
        risk = getattr(self, "intersection_risk", 0.0)
        color = "red" if risk > 0.50 else "orange" if risk > 0.20 else "gold"
        if self.intersection_patch is None:
            self.intersection_patch = self.ax.fill(poly[:, 0], poly[:, 1],
                                                   color=color, alpha=0.20, zorder=6)[0]
            x, y = poly[:, 0].mean(), poly[:, 1].mean()
            self.intersection_label = self.ax.text(
                x, y, "INTERSECTION", color="darkorange", fontsize=10,
                fontweight="bold", ha="center", va="center",
                bbox=dict(facecolor="black", edgecolor="gold", alpha=0.7), zorder=7)
        else:
            self.intersection_patch.set_xy(poly)
            self.intersection_patch.set_color(color)

    def draw_entry_points(self):
        for a in self.entry_artists:
            try:
                a.remove()
            except Exception:
                pass
        self.entry_artists.clear()
        if ENTRY_ELLIPSES is None:
            return
        for entry_id, (center, _w, _h, angle) in enumerate(ENTRY_ELLIPSES):
            occ = world_to_occupancy(*center)
            if occ is None:
                continue
            px, py = occ
            ellipse = Ellipse(xy=(px, py), width=120, height=80, angle=angle, fill=False,
                              edgecolor="orange", linewidth=2.5, alpha=0.85)
            self.ax.add_patch(ellipse)
            self.entry_artists.append(ellipse)
            self.entry_artists.append(
                self.ax.text(px, py, str(entry_id), color="orange", fontsize=12,
                             fontweight="bold", ha="center", va="center"))

    def get_object_artist(self, tid):
        artist = self.object_artists.get(tid)
        if artist is not None:
            return artist
        outer, = self.ax.plot([], [], color="orange", lw=1.5, alpha=0.6, zorder=25)
        inner, = self.ax.plot([], [], color="cyan", lw=2, zorder=30)
        arrow, = self.ax.plot([], [], color="yellow", lw=2, zorder=35)
        text = self.ax.text(0, 0, "", color="yellow", fontsize=8, ha="center")
        self.object_artists[tid] = (outer, inner, arrow, text)
        return self.object_artists[tid]

    # ==================================================
    # Bookkeeping
    # ==================================================
    def log_evidence(self):
        self.evidence_log.append({
            "frame": int(self.frame_idx), "timestamp": int(self.current_timestamp),
            "ttc": float(self.minimum_ttc), "trust": float(self.current_trust),
            "runtime": self.runtime_state, "decision": self.decision_action,
            "collision": bool(self.alert_collision), "near_miss": bool(self.near_miss),
            "failed": bool(self.failed_test),
        })

    def compute_prediction_consistency(self):
        def consistency(hist):
            if len(hist) < 5:
                return 1.0
            return sum(x == hist[-1] for x in hist) / len(hist)
        self.route_consistency = consistency(self.route_history)
        self.mode_consistency = consistency(self.mode_history)
        self.prediction_trust = (self.route_consistency + self.mode_consistency) * 0.5
        return self.prediction_trust

    # ==================================================
    # Decide
    # ==================================================
    def intersection_entry_check(self, frame):
        """Intersection entry gate, re-evaluated every frame.

        The AMR may not enter (and may not advance through) the
        intersection area unless ALL of the following hold:
          * the remaining route exits the polygon - a route that ends
            inside the intersection never grants entry from outside,
          * no forklift's predicted box collides with the robot box at
            any time of the remaining traversal (entry -> exit, or the
            robot's current position -> exit if it is already inside),
          * the active forklift may not occupy the intersection area at
            any time during the traversal window plus margin - it must
            not be, or arrive into, the same area while the robot is in
            it.

        Returns (can_enter, in_intersection, details).
        """
        info = {"d_entry": None, "d_exit": None, "t_entry": None, "t_exit": None,
                "reason": None, "blocking_track": None, "block_time": None}
        poly = (np.asarray(INTERSECTION_AREA_PX, dtype=float)
                if INTERSECTION_AREA_PX is not None else None)
        if poly is None or len(poly) < 3:
            return True, False, info
        path = self._path()
        if path is None or self.current_waypoint_idx >= len(path.waypoints):
            return True, False, info
        dt = self._frame_dt()
        if dt is None:
            return True, False, info
        robot_speed = max(1e-9, (path.speed * self.agent_speed_factor) / dt)   # px/s

        route = [np.array([self.agent_x, self.agent_y], dtype=float)]
        route += [np.asarray(p, dtype=float)
                  for p in path.waypoints[self.current_waypoint_idx:]]

        # cheap reject: route bbox vs. polygon bbox
        rr = np.vstack(route)       # (n, 2) — np.concatenate would flatten to (2n,)
        if (rr[:, 0].max() < poly[:, 0].min() or rr[:, 0].min() > poly[:, 0].max()
                or rr[:, 1].max() < poly[:, 1].min() or rr[:, 1].min() > poly[:, 1].max()):
            return True, False, info

        # first contiguous in-polygon run along the remaining route,
        # scanned only up to the intersection lookahead distance
        max_scan = robot_speed * INTERSECTION_LOOKAHEAD_SEC
        pts = [(0.0, bool(point_in_polygon(route[0], poly)))]
        travelled = 0.0
        truncated = False
        for i in range(len(route) - 1):
            p0, p1 = route[i], route[i + 1]
            seg = p1 - p0
            seg_len = float(np.linalg.norm(seg))
            if seg_len < 1e-9:
                continue
            steps = max(1, int(seg_len / INTERSECTION_ENTRY_SAMPLE_PX))
            for k in range(1, steps + 1):
                travelled += seg_len / steps
                if travelled > max_scan:
                    truncated = True
                    break
                pts.append((travelled, bool(point_in_polygon(p0 + seg * (k / steps), poly))))
            if truncated:
                break

        d_entry = d_exit = None
        run_started = False
        for d, ins in pts:
            if ins and not run_started:
                d_entry, run_started = d, True
            elif ins:
                d_exit = d
            elif run_started:
                break
        info["d_entry"] = d_entry
        info["d_exit"] = d_exit
        if d_entry is None:
            return True, False, info           # no entry within the lookahead

        in_intersection = d_entry <= INTERSECTION_ENTRY_SAMPLE_PX
        if d_exit is None:
            if in_intersection:
                return True, True, info        # already inside, route ends here (TTC still guards)
            if truncated:
                info["reason"] = "beyond_lookahead"
                return True, False, info       # entry too far to judge yet
            info["reason"] = "exit_not_guaranteed"
            return False, False, info

        t_entry = d_entry / robot_speed
        t_exit = d_exit / robot_speed
        info["t_entry"] = float(t_entry)
        info["t_exit"] = float(t_exit)
        t0 = max(0.0, t_entry - INTERSECTION_ENTRY_MARGIN_SEC)
        t1 = t_exit + INTERSECTION_ENTRY_MARGIN_SEC

        geo = _route_geometry(route)
        robot_box0 = self._robot_box()
        r_robot = float(np.max(np.linalg.norm(robot_box0 - robot_box0.mean(0), axis=1)))

        # (a) no forklift may collide with the robot during the remaining traversal
        for obj in frame.get("objects", []):
            tid = obj.get("track_id")
            fbox = self._forklift_box(obj)
            vel = (np.asarray(obj.get("velocity_world", [0.0, 0.0]), dtype=float)
                   * TTC_OBJ_VEL_SCALE)
            fc = fbox.mean(0)
            r_sum = r_robot + float(np.max(np.linalg.norm(fbox - fc, axis=1)))
            # pre-reject: the forklift's straight window-path must come near
            # the traversal corridor (slice sampled at 10 px + 15 px slack)
            sub = _route_slice(route, geo, d_entry, d_exit)
            e1, e2 = fc + vel * t_entry, fc + vel * t_exit
            d_min = min(_point_seg_dist(np.asarray(p, dtype=float), e1, e2) for p in sub)
            if d_min - 25.0 > r_sum:
                continue
            hit = self._entry_obj_collision(tid, obj, route, geo, d_entry,
                                            t_entry, t_exit, robot_speed,
                                            fbox, vel)
            if hit is not None:
                info.update(reason="traversal_collision", blocking_track=hit[0],
                            block_time=hit[1])
                return False, in_intersection, info

        # (b) the active forklift must not be (or arrive into) the area
        #     during the traversal window plus margin
        if self.active_track_id is not None:
            obj = next((o for o in frame.get("objects", [])
                        if o.get("track_id") == self.active_track_id), None)
            if obj is not None:
                fbox = self._forklift_box(obj)
                vel = (np.asarray(obj.get("velocity_world", [0.0, 0.0]), dtype=float)
                       * TTC_OBJ_VEL_SCALE)
                t = t0
                while t <= t1 + 1e-9:
                    if _boxes_intersect(fbox + vel * t, poly):
                        info.update(reason="active_forklift_in_area",
                                    blocking_track=obj["track_id"],
                                    block_time=round(float(t), 2))
                        return False, in_intersection, info
                    t += INTERSECTION_AREA_SAMPLE_S
        return True, in_intersection, info

    def _entry_obj_collision(self, tid, obj, route, geo, d_entry, t_entry,
                             t_exit, robot_speed, fbox, vel):
        if TTC_FAST_SCAN:
            hit = self._entry_obj_collision_fast(tid, obj, route, geo, d_entry,
                                                 t_entry, t_exit, robot_speed,
                                                 fbox, vel)
            if hit is not _AMBIGUOUS:
                return hit
        return self._entry_obj_collision_original(tid, route, geo, d_entry,
                                                  t_entry, t_exit, robot_speed,
                                                  fbox, vel)

    def _entry_obj_collision_original(self, tid, route, geo, d_entry, t_entry,
                                      t_exit, robot_speed, fbox, vel):
        t = t_entry
        while t <= t_exit + 1e-9:
            pos, angle = _pose_along_route(
                route, d_entry + robot_speed * (t - t_entry), geo=geo)
            if _boxes_intersect(
                    make_rotated_bbox(pos[0], pos[1], AMR_FOOTPRINT_PX[0],
                                      AMR_FOOTPRINT_PX[1], angle),
                    fbox + vel * t):
                return (tid, round(float(t), 2))
            t += TTC_STEP_S
        return None

    def _entry_obj_collision_fast(self, tid, obj, route, geo, d_entry, t_entry,
                                  t_exit, robot_speed, fbox, vel):
        G = []
        t = t_entry
        while t <= t_exit + 1e-9:
            G.append(t)
            t += TTC_STEP_S
        G = np.asarray(G, dtype=np.float64)
        n = len(G)
        centers = np.empty((n, 2), dtype=float)
        r1 = np.empty((n, 2), dtype=float)
        r2 = np.empty((n, 2), dtype=float)
        for k in range(n):
            pos, angle = _pose_along_route(
                route, d_entry + robot_speed * (G[k] - t_entry), geo=geo)
            centers[k] = pos
            a = np.deg2rad(angle)
            r1[k] = (math.cos(a), math.sin(a))
            r2[k] = (-math.sin(a), math.cos(a))
        hw_r, hl_r = 0.5 * AMR_FOOTPRINT_PX[0], 0.5 * AMR_FOOTPRINT_PX[1]
        f1, f2, hl_f, hw_f = _forklift_sat_axes(obj)
        fc = np.asarray(get_occ_center(obj), dtype=float)
        k, ambiguous = _sat_first_contact(centers, r1, r2, G, fc, vel,
                                          hw_r, hl_r, f1, f2, hw_f, hl_f)
        if ambiguous:
            return _AMBIGUOUS
        if k < 0:
            return None
        t_hit = float(G[k])
        pos, angle = _pose_along_route(
            route, d_entry + robot_speed * (t_hit - t_entry), geo=geo)
        if not _boxes_intersect(
                make_rotated_bbox(pos[0], pos[1], AMR_FOOTPRINT_PX[0],
                                  AMR_FOOTPRINT_PX[1], angle),
                fbox + vel * t_hit):
            return _AMBIGUOUS
        return (tid, round(t_hit, 2))     # original reports the step time, not the bisection

    def evaluate_scene_risk(self, frame):
        # ---- per-object TTC, computed once per frame ----
        # minimum_ttc     : forward-route simulation, all objects (scene
        #                   context / TTC-flicker basis, as before)
        # ttc_front       : forward-route simulation, forklifts ahead only
        #                   (forced AVOID_LEFT - a rear contact is not
        #                   avoidable by steering left)
        # ttc_stationary  : forklift's linear trajectory reaching the AMR
        #                   at its current pose (forklifts arriving from
        #                   behind / the side while the robot holds)
        # ttc_nearest     : min of the two above = "TTC to the nearest
        #                   forklift", the UNCONDITIONAL alert basis
        heading = self._heading_vec()
        self.minimum_ttc = np.inf
        self.ttc_front = np.inf
        self.ttc_stationary = np.inf
        for o in frame["objects"]:
            t = self.compute_ttc(o)
            if t < self.minimum_ttc:
                self.minimum_ttc = t
            if np.isfinite(t) and heading is not None:
                cx, cy = get_occ_center(o)
                if np.dot([cx - self.agent_x, cy - self.agent_y], heading) > 0:
                    self.ttc_front = min(self.ttc_front, t)
            ts = self.compute_ttc_stationary(o)
            if ts < self.ttc_stationary:
                self.ttc_stationary = ts
        self.ttc_nearest = min(self.minimum_ttc, self.ttc_stationary)
        self.ttc_history.append(self.minimum_ttc)

        mode = self.mode_info or {}
        mode_name = mode.get("mode")
        maneuver_conf = float(mode.get("mode_probs", {}).get(mode_name, 1.0))
        ttc_margin = FAIL_TTC_SEC * (1.0 - maneuver_conf)
        effective_ttc = max(0.0, self.minimum_ttc - ttc_margin)
        effective_ttc_front = max(0.0, self.ttc_front - ttc_margin)

        scene = SceneContext(
            timestamp=self.current_timestamp, frame_idx=self.frame_idx,
            active_track_id=self.active_track_id, frame=frame,
            route_prediction=self.route_info, maneuver_prediction=self.mode_info,
            ttc=effective_ttc,
            extra={"alert_ood": self.alert_ood, "viewer": self,
                   "INTERSECTION_AREA_PX": INTERSECTION_AREA_PX,
                   "track_history": TRACK_HISTORY, "track_bbox_model": TRACK_BBOX_MODEL},
        )
        self.supervisor_results = self.supervisor_manager.evaluate(scene)
        self.scenario_results = self.scenario_engine.evaluate(scene)

        by_name = {r.name: r for r in self.supervisor_results}
        bbox_score = by_name["bbox_uncertainty"].score if "bbox_uncertainty" in by_name else 0.0
        scenarios = {r.name: r for r in self.scenario_results}
        traj = scenarios.get("trajectory_conflict")
        intersection = scenarios.get("intersection_occupancy")
        topology_confidence = float((getattr(self, "topology_info", {}) or {}).get("confidence", 0.0))

        trust = self.decision_engine.compute_trust(self.supervisor_results)
        self.current_trust = trust
        levels = trust_levels()
        if trust < TRUST_UNSAFE:
            self.runtime_state = "UNSAFE"
        elif trust < levels["warning"]:
            self.runtime_state = "WARNING"
        elif trust < levels["normal"]:
            self.runtime_state = "DEGRADED"
        else:
            self.runtime_state = "NORMAL"

        policy = safety_policy(trust)
        ttc_horizon = policy["ttc_horizon"] * (1.0 + 0.5 * bbox_score)
        risk_threshold = policy["risk_threshold"]
        topology_threshold = policy["topology_threshold"]

        conflict_risk = min(1.0, (traj.score if traj else 0.0) * (1.0 + 0.5 * bbox_score))
        if np.isfinite(self.minimum_ttc) and self.minimum_ttc > 2.0 * TTC_HORIZON_BASE:
            conflict_risk *= topology_confidence / max(topology_threshold, 1e-6)

        intersection_risk = intersection.score if intersection else 0.0
        self.intersection_risk = intersection_risk
        conflict_count = traj.details.get("conflict_count", 0) if traj else 0

        if topology_confidence < (1.0 - topology_threshold):
            conflict_count = 0
            conflict_risk *= topology_confidence / max(topology_threshold, 1e-6)
        elif topology_confidence > topology_threshold:
            conflict_risk = min(1.0, conflict_risk * 1.25)

        plausibility = by_name.get("plausibility")
        if plausibility is not None and plausibility.flag:
            conflict_risk = max(conflict_risk, 0.25)

        # ---- configurable TTC alert / avoidance ----
        # the alert is unconditional: it fires in every runtime state
        # (PROCEED, waiting before the intersection, DEGRADED, ...) and
        # also for forklifts arriving from behind (stationary-AMR TTC)
        ttc_alert = bool(np.isfinite(self.ttc_nearest) and self.ttc_nearest < TTC_ALERT_SEC)
        ttc_avoid = bool(np.isfinite(effective_ttc_front) and effective_ttc_front < TTC_AVOID_SEC)

        # ---- intersection entry gate (hard: do not enter unless the whole
        #      remaining traversal is collision-free and the exit is
        #      guaranteed) ----
        entry_ok, in_intersection, entry_info = self.intersection_entry_check(frame)
        self.intersection_entry_info = entry_info
        self.intersection_blocked = (not entry_ok)

        force_degraded = self.runtime_state == "UNSAFE"
        ttc_intervention = False
        if not entry_ok:
            # WAIT_BEFORE_INTERSECTION is the action that actually stops
            # the robot (update_agent); YIELD/AVOID_LEFT do not.
            self.decision_action = "WAIT_BEFORE_INTERSECTION"
            ttc_intervention = True
        elif ttc_avoid:
            # hard avoidance: TTC below the avoid threshold
            self.decision_action, ttc_intervention = "AVOID_LEFT", True
        elif np.isfinite(effective_ttc_front) and effective_ttc_front < ttc_horizon:
            if conflict_count >= 2:
                self.decision_action, ttc_intervention = "YIELD", True
            elif conflict_count == 1:
                self.decision_action, ttc_intervention = "AVOID_LEFT", True

        if not ttc_intervention:
            if force_degraded:
                self.decision_action = "DEGRADED_MODE"
            elif conflict_count >= 2:
                self.decision_action = "YIELD"
            elif conflict_count == 1 and conflict_risk >= risk_threshold:
                self.decision_action = "AVOID_LEFT"
            elif intersection_risk >= risk_threshold:
                self.decision_action = "YIELD"
            else:
                self.decision_action = "PROCEED"

        self.warning_level = ("EMERGENCY" if conflict_risk > 0.90
                              else "WARNING" if conflict_risk > 0.50 else "NONE")
        if ttc_alert and self.warning_level in ("NONE", "WARNING"):
            self.warning_level = "ALERT"
        self.forklift_alert = self.decision_action != "PROCEED" or ttc_alert

        if self.decision_action == "WAIT_BEFORE_INTERSECTION":
            self.scenario_type = "INTERSECTION_BLOCKAGE"
        elif ttc_avoid:
            self.scenario_type = "COLLISION_AVOIDANCE"
        elif conflict_count > 0 and conflict_risk >= risk_threshold:
            self.scenario_type = "COLLISION_AVOIDANCE"
        elif intersection_risk >= risk_threshold:
            self.scenario_type = "INTERSECTION_BLOCKAGE"
        elif self.runtime_state == "UNSAFE":
            self.scenario_type = "TRUST_DEGRADATION"
        else:
            self.scenario_type = "NONE"

        self.scenario_risk = max(conflict_risk, intersection_risk, 1.0 - trust)
        self.near_miss = self.minimum_ttc < FAIL_TTC_SEC * 0.5 and not self.alert_collision

        intervention = self.decision_action != "PROCEED"
        self.failed_test = self.alert_collision or (effective_ttc < FAIL_TTC_SEC and not intervention)

    def runtime_snapshot(self):
        route = self.route_info or {}
        mode = self.mode_info or {}
        mode_name = mode.get("mode")
        maneuver_conf = mode.get("mode_probs", {}).get(mode_name) if mode_name is not None else None
        return {
            "action": self.decision_action,
            "scenario": getattr(self, "scenario_type", "NONE"),
            "risk": float(getattr(self, "scenario_risk", 0.0)),
            "runtime_state": self.runtime_state,
            "trust": float(self.current_trust),
            "ttc": float(self.minimum_ttc) if np.isfinite(self.minimum_ttc) else None,
            "ttc_front": float(self.ttc_front) if np.isfinite(self.ttc_front) else None,
            "ttc_stationary": float(self.ttc_stationary) if np.isfinite(self.ttc_stationary) else None,
            "ttc_nearest": float(self.ttc_nearest) if np.isfinite(self.ttc_nearest) else None,
            "intersection_blocked": bool(getattr(self, "intersection_blocked", False)),
            "intersection_entry": dict(getattr(self, "intersection_entry_info", {}) or {}),
            "collision": bool(self.alert_collision),
            "near_miss": bool(self.near_miss),
            "failed_test": bool(self.failed_test),
            "route_prob": route.get("prob"),
            "route_uncertainty": route.get("uncertainty"),
            "maneuver": mode_name,
            "maneuver_confidence": float(maneuver_conf) if maneuver_conf is not None else None,
            "topology_label": getattr(self, "display_label", None),
            "topology_confidence": (getattr(self, "topology_info", {}) or {}).get("confidence"),
        }

    # ==================================================
    # Geometry / TTC
    # ==================================================

    def _robot_box(self):
        """AMR footprint at the current pose, oriented along the heading.
        Memoised per frame/pose: it is needed once per object per frame."""
        key = (self.frame_idx, self.agent_x, self.agent_y,
               self.current_waypoint_idx, self.current_path_name)
        memo = self._robot_box_memo
        if memo is not None and memo[0] == key:
            return memo[1]
        angle = 0.0
        path = self._path()
        if path is not None and self.current_waypoint_idx < len(path.waypoints):
            tx, ty = path.waypoints[self.current_waypoint_idx]
            angle = math.degrees(math.atan2(ty - self.agent_y, tx - self.agent_x))
        box = make_rotated_bbox(self.agent_x, self.agent_y,
                                AMR_FOOTPRINT_PX[0], AMR_FOOTPRINT_PX[1], angle)
        self._robot_box_memo = (key, box)
        return box

    def _forklift_box(self, obj):
        """Forklift rotated bbox (nominal, or CI95-grown if TTC_USE_CI95)."""
        w = float(obj.get("bbox_width", 0.0))
        l = float(obj.get("bbox_length", 0.0))
        if TTC_USE_CI95:
            el, ew = uncertainty_bbox(obj["track_id"])
            l += 2.0 * el
            w += 2.0 * ew
        cx, cy = get_occ_center(obj)
        return make_rotated_bbox(cx, cy, w, l, float(obj.get("angle", 0.0)))

    def _cached_forklift_box(self, obj):
        key = (self.frame_idx, obj["track_id"])
        box = self._ttc_box_cache.get(key)
        if box is None:
            box = self._forklift_box(obj)
            self._ttc_box_cache[key] = box
        return box

    def _ttc_pose_pack(self):
        """(route, geo, S, centers, r1, r2) for the TTC step grid, memoized
        per frame/pose: shared by every object's scan within the frame."""
        key = (self.frame_idx, self.agent_x, self.agent_y,
               self.current_waypoint_idx, self.current_path_name)
        memo = self._ttc_pose_memo
        if memo is not None and memo[0] == key:
            return memo[1]
        path = self._path()
        if path is None or self.current_waypoint_idx >= len(path.waypoints):
            self._ttc_pose_memo = (key, None)
            return None
        dt = self._frame_dt()
        if dt is None:
            self._ttc_pose_memo = (key, None)
            return None
        robot_speed = (path.speed * self.agent_speed_factor) / dt
        route = ([np.array([self.agent_x, self.agent_y])]
                 + [np.asarray(p, dtype=float) for p in
                    path.waypoints[self.current_waypoint_idx:]])
        geo = _route_geometry(route)
        S = _ttc_step_grid(TTC_HORIZON_MAX)
        n = len(S)
        centers = np.empty((n, 2), dtype=float)
        r1 = np.empty((n, 2), dtype=float)
        r2 = np.empty((n, 2), dtype=float)
        for k in range(n):
            pos, angle = _pose_along_route(route, robot_speed * S[k], geo=geo)
            centers[k] = pos
            a = np.deg2rad(angle)
            r1[k] = (math.cos(a), math.sin(a))
            r2[k] = (-math.sin(a), math.cos(a))
        pack = (route, geo, S, centers, r1, r2)
        self._ttc_pose_memo = (key, pack)
        return pack

    def compute_ttc(self, obj):
        if TTC_FAST_SCAN:
            r = self._compute_ttc_fast(obj)
            if r is not _AMBIGUOUS:
                return r
        return self.compute_ttc_original(obj)

    def _compute_ttc_fast(self, obj):
        path = self._path()
        if (path is None or self.current_waypoint_idx >= len(path.waypoints)
                or len(tracks) < 2):
            return _AMBIGUOUS
        dt = self._frame_dt()
        if dt is None:
            return _AMBIGUOUS
        robot_speed = (path.speed * self.agent_speed_factor) / dt
        horizon = TTC_HORIZON_MAX

        robot_box = self._robot_box()
        forklift_box = self._cached_forklift_box(obj)
        if _boxes_intersect(robot_box, forklift_box):
            return 0.0

        obj_vel = (np.asarray(obj.get("velocity_world", [0.0, 0.0]), dtype=float)
                   * TTC_OBJ_VEL_SCALE)
        pm = self._ttc_pose_pack()
        if pm is None:
            return _AMBIGUOUS
        route, geo, S, centers, r1, r2 = pm
        reach = robot_speed * horizon

        cx, cy = get_occ_center(obj)
        r_sum = (float(np.max(np.linalg.norm(robot_box - robot_box.mean(0), axis=1)))
                 + float(np.max(np.linalg.norm(forklift_box - forklift_box.mean(0), axis=1))))
        d_min = _route_min_dist(route, reach, (cx, cy))
        if d_min - 10.0 - float(np.linalg.norm(obj_vel)) * horizon > r_sum:
            return np.inf

        hw_r, hl_r = 0.5 * AMR_FOOTPRINT_PX[0], 0.5 * AMR_FOOTPRINT_PX[1]
        f1, f2, hl_f, hw_f = _forklift_sat_axes(obj)
        fc = np.array([cx, cy]) 
        k, ambiguous = _sat_first_contact(centers, r1, r2, S, fc, obj_vel,
                                          hw_r, hl_r, f1, f2, hw_f, hl_f)
        if ambiguous:
            return _AMBIGUOUS
        if k < 0:
            return np.inf
        t_hit = float(S[k])
        pos, angle = _pose_along_route(route, robot_speed * t_hit, geo=geo)
        if not _boxes_intersect(
                make_rotated_bbox(pos[0], pos[1], AMR_FOOTPRINT_PX[0],
                                  AMR_FOOTPRINT_PX[1], angle),
                forklift_box + obj_vel * t_hit):
            return _AMBIGUOUS                       # measure-zero: original decides
        lo, hi = t_hit - TTC_STEP_S, t_hit          # original bisection, original boxes
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            pmid, amid = _pose_along_route(route, robot_speed * mid, geo=geo)
            if _boxes_intersect(
                    make_rotated_bbox(pmid[0], pmid[1], AMR_FOOTPRINT_PX[0],
                                      AMR_FOOTPRINT_PX[1], amid),
                    forklift_box + obj_vel * mid):
                hi = mid
            else:
                lo = mid
        return hi

    def compute_ttc_original(self, obj):
        """Time-to-collision of the AMR footprint box against the forklift's
        bounding box, with the robot following its ACTUAL remaining path
        (waypoints included) - so a forklift ahead of an upcoming corner is
        already counted several seconds in advance instead of popping from
        N/A to <1 s at the corner."""
        path = self._path()
        if (path is None or self.current_waypoint_idx >= len(path.waypoints)
                or len(tracks) < 2):
            return np.inf
        dt = self._frame_dt()
        if dt is None:
            return np.inf

        robot_speed = (path.speed * self.agent_speed_factor) / dt      # px / s
        horizon = TTC_HORIZON_MAX

        robot_box = self._robot_box()
        forklift_box = self._cached_forklift_box(obj)
        if _boxes_intersect(robot_box, forklift_box):
            return 0.0

        obj_vel = (np.asarray(obj.get("velocity_world", [0.0, 0.0]), dtype=float)
                   * TTC_OBJ_VEL_SCALE)                                # px / s
        route = ([np.array([self.agent_x, self.agent_y])]
                 + [np.asarray(p, dtype=float) for p in
                    path.waypoints[self.current_waypoint_idx:]])
        geo = _route_geometry(route)
        reach = robot_speed * horizon

        # O(n) pre-rejection: during the horizon the forklift center can
        # travel at most |obj_vel| * horizon; if every reachable route point
        # stays further than r_sum away from that whole envelope, the boxes
        # can never touch
        cx, cy = get_occ_center(obj)
        r_sum = (float(np.max(np.linalg.norm(robot_box - robot_box.mean(0), axis=1)))
                 + float(np.max(np.linalg.norm(forklift_box - forklift_box.mean(0), axis=1))))
        d_min = _route_min_dist(route, reach, (cx, cy))
        if d_min - 10.0 - float(np.linalg.norm(obj_vel)) * horizon > r_sum:
            return np.inf

        # advance the robot along the path, the forklift linearly
        t = 0.0
        while t < horizon - 1e-9:
            t += TTC_STEP_S
            pos, angle = _pose_along_route(route, robot_speed * t, geo=geo)
            if _boxes_intersect(
                    make_rotated_bbox(pos[0], pos[1], AMR_FOOTPRINT_PX[0],
                                      AMR_FOOTPRINT_PX[1], angle),
                    forklift_box + obj_vel * t):
                lo, hi = t - TTC_STEP_S, t            # bisect the contact instant
                for _ in range(7):
                    mid = 0.5 * (lo + hi)
                    pm, am = _pose_along_route(route, robot_speed * mid, geo=geo)
                    if _boxes_intersect(
                            make_rotated_bbox(pm[0], pm[1], AMR_FOOTPRINT_PX[0],
                                              AMR_FOOTPRINT_PX[1], am),
                            forklift_box + obj_vel * mid):
                        hi = mid
                    else:
                        lo = mid
                return hi
        return np.inf

    def compute_ttc_stationary(self, obj):
        if TTC_FAST_SCAN:
            r = self._compute_ttc_stationary_fast(obj)
            if r is not _AMBIGUOUS:
                return r
        return self.compute_ttc_stationary_original(obj)

    def _compute_ttc_stationary_fast(self, obj):
        robot_box = self._robot_box()
        forklift_box = self._cached_forklift_box(obj)
        if _boxes_intersect(robot_box, forklift_box):
            return 0.0
        vel = (np.asarray(obj.get("velocity_world", [0.0, 0.0]), dtype=float)
               * TTC_OBJ_VEL_SCALE)
        v_norm = float(np.linalg.norm(vel))
        if v_norm < 1e-9:
            return np.inf
        horizon = TTC_HORIZON_MAX
        rc = robot_box.mean(0)
        fc = forklift_box.mean(0)
        r_sum = (float(np.max(np.linalg.norm(robot_box - rc, axis=1)))
                 + float(np.max(np.linalg.norm(forklift_box - fc, axis=1))))
        df0 = fc - rc
        closing = float(np.dot(df0, vel))
        if closing >= 0:
            return np.inf
        t_ca = min(horizon, -closing / (v_norm * v_norm))
        d_ca = float(np.linalg.norm(df0 + vel * t_ca))
        if d_ca - 10.0 > r_sum:
            return np.inf

        angle = 0.0
        path = self._path()
        if path is not None and self.current_waypoint_idx < len(path.waypoints):
            tx, ty = path.waypoints[self.current_waypoint_idx]
            angle = math.degrees(math.atan2(ty - self.agent_y, tx - self.agent_x))
        a = np.deg2rad(angle)
        r1 = np.array([math.cos(a), math.sin(a)])
        r2 = np.array([-math.sin(a), math.cos(a)])
        hw_r, hl_r = 0.5 * AMR_FOOTPRINT_PX[0], 0.5 * AMR_FOOTPRINT_PX[1]
        f1, f2, hl_f, hw_f = _forklift_sat_axes(obj)

        S = _ttc_step_grid(horizon)
        n = len(S)
        rc_sat = np.array([self.agent_x, self.agent_y])
        cx, cy = get_occ_center(obj)
        fc_sat = np.array([cx, cy])
        k, ambiguous = _sat_first_contact(
            np.broadcast_to(rc_sat, (n, 2)), np.broadcast_to(r1, (n, 2)),
            np.broadcast_to(r2, (n, 2)), S, fc_sat, vel,
            hw_r, hl_r, f1, f2, hw_f, hl_f)

        if ambiguous:
            return _AMBIGUOUS
        if k < 0:
            return np.inf
        t_hit = float(S[k])
        if not _boxes_intersect(robot_box, forklift_box + vel * t_hit):
            return _AMBIGUOUS
        lo, hi = t_hit - TTC_STEP_S, t_hit
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            if _boxes_intersect(robot_box, forklift_box + vel * mid):
                hi = mid
            else:
                lo = mid
        return hi

    def compute_ttc_stationary_original(self, obj):
        """TTC assuming the AMR stays at its current pose: the time until
        the forklift's linear trajectory reaches the AMR footprint.  Catches
        forklifts arriving from behind or the side that the forward-route
        simulation (compute_ttc) never touches - relevant whenever the robot
        may hold position (e.g. waiting before the intersection) and the
        alert must still fire."""
        robot_box = self._robot_box()
        forklift_box = self._cached_forklift_box(obj)
        if _boxes_intersect(robot_box, forklift_box):
            return 0.0
        vel = (np.asarray(obj.get("velocity_world", [0.0, 0.0]), dtype=float)
               * TTC_OBJ_VEL_SCALE)                                # px / s
        v_norm = float(np.linalg.norm(vel))
        if v_norm < 1e-9:
            return np.inf                      # stationary and not touching: never
        horizon = TTC_HORIZON_MAX
        rc = robot_box.mean(0)
        fc = forklift_box.mean(0)
        r_sum = (float(np.max(np.linalg.norm(robot_box - rc, axis=1)))
                 + float(np.max(np.linalg.norm(forklift_box - fc, axis=1))))
        df = fc - rc                           # robot center -> forklift center
        closing = float(np.dot(df, vel))
        if closing >= 0:
            return np.inf                      # moving away; t=0 already checked
        t_ca = min(horizon, -closing / (v_norm * v_norm))
        d_ca = float(np.linalg.norm(df + vel * t_ca))
        if d_ca - 10.0 > r_sum:
            return np.inf
        t = 0.0
        while t < horizon - 1e-9:
            t += TTC_STEP_S
            if _boxes_intersect(robot_box, forklift_box + vel * t):
                lo, hi = t - TTC_STEP_S, t
                for _ in range(7):
                    mid = 0.5 * (lo + hi)
                    if _boxes_intersect(robot_box, forklift_box + vel * mid):
                        hi = mid
                    else:
                        lo = mid
                return hi
        return np.inf

    def get_offset_target(self, tx, ty):
        path = self._path()
        if path is None or self.current_waypoint_idx <= 0:
            return tx, ty
        px, py = path.waypoints[self.current_waypoint_idx - 1]
        dx, dy = tx - px, ty - py
        dist = np.hypot(dx, dy)
        if dist < 1e-6:
            return tx, ty
        return (tx + (-dy / dist) * self.current_lane_offset,
                ty + (dx / dist) * self.current_lane_offset)

    def snap_agent_to_active_path(self):
        path = self._path()
        if path is None or len(path.waypoints) < 2:
            return
        self.agent_x, self.agent_y = map(float, path.waypoints[0])
        self.agent_start_x, self.agent_start_y = self.agent_x, self.agent_y
        self.current_waypoint_idx = 1

    # ==================================================
    # Dynamic drawing
    # ==================================================
    def draw_robot_path(self):
        path = self._path()
        if path is None or not path.waypoints:
            return
        xs = [p[0] for p in path.waypoints]
        ys = [p[1] for p in path.waypoints]
        if self.path_line is None:
            self.path_line, = self.ax.plot(xs, ys, "--", color="yellow",
                                           linewidth=2, alpha=0.8, zorder=40)
            self.path_points = self.ax.scatter(xs, ys, s=60, c="red", zorder=45)
            self.path_target = self.ax.scatter([], [], s=150, c="lime", marker="*", zorder=50)
        else:
            self.path_line.set_data(xs, ys)
            self.path_points.set_offsets(np.c_[xs, ys])
        if self.current_waypoint_idx < len(path.waypoints):
            tx, ty = path.waypoints[self.current_waypoint_idx]
            self.path_target.set_offsets([[tx, ty]])

    def draw_active_trajectory(self):
        if self.trajectory_artist:
            try:
                self.trajectory_artist.remove()
            except Exception:
                pass
            self.trajectory_artist = None
        self.current_traj_len = 0
        tid = self.active_track_id
        if tid is None:
            return
        idxs = TRACK_HISTORY_IDX.get(tid)
        if idxs is None:
            return
        end = int(np.searchsorted(idxs, self.frame_idx, side="right"))
        history = TRACK_HISTORY.get(tid, [])[:end]
        self.current_traj_len = len(history)
        if len(history) < 2:
            return
        self.trajectory_artist, = self.ax.plot([p[1] for p in history], [p[2] for p in history],
                                               color="yellow", linewidth=3, alpha=0.9, zorder=50)

    def draw_objects(self, frame):
        visible = set()
        for obj in frame["objects"]:
            tid = obj["track_id"]
            visible.add(tid)
            cx, cy = get_occ_center(obj)
            angle = float(obj["angle"])
            width, length = float(obj["bbox_width"]), float(obj["bbox_length"])
            expand_l, expand_w = uncertainty_bbox(tid)
            inner = make_rotated_bbox(cx, cy, width, length, angle)
            outer = make_rotated_bbox(cx, cy, width + 2 * expand_w, length + 2 * expand_l, angle)
            outer_a, inner_a, arrow_a, text_a = self.get_object_artist(tid)
            outer_a.set_data(outer[:, 0], outer[:, 1])
            inner_a.set_data(inner[:, 0], inner[:, 1])
            is_active = tid == self.active_track_id
            inner_a.set_color("lime" if is_active else "cyan")
            inner_a.set_linewidth(3 if is_active else 2)
            vx, vy = obj["velocity_world"]
            if np.hypot(vx, vy) > 0.05:
                hx = cx + 40 * np.cos(np.deg2rad(angle))
                hy = cy + 40 * np.sin(np.deg2rad(angle))
                arrow_a.set_data([cx, hx], [cy, hy])
                arrow_a.set_visible(True)
            else:
                arrow_a.set_visible(False)
            text_a.set_position((cx, cy))
            text_a.set_text(str(tid))
            text_a.set_visible(True)
        for tid, artists in self.object_artists.items():
            for a in artists:
                a.set_visible(tid in visible)
        self.track_ids_current = list(visible)

    def load_bev_image(self, timestamp):
        mask_file = mask_lookup.get(timestamp)
        if mask_file is None:
            return
        self.img.set_data(cv2.imread(os.path.join(MASK_FOLDER, mask_file), cv2.IMREAD_GRAYSCALE))

    # ==================================================
    # Mouse interaction
    # ==================================================
    def on_press(self, event):
        if event.inaxes != self.ax or event.xdata is None or event.ydata is None:
            return
        if self.path_edit_mode:
            path = self._path()
            if path is None:
                return
            if event.button == 1:                                  # add waypoint
                path.waypoints.append((float(event.xdata), float(event.ydata)))
            elif event.button == 3 and path.waypoints:             # delete nearest
                px, py = float(event.xdata), float(event.ydata)
                nearest = min(range(len(path.waypoints)),
                              key=lambda i: (path.waypoints[i][0] - px) ** 2
                                          + (path.waypoints[i][1] - py) ** 2)
                path.waypoints.pop(nearest)
            self.update_frame(self.frame_idx)
            return
        dx, dy = event.xdata - self.agent_x, event.ydata - self.agent_y
        if dx * dx + dy * dy < 400:
            self.dragging = True

    def on_motion(self, event):
        if not self.dragging or event.xdata is None or event.ydata is None:
            return
        self.agent_x, self.agent_y = float(event.xdata), float(event.ydata)
        self.vehicle_dot.set_data([self.agent_x], [self.agent_y])
        self.draw_idle()

    def on_release(self, event):
        if not self.dragging:
            return
        self.dragging = False
        self.agent_start_x, self.agent_start_y = self.agent_x, self.agent_y
        path = self._path()
        if path is not None and len(path.waypoints) >= 2:
            nearest = min(range(len(path.waypoints)),
                          key=lambda i: (path.waypoints[i][0] - self.agent_x) ** 2
                                        + (path.waypoints[i][1] - self.agent_y) ** 2)
            self.current_waypoint_idx = max(1, nearest)
        self.active_track_id = None
        self._last_lookup_key = None

    # ==================================================
    # Agent movement
    # ==================================================
    def update_agent(self):
        self.current_lane_offset += np.clip(self.target_lane_offset - self.current_lane_offset,
                                            -4.0, 4.0)
        if (self.dragging
                or self.decision_action in ("WAIT_BEFORE_INTERSECTION", "DEGRADED_MODE")):
            return
        path = self._path()
        if path is None or len(path.waypoints) < 2:
            return
        if self.current_waypoint_idx <= 0 or self.current_waypoint_idx >= len(path.waypoints):
            self.snap_agent_to_active_path()

        remaining = path.speed * self.agent_speed_factor
        while remaining > 0:
            if self.current_waypoint_idx >= len(path.waypoints):
                self.current_waypoint_idx = 1
                self.agent_x, self.agent_y = path.waypoints[0]
                self.active_track_id = None
                self._last_lookup_key = None
                best_ttc, replacement = np.inf, None
                for obj in tracks[self.frame_idx]["objects"]:
                    t = self.compute_ttc(obj)
                    if t < best_ttc:
                        best_ttc, replacement = t, obj["track_id"]
                self.active_track_id = replacement
                return
            tx, ty = self.get_offset_target(*path.waypoints[self.current_waypoint_idx])
            dx, dy = tx - self.agent_x, ty - self.agent_y
            dist = math.hypot(dx, dy)
            if dist < 1.0:
                self.current_waypoint_idx += 1
                continue
            step = min(remaining, dist)
            self.agent_x += dx * step / dist
            self.agent_y += dy * step / dist
            remaining -= step
            if step == dist:
                self.current_waypoint_idx += 1

        if abs(self.current_lane_offset) < 0.5:
            if 0 < self.current_waypoint_idx < len(path.waypoints):
                p0 = np.array(path.waypoints[self.current_waypoint_idx - 1], dtype=float)
                p1 = np.array(path.waypoints[self.current_waypoint_idx], dtype=float)
                seg = p1 - p0
                seg_len2 = np.dot(seg, seg)
                if seg_len2 > 1e-6:
                    t = np.clip(np.dot(np.array([self.agent_x, self.agent_y]) - p0, seg) / seg_len2,
                                0.0, 1.0)
                    proj = p0 + t * seg
                    self.agent_x, self.agent_y = float(proj[0]), float(proj[1])

    # ==================================================
    # Scene observation / prediction
    # ==================================================
    def get_relevant_cameras(self):
        path = self._path()
        if path is None or len(path.waypoints) < 2:
            return []
        budget = path.speed * self.agent_speed_factor * 8.0
        cameras = {str(c) for c in getcamid((self.agent_y, self.agent_x))}
        px, py = self.agent_x, self.agent_y
        remaining = budget
        for idx in range(self.current_waypoint_idx, len(path.waypoints)):
            tx, ty = path.waypoints[idx]
            seg_len = math.hypot(tx - px, ty - py)
            if remaining <= 0:
                break
            if seg_len < 1e-6:
                px, py = tx, ty
                continue
            use_len = min(seg_len, remaining)
            samples = max(2, int(use_len / 20))
            ratio = use_len / seg_len
            for k in range(samples + 1):
                a = (k / samples) * ratio
                cameras.update(str(c) for c in
                               getcamid((py + a * (ty - py), px + a * (tx - px))))
            remaining -= use_len
            px, py = tx, ty
        return sorted(cameras)

    def compute_scene_info(self, frame):
        self.alert_collision = False
        self.alert_ood = None
        self.relevant_cameras = self.get_relevant_cameras()
        self.alert_cam = ",".join(self.relevant_cameras) if self.relevant_cameras else None

        ts = int(self.current_timestamp)
        worst = -1.0
        for cam in self.relevant_cameras:
            scores, keys = load_ood(cam)
            if not len(keys):
                continue
            delta = np.abs(keys - ts)
            idx = int(delta.argmin())
            if delta[idx] > 1000:                      # OOD match window (ms)
                continue
            result = scores.get(int(keys[idx]))
            if result is not None and result[0] > worst:
                worst, self.alert_ood = result[0], result

        robot_box = self._robot_box()
        for obj in frame["objects"]:
            if _boxes_intersect(robot_box, self._forklift_box(obj)):
                self.alert_collision = True
                break

    def lookup_predictions(self):
        key = (self.current_timestamp, self.active_track_id)
        if key == self._last_lookup_key:
            return
        self._last_lookup_key = key
        self.route_info = self.mode_info = None
        if self.active_track_id is None or self.current_timestamp is None:
            return
        pred = prediction_lookup.get(int(self.current_timestamp), {}).get(int(self.active_track_id))
        if pred:
            if pred.get("track_id") != self.active_track_id:
                print("[WARN] TRACK MISMATCH", pred.get("track_id"), self.active_track_id)
        if pred is None:
            return
        self.route_info = pred.get("route")
        self.mode_info = pred
        self.display_label = pred.get("display_label")
        self.topology_info = pred.get("topology", {})

        route = self.route_info
        if route is not None:
            self.route_history.append((int(route.get("from", -1)), int(route.get("to", -1))))
        mode_name = pred.get("mode")
        if mode_name is not None:
            self.mode_history.append(str(mode_name))
        self.compute_prediction_consistency()

    # ==================================================
    # Main frame update
    # ==================================================
    def update_frame(self, idx):
        if abs(idx - self.frame_idx) > 1:
            self.ttc_history.clear()      # seek: a gap in history is not flicker
        if idx != self.frame_idx:
            self._ttc_box_cache.clear()   # per-frame forklift-box memo
        self._robot_box_memo = None       # per-frame robot-box memo
        self._ttc_pose_memo = None
        self.frame_idx = idx
        frame = tracks[idx]
        self.current_timestamp = frame["timestamp"]
        self.load_bev_image(self.current_timestamp)
        self.draw_objects(frame)
        self.compute_scene_info(frame)      # 1. observe
        self.lookup_predictions()           # 2. predict
        self.evaluate_scene_risk(frame)     # 3. decide
        self.update_agent()                 # 4. act
        self.vehicle_dot.set_data([self.agent_x], [self.agent_y])
        self.log_evidence()
        self.draw_active_trajectory()
        self.draw_robot_path()
        self.draw_idle()

# ==========================================================
# MAIN WINDOW + INFO PANEL
# ==========================================================
SCENARIO_META = {
    "NONE":                  ("PROCEED",              "#2e7d32", "No Hazard"),
    "COLLISION_AVOIDANCE":   ("AVOIDING FORKLIFT",    "#fbc02d", "Corridor Conflict"),
    "INTERSECTION_BLOCKAGE": ("WAIT AT INTERSECTION", "#fb8c00", "Intersection Conflict"),
    "TRUST_DEGRADATION":     ("DEGRADED MODE",        "#d32f2f", "Trust Degradation"),
}

SCENARIO_EXPLANATIONS = {
    "NONE": "No hazardous scenario is currently predicted.",
    "COLLISION_AVOIDANCE": ("Forklift trajectory is predicted to intersect the AMR corridor. "
                            "Avoidance manoeuvre is required."),
    "INTERSECTION_BLOCKAGE": ("Occupancy prediction indicates simultaneous intersection usage. "
                              "AMR shall wait before entering."),
    "TRUST_DEGRADATION": ("Prediction or perception confidence below safe threshold. "
                          "Reduced autonomy activated."),
}


class MainWindow(QMainWindow):

    @staticmethod
    def _banner_style(scenario):
        _, color, _ = SCENARIO_META.get(scenario, ("UNKNOWN", "#777777", scenario))
        return (f"background:{color};color:white;font-size:18px;"
                "font-weight:bold;padding:8px;border-radius:4px;")

    def __init__(self):
        super().__init__()
        self.setWindowTitle("TUVE MVP – Viewer")
        self.resize(1200, 900)

        self.viewer = MVPViewer()
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.next_frame)

        # --- controls
        self.play_btn = QPushButton("▶ Play")
        self.reset_btn = QPushButton("🔄 Reset")
        self.load_btn = QPushButton("📂 Load")
        self.load_scenario2_btn = QPushButton("Load Scenario 2 Test")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, NUM_FRAMES - 1)
        self.new_path_btn = QPushButton("New Path")
        self.save_path_btn = QPushButton("Save Paths")
        self.load_path_btn = QPushButton("Load Paths")
        self.edit_path_btn = QPushButton("Edit Path")
        self.path_select = QComboBox()
        self.path_select.addItems(DEFAULT_PATHS)
        self.window_select = QComboBox()
        self.scenario2_windows = {}
        self.speed_select = QComboBox()
        self.speed_select.addItems(["0.5x", "1x", "2x", "5x", "10x"])
        self.speed_select.setCurrentText("1x")
        self.object_select = QComboBox()
        self.label_frame = QLabel("Frame: 0")
        self.of_map_btn = QPushButton("🎥 OF Map")
        self.of_map_btn.setCheckable(True)

        # --- info labels
        self.label_result_banner = QLabel("PASS")
        self.label_result_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label_result_banner.setStyleSheet(self._banner_style("NONE"))
        self.label_state = QLabel("State: NORMAL")
        self.label_scenario = QLabel("Scenario: None")
        self.label_risk = QLabel("Risk: LOW")
        self.label_action = QLabel("Action: PROCEED")
        self.label_warning = QLabel("Warning: NONE")
        self.label_trust = QLabel("Trust: 1.00")
        self.label_trust_reason = QLabel("Trust Assessment: OK")
        self.label_ttc = QLabel("TTC: N/A")
        self.label_explanation = QLabel("No active scenario.")
        self.label_explanation.setWordWrap(True)
        self.label_object = QLabel("Forklift: -")
        self.label_route = QLabel("Route: -")
        self.label_route_prob = QLabel("Route Prob: -")
        self.label_route_unc = QLabel("Route Uncertainty: -")
        self.label_mode = QLabel("Maneuver: -")
        self.label_mode_prob = QLabel("Maneuver Confidence: -")
        self.label_cam = QLabel("Camera: -")
        self.label_ood = QLabel("OOD: -")
        self.label_bbox_unc = QLabel("CI95 Unc: -")
        self.label_ttc_flick = QLabel("TTC Flicker: -")
        self.label_of = QLabel("OF Agreement: -")

        # --- layout ---
        def _hdr(text):
            lab = QLabel(text)
            lab.setStyleSheet("font-weight:bold;")
            return lab

        ctrl = QVBoxLayout()

        # playback (one row instead of three stacked buttons)
        row = QHBoxLayout()
        row.addWidget(self.load_btn)
        row.addWidget(self.play_btn)
        row.addWidget(self.reset_btn)
        ctrl.addLayout(row)
        ctrl.addWidget(self.label_frame)
        ctrl.addWidget(self.slider)

        # AMR path library (2x2 button grid instead of four rows)
        ctrl.addWidget(_hdr("AMR Path"))
        ctrl.addWidget(self.path_select)
        grid = QGridLayout()
        grid.addWidget(self.new_path_btn, 0, 0)
        grid.addWidget(self.save_path_btn, 0, 1)
        grid.addWidget(self.load_path_btn, 1, 0)
        grid.addWidget(self.edit_path_btn, 1, 1)
        ctrl.addLayout(grid)
        ctrl.addWidget(self.load_scenario2_btn)

        # scenario window / speed / active forklift
        ctrl.addWidget(_hdr("Scenario Window"))
        ctrl.addWidget(self.window_select)
        row = QHBoxLayout()
        row.addWidget(QLabel("Speed"))
        row.addWidget(self.speed_select)
        ctrl.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("Forklift"))
        row.addWidget(self.object_select)
        ctrl.addLayout(row)
        ctrl.addSpacing(6)

        # status block – compact, always visible, nothing squeezed
        ctrl.addWidget(self.label_result_banner)
        ctrl.addWidget(self.label_scenario)
        sgrid = QGridLayout()
        sgrid.addWidget(self.label_state, 0, 0)
        sgrid.addWidget(self.label_risk, 0, 1)
        sgrid.addWidget(self.label_ttc, 1, 0)
        sgrid.addWidget(self.label_trust, 1, 1)
        ctrl.addLayout(sgrid)
        for w in (self.label_action, self.label_warning, self.label_trust_reason):
            ctrl.addWidget(w)

        # detailed readouts – scrollable, so they can never be cut off
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        detail = QWidget()
        dlay = QVBoxLayout()
        dlay.setContentsMargins(0, 0, 0, 0)
        dlay.addWidget(_hdr("Assessment"))
        dlay.addWidget(self.label_explanation)
        dlay.addSpacing(6)
        dlay.addWidget(_hdr("Prediction"))
        for w in (self.label_object, self.label_route, self.label_route_prob,
                  self.label_route_unc, self.label_mode, self.label_mode_prob):
            dlay.addWidget(w)
        dlay.addSpacing(6)
        dlay.addWidget(_hdr("Diagnostics"))
        for w in (self.label_cam, self.label_ood, self.label_bbox_unc,
                  self.label_ttc_flick, self.label_of):
            dlay.addWidget(w)
        dlay.addStretch(1)
        detail.setLayout(dlay)
        scroll.setWidget(detail)
        ctrl.addWidget(scroll, 1)

        main = QHBoxLayout()
        main.addWidget(self.viewer, 1)
        side = QWidget()
        side.setLayout(ctrl)
        side.setFixedWidth(250)
        main.addWidget(side)
        root = QWidget()
        root.setLayout(main)
        self.setCentralWidget(root)

        # --- signals
        self.play_btn.clicked.connect(self.toggle)
        self.reset_btn.clicked.connect(self.reset)
        self.slider.valueChanged.connect(self.seek)
        self.speed_select.currentTextChanged.connect(self.change_speed)
        self.object_select.currentTextChanged.connect(self.change_object)
        self.path_select.currentTextChanged.connect(self.change_path)
        self.edit_path_btn.clicked.connect(self.toggle_path_edit)
        self.new_path_btn.clicked.connect(self.create_new_path)
        self.save_path_btn.clicked.connect(self.save_path_library)
        self.load_path_btn.clicked.connect(self.load_path_library)
        self.load_scenario2_btn.clicked.connect(self.load_scenario2_test_pack)
        self.window_select.currentTextChanged.connect(self.apply_scenario2_window)
        self.of_map_btn.toggled.connect(self.toggle_of_window)

        self.of_monitor = None
        if os.environ.get("TUVE_OF_MONITOR") == "1":
            self.of_map_btn.setChecked(True)   # auto-open on start


    # ------------------- scenario-2 test pack -------------------
    def apply_scenario2_window(self, name):
        w = self.scenario2_windows[name]
        self.viewer.active_track_id = w["focus_track_id"]
        self.viewer._last_lookup_key = None
        frame_idx = w["window_start_frame"]
        self.slider.setValue(frame_idx)
        self.viewer.update_frame(frame_idx)
        self.refresh_info_panel()

    def load_scenario2_test_pack(self):
        with open("./scenario_data/robot_reference_paths_scenario_2.json") as f:
            paths = json.load(f)
        DEFAULT_PATHS.clear()
        for name, p in paths.items():
            DEFAULT_PATHS[name] = make_robot_path(name, p, dedup=False)
        with open("./scenario_data/scenario_2_candidate_windows.json") as f:
            windows = json.load(f)
        self.scenario2_windows = {w["id"]: w for w in windows["windows"]}
        self.path_select.clear()
        self.path_select.addItems(DEFAULT_PATHS)
        self.window_select.clear()
        self.window_select.addItems(self.scenario2_windows)

    # ------------------- OF monitor window -------------------
    def toggle_of_window(self, checked):
        if checked:
            if self.of_monitor is None:
                self.of_monitor = OFMonitorWindow(self)
            self.of_monitor.show()
            self.of_monitor.update()
        elif self.of_monitor is not None:
            self.of_monitor.hide()

    # ------------------- path library -------------------
    def save_path_library(self):
        save_paths()

    def load_path_library(self):
        load_paths()
        self.path_select.blockSignals(True)
        self.path_select.clear()
        self.path_select.addItems(DEFAULT_PATHS)
        self.path_select.blockSignals(False)
        if self.path_select.count():
            self.path_select.setCurrentIndex(0)
            self.viewer.current_path_name = self.path_select.currentText()
            self.viewer.snap_agent_to_active_path()
            self.viewer.update_frame(self.viewer.frame_idx)

    def create_new_path(self):
        idx = 1
        while f"Path_{idx}" in DEFAULT_PATHS:
            idx += 1
        name = f"Path_{idx}"
        DEFAULT_PATHS[name] = RobotPath(name)
        self.path_select.addItem(name)
        self.path_select.setCurrentText(name)

    def toggle_path_edit(self):
        self.viewer.path_edit_mode = not self.viewer.path_edit_mode
        path = DEFAULT_PATHS[self.viewer.current_path_name]
        if self.viewer.path_edit_mode:
            self.edit_path_btn.setText("Finish Path")
        else:
            self.edit_path_btn.setText("Edit Path")
            if path.waypoints:
                self.viewer.agent_x, self.viewer.agent_y = path.waypoints[0]
                self.viewer.current_waypoint_idx = 1
            save_paths()
            self.viewer.update_frame(self.viewer.frame_idx)

    def change_path(self, name):
        self.viewer.current_path_name = name
        path = get_path(name)
        if path is None:
            return
        if path.waypoints:
            self.viewer.snap_agent_to_active_path()
        self.viewer.current_waypoint_idx = 1
        self.viewer.update_frame(self.viewer.frame_idx)
        self.statusBar().showMessage(f"{name}: {len(path.waypoints)} waypoints")

    # ------------------- active forklift -------------------
    def _forward_heading(self):
        return self.viewer._heading_vec()

    def choose_active_forklift(self):
        heading = self._forward_heading()
        if heading is None:
            return None
        frame = tracks[self.viewer.frame_idx]
        best_track, best_metric = None, np.inf
        for obj in frame["objects"]:
            cx, cy = get_occ_center(obj)
            rel = np.array([cx - self.viewer.agent_x, cy - self.viewer.agent_y])
            if np.dot(rel, heading) <= 0:
                continue
            ttc = self.viewer.compute_ttc(obj)
            metric = ttc if np.isfinite(ttc) else np.inf
            topo_conf = float(prediction_lookup.get(int(frame["timestamp"]), {})
                                       .get(obj["track_id"], {})
                                       .get("topology", {})
                                       .get("confidence", 0.0))
            if topo_conf > 0.5:
                metric *= 0.75
            if metric < best_metric:
                best_track, best_metric = obj["track_id"], metric
        return best_track

    def active_track_passed(self):
        tid = self.viewer.active_track_id
        if tid is None:
            return True
        frame = tracks[self.viewer.frame_idx]
        obj = next((o for o in frame["objects"] if o["track_id"] == tid), None)
        if obj is None:
            return True
        heading = self._forward_heading()
        if heading is None:
            return False
        cx, cy = get_occ_center(obj)
        rel = np.array([cx - self.viewer.agent_x, cy - self.viewer.agent_y])
        return np.dot(rel, heading) <= 0

    def change_object(self, txt):
        try:
            new_tid = int(txt)
        except ValueError:
            return
        if new_tid != self.viewer.active_track_id:
            self.viewer.route_history.clear()
            self.viewer.mode_history.clear()
        self.viewer.active_track_id = new_tid
        self.viewer.lookup_predictions()
        self.refresh_info_panel()
        self.viewer.draw_idle()

    # ------------------- playback -------------------
    def next_frame(self):
        i = (self.viewer.frame_idx + 1) % NUM_FRAMES
        self.viewer.update_frame(i)
        self.refresh_object_combo()
        self.slider.blockSignals(True)
        self.slider.setValue(i)
        self.slider.blockSignals(False)
        self.label_frame.setText(f"Frame: {i} | TS: {self.viewer.current_timestamp}")
        self.refresh_info_panel()

    def toggle(self):
        if self.timer.isActive():
            self.timer.stop()
            self.play_btn.setText("▶ Play")
        else:
            self.timer.start()
            self.play_btn.setText("⏸ Pause")

    def reset(self):
        self.timer.stop()
        path = get_path(self.viewer.current_path_name)
        if path.waypoints:
            self.viewer.agent_x, self.viewer.agent_y = path.waypoints[0]
            self.viewer.current_waypoint_idx = 1
        self.viewer.frame_idx = 0
        self.viewer.route_history.clear()
        self.viewer.mode_history.clear()
        self.viewer._last_lookup_key = None
        self.viewer.update_frame(0)
        self.slider.blockSignals(True)
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.label_frame.setText(f"Frame: 0 | TS: {self.viewer.current_timestamp}")

    def seek(self, value):
        self.viewer.update_frame(value)
        self.refresh_object_combo()
        self.label_frame.setText(f"Frame: {value} | TS: {self.viewer.current_timestamp}")
        self.refresh_info_panel()

    def change_speed(self, text):
        self.viewer.agent_speed_factor = float(text.replace("x", ""))

    # ------------------- info panel -------------------
    def set_label(self, label, value):
        label.setText(value)

    def risk_level(self, risk):
        if risk > 0.80:
            return "CRITICAL"
        if risk > 0.60:
            return "HIGH"
        if risk > 0.30:
            return "MEDIUM"
        return "LOW"

    def trust_description(self, trust):
        # thresholds must match the runtime_state logic in evaluate_scene_risk
        levels = trust_levels()
        if trust < TRUST_UNSAFE:
            return "Unsafe operation"
        if trust < levels["warning"]:
            return "Warning state"
        if trust < levels["normal"]:
            return "Degraded operation"
        return "Nominal operation"

    def update_colored_metric(self, label, value, red, yellow):
        color = "#ff4444" if value < red else "#ffb300" if value < yellow else "#66bb6a"
        label.setStyleSheet(f"color:{color};font-weight:bold;")

    def scenario_description(self, scenario):
        return SCENARIO_EXPLANATIONS.get(scenario, scenario)

    def refresh_info_panel(self):
        v = self.viewer
        res_by_name = {r.name: r for r in v.supervisor_results}
        scenario = getattr(v, "scenario_type", "NONE")
        title, _color, display_name = SCENARIO_META.get(scenario, ("UNKNOWN", "#777777", scenario))
        self.label_result_banner.setText(title)
        self.label_result_banner.setStyleSheet(self._banner_style(scenario))

        self.set_label(self.label_state, f"State: {v.runtime_state}")
        self.set_label(self.label_scenario, f"Scenario: {display_name}")
        self.set_label(self.label_risk, f"Risk: {self.risk_level(v.scenario_risk)}")
        self.set_label(self.label_action, f"Action: {v.decision_action}")
        fl_res = res_by_name.get(TTCStabilitySupervisor.name)
        warning = v.warning_level + (" | ALERT SENT" if getattr(v, "forklift_alert", False) else "")
        if fl_res is not None and fl_res.flag:
            warning += " | TTC FLICKER"
        self.set_label(self.label_warning, f"Warning: {warning}")
        # TTC readout = TTC to the NEAREST forklift (route + stationary),
        # i.e. the value the unconditional alert is based on
        ttc_val = getattr(v, "ttc_nearest", v.minimum_ttc)
        ttc = f"{ttc_val:.2f}s" if np.isfinite(ttc_val) else "N/A"
        self.set_label(self.label_ttc, f"TTC: {ttc}")
        self.set_label(self.label_trust, f"Trust: {v.current_trust:.2f}")
        self.set_label(self.label_trust_reason,
                       "Trust Assessment: " + self.trust_description(v.current_trust))
        explanation = self.scenario_description(scenario)
        if getattr(v, "intersection_blocked", False):
            d = getattr(v, "intersection_entry_info", {}) or {}
            if d.get("reason"):
                explanation += (f"  [intersection gate: {d['reason']}, "
                                f"track {d.get('blocking_track')}, "
                                f"t\u2248{d.get('block_time')}s]")
        self.set_label(self.label_explanation, explanation)
        self.set_label(self.label_object, f"Forklift ID : {v.active_track_id}")

        route = v.route_info or {}
        if route:
            label = getattr(v, "display_label", None)
            if label:
                self.set_label(self.label_route, f"Topology : {label}")
            else:
                self.set_label(self.label_route,
                               f"Route : {route.get('from', '?')} -> {route.get('to', '?')}")
            self.set_label(self.label_route_prob,
                           f"Route Prob : {float(route.get('prob', 0)):.2f}"
                           if route.get("prob") is not None else "Route Prob : N/A")
            self.set_label(self.label_route_unc,
                           f"Route Unc : {float(route.get('uncertainty', 0)):.2f}"
                           if route.get("uncertainty") is not None else "Route Unc : N/A")
        else:
            self.set_label(self.label_route, "Route : N/A")
            self.set_label(self.label_route_prob, "Route Prob : N/A")
            self.set_label(self.label_route_unc, "Route Unc : N/A")

        mode = v.mode_info or {}
        self.set_label(self.label_mode, f"Maneuver : {mode.get('mode', 'N/A')}")
        conf = mode.get("mode_probs", {}).get(mode.get("mode"))
        self.set_label(self.label_mode_prob,
                       f"Maneuver Conf : {float(conf):.2f}" if conf is not None
                       else "Maneuver Conf : N/A")

        cams = getattr(v, "relevant_cameras", [])
        self.set_label(self.label_cam, "Camera(s): " + (",".join(cams) if cams else "NONE"))
        self.set_label(self.label_ood,
                       (f"OOD : {float(v.alert_ood[0]):.6f} | "
                        f"{'ANOMALOUS' if v.alert_ood[1] else 'NORMAL'}")
                       if v.alert_ood else "OOD : N/A")
        bx_res = res_by_name.get(CI95BBoxUncertaintySupervisor.name)
        if bx_res is not None:
            d = bx_res.details
            ci = d.get("ci95_overhang_m")
            ci_s = f"±{ci[0]:.2f}/±{ci[1]:.2f}m" if ci else "-"   # L / W
            self.set_label(self.label_bbox_unc,
                           f"CI95 Unc: {bx_res.score:.2f} ({ci_s})")
        else:
            self.set_label(self.label_bbox_unc, "CI95 Unc: (disabled)")
        if fl_res is not None:
            d = fl_res.details
            self.set_label(self.label_ttc_flick,
                           f"TTC Flicker: {'UNSTABLE ⚑' if fl_res.flag else 'stable'}  "
                           f"({d.get('jumps', 0)}j/{d.get('samples', 0)}f)")
            self.label_ttc_flick.setStyleSheet(
                f"color:{'#ff4444' if fl_res.flag else '#66bb6a'};font-weight:bold;")
        else:
            self.set_label(self.label_ttc_flick, "TTC Flicker: -")
        # TTC color scale follows the configurable alert/avoid thresholds
        self.update_colored_metric(self.label_ttc, ttc_val, TTC_AVOID_SEC, TTC_ALERT_SEC)
        levels = trust_levels()
        color = ("#ff4444" if v.current_trust < TRUST_UNSAFE
                 else "#ffb300" if v.current_trust < levels["normal"] else "#66bb6a")
        self.label_trust.setStyleSheet(f"color:{color};font-weight:bold;")
        of_res = res_by_name.get(OpticalFlowDetectionSupervisor.name)
        if of_res is not None:
            d = of_res.details
            off = d.get("camera_off_frac", 0.0)
            tag = f" | camOff {off:.0%}" if off > OF_CFG["dead_frac_ok"] else ""
            self.set_label(self.label_of,
                           f"OF Agreement: {of_res.score:.2f}{' ⚑' if of_res.flag else ''}{tag}")
        else:
            self.set_label(self.label_of, "OF Agreement: (disabled)")

        mon = getattr(self, "of_monitor", None)
        if mon is not None and mon.isVisible():
            mon.update()


    def refresh_object_combo(self):
        visible = tuple(sorted(set(self.viewer.track_ids_current)))
        selected = self.viewer.active_track_id
        if self.active_track_passed():
            replacement = self.choose_active_forklift()
            if replacement is not None:
                selected = replacement
                self.viewer.active_track_id = replacement
                self.viewer._last_lookup_key = None
                self.viewer.lookup_predictions()
        self.object_select.blockSignals(True)
        self.object_select.clear()
        for tid in visible:
            self.object_select.addItem(str(tid))
        if selected in visible:
            idx = self.object_select.findText(str(selected))
            if idx >= 0:
                self.object_select.setCurrentIndex(idx)
        elif visible:
            self.viewer.active_track_id = visible[0]
            self.object_select.setCurrentIndex(0)
        self.object_select.blockSignals(False)

# ==========================================================
# OF MONITOR – separate window (live OF map + score history)
# ==========================================================
class OFMonitorWindow(QMainWindow):
    """Left:  BEV (same image as the viewer background) + OF heat
              map floored at the flicker threshold, persistent
              motion in green, camera-off hole in blue, detection
              boxes (red = active track).
    Right:   supervisor score + camera_off_frac history, flags."""

    OF_VMAX_MPS = 1.0        # flow speed mapped to full jet color

    def __init__(self, main_win):
        super().__init__()
        self.main_win = main_win
        self.setWindowTitle("OF Detection Supervisor – Live")
        self.resize(1150, 560)

        self.fig = Figure(figsize=(10, 5), tight_layout=True)
        self.ax_img = self.fig.add_subplot(121)
        self.ax_hist = self.fig.add_subplot(122)
        self.setCentralWidget(FigureCanvasQTAgg(self.fig))

        zero = np.zeros((8, 8))
        self.img_base = self.ax_img.imshow(zero, cmap="gray", vmin=0, vmax=1)
        self.img_of = self.ax_img.imshow(zero, cmap="jet", alpha=0.6, vmin=0, vmax=1)
        self.img_accum = self.ax_img.imshow(zero, cmap="Greens", alpha=0.5, vmin=0, vmax=1)
        self.img_dead = self.ax_img.imshow(zero, cmap="Blues", alpha=0.45, vmin=0, vmax=1)
        self.box_coll = LineCollection([], colors="lime", linewidths=2)
        self.ax_img.add_collection(self.box_coll)
        self.active_box, = self.ax_img.plot([], [], "-", color="red", lw=2.5)
        self.info_txt = self.ax_img.text(
            0.02, 0.98, "", transform=self.ax_img.transAxes,
            color="white", fontsize=9, va="top", family="monospace",
            bbox=dict(facecolor="black", alpha=0.55))
        self.ax_img.set_axis_off()

        self.score_line, = self.ax_hist.plot([], [], "-", color="crimson", lw=1.4, label="score")
        self.art_line, = self.ax_hist.plot([], [], "--", color="dodgerblue", lw=1, label="camera_off_frac")
        self.flag_marks, = self.ax_hist.plot([], [], "v", color="orange", ms=6, label="flag")
        self.ax_hist.set_ylim(-0.05, 1.10)
        self.ax_hist.set_xlabel("update #")
        self.ax_hist.set_ylabel("OF supervisor")
        self.ax_hist.legend(fontsize=8, loc="upper left")
        self._hist = deque(maxlen=400)
        self._hw = None

    # ------------------------------------------------------------------
    def update(self):
        v = self.main_win.viewer
        last = getattr(v.of_supervisor, "_last", None)
        if last is None or last.get("mag_mps") is None:
            return
        img = _load_bev_gray(last["ts"])
        if img is None:
            return
        h, w = img.shape
        if (h, w) != self._hw:
            self._hw = (h, w)
            for a in (self.img_base, self.img_of, self.img_accum, self.img_dead):
                a.set_extent((0, w, h, 0))
            self.ax_img.set_xlim(0, w)
            self.ax_img.set_ylim(h, 0)

        floor = OF_CFG["motion_min_mps"]
        self.img_base.set_data(img.astype(np.float32) / 255.0)
        self.img_of.set_data(np.clip((last["mag_mps"] - floor) / (1.0 - floor), 0, 1)
                             .astype(np.float32))
        self.img_accum.set_data(last["accum"].astype(np.float32))
        self.img_dead.set_data(last["dead"].astype(np.float32))

        segs, act = [], None
        for obj in tracks[v.frame_idx]["objects"]:
            m = v.of_supervisor._object_mask(obj, (h, w))
            ys, xs = np.nonzero(m)
            if not len(xs):
                continue
            r = np.array([[xs.min(), ys.min()], [xs.max(), ys.min()],
                          [xs.max(), ys.max()], [xs.min(), ys.max()],
                          [xs.min(), ys.min()]])
            if obj["track_id"] == v.active_track_id:
                act = r
            else:
                segs.append(r)
        self.box_coll.set_segments(segs)
        if act is not None:
            self.active_box.set_data(act[:, 0], act[:, 1])
        else:
            self.active_box.set_data([], [])

        d = last["details"]
        self.info_txt.set_text(
            f"ts={last['ts']}\n"
            f"score={last['score']:.2f}  flag={last['flag']}\n"
            f"camera_off={d.get('camera_off_frac', 0.0):.1%}  "
            f"active_unverified={d.get('active_unverified', False)}")

        self._hist.append((last["score"], d.get("camera_off_frac", 0.0), last["flag"]))
        x = np.arange(len(self._hist))
        self.score_line.set_data(x, [p[0] for p in self._hist])
        self.art_line.set_data(x, [p[1] for p in self._hist])
        fi = [i for i, p in enumerate(self._hist) if p[2]]
        self.flag_marks.set_data([x[i] for i in fi], [self._hist[i][0] for i in fi])
        self.fig.canvas.draw_idle()

# ==========================================================
# ENTRY POINT
# ==========================================================
if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())