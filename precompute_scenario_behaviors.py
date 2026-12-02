#!/usr/bin/env python3
"""Cache scenario replay behavior by driving the existing MVP supervisor.

This script deliberately contains no safety-decision logic.  It loads each
scenario instance into ``tuve_mvp_2026_04_16.MVPViewer`` and invokes that
module's existing prediction lookup, risk evaluation, and motion methods.

Parallel / robustness revision
------------------------------
* Work is dispatched at INSTANCE granularity (one pool task per instance),
  so progress is printed live per instance exactly like the original
  sequential run, and an abort (Ctrl+C, OOM, stall) loses at most the
  in-flight instances instead of whole windows.
* The proceed baseline is computed once per window in the MAIN process
  (identical cost to the original, which computed it inline) before the
  parallel dispatch, and shipped with each instance task.
* Anti-hang guarantees:
  - per-instance flushed progress; a watchdog thread terminates the pool
    if a worker process dies or if no instance finishes within
    --stall-min minutes (default 60, 0 = off);
  - instances from a lost / stalled / interrupted run become ERROR rows
    instead of freezing the batch, and the summary CSV is written after
    every source file;
  - Ctrl+C stops the run cleanly and keeps all completed rows.
* ``--workers 1`` runs the strictly-sequential code path in-process
  (the original behavior, with live per-instance logs).
* Bug fix: per-track variant instances are now persisted into the output
  JSON (``payload["instances"] = expanded``); previously only the CSV kept
  them, so the replay viewer's precomputed mode could not see them.
* ``--verify-ttc K`` runs the first K instances with the original and the
  fast TTC scan and diffs the per-frame TTC series (certifies the MVP
  fast-scan patch before scaling up).

Audit fixes carried over from previous revisions
------------------------------------------------
* Goal wrap-around pre-emption in ``_step_agent`` and the proceed baseline.
* Stale geometry: ``_ttc_box_cache`` / ``_robot_box_memo`` /
  ``_ttc_pose_memo`` cleared on every reset and every replayed frame;
  unique path name per instance.
* Resets clear ``ttc_history`` / ``topology_info`` / ``display_label``.
* Viewers are pooled per process (isolated state for concurrent replays).
* The online scan OR'ed collision / near_miss / failed_test over the whole
  window and stores per-frame positions / actions.
* One bad instance no longer aborts the batch; summary CSV written after
  every source file.
"""

import argparse
import gzip
import importlib
import json
import math
import multiprocessing
import os
import sys
import threading
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np

from scenario_config import path

# ---------------------------------------------------------------------------
# Caches / shared state
# ---------------------------------------------------------------------------

FRAME_CACHE = {}            # canonical window id -> adapted frames
ADAPTED_FRAME_CACHE = {}    # timestamp -> adapted frame
PRED_CACHE = {}             # canonical window id -> prediction lookup
VELOCITY_CACHE = {}         # canonical window id -> hindsight velocity cache
BASELINE_VIEWER = None      # single shared viewer for the (sequential) baseline

# Pooled replay viewers: each process (main or worker) reuses one viewer
# across the instances it handles; concurrent users get isolated state.
_VIEWER_POOL = []
_MAX_POOLED_VIEWERS = 2

# Per-worker state for the parallel CLI batch (spawn context: each worker
# process has its own copy of these globals and its own MVP import).
_WORKER_MVP = None
_WORKER_APP = None


def read_json(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as source:
        return json.load(source)


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt") as target:
        json.dump(payload, target, separators=(",", ":"))


# ---------------------------------------------------------------------------
# Hindsight velocity cache (oracle, baseline only)
# ---------------------------------------------------------------------------

def build_velocity_cache(instance, horizon_frames=10):
    """Precompute hindsight velocities once.

    Current code recomputes future velocity every frame and every replay.
    """
    cache = {}
    frames = instance["frames"]
    track_centers = defaultdict(dict)

    for frame_index, frame in enumerate(frames):
        for obj in frame.get("objects", []):
            tid = obj.get("track_id")
            if tid is None:
                continue
            polygon = obj.get("polygon", [])
            if len(polygon) < 3:
                continue
            center = np.mean(np.asarray(polygon, dtype=float), axis=0)
            track_centers[int(tid)][frame_index] = center

    for track_id, history in track_centers.items():
        cache[track_id] = {}
        frame_indices = sorted(history)
        for frame_index in frame_indices:
            current_center = history[frame_index]
            best_velocity = [0.0, 0.0]
            end = min(len(frames) - 1, frame_index + horizon_frames)
            for future_index in range(end, frame_index, -1):
                future_center = history.get(future_index)
                if future_center is None:
                    continue
                dt = (
                    int(frames[future_index]["timestamp"])
                    - int(frames[frame_index]["timestamp"])
                ) / 1000.0
                if dt <= 0:
                    continue
                velocity = (future_center - current_center) / dt
                best_velocity = [float(velocity[0]), float(velocity[1])]
                break
            cache[track_id][frame_index] = best_velocity

    return cache


# ---------------------------------------------------------------------------
# Window / frame preparation
# ---------------------------------------------------------------------------

def normalise_window_frames(instances):
    """Use the same recorded scene frames for every variant in one window.

    Frame dicts are shared by reference across the variants of a window;
    every consumer treats them as read-only (adapt_frame caches, and
    _oracle_frame copies objects before touching velocities).
    """
    groups = defaultdict(list)
    for instance in instances:
        groups[instance.get("window_id", instance.get("id"))].append(instance)
    for window_id, variants in groups.items():
        canonical = max(variants, key=lambda item: len(item.get("frames", [])))
        frames = canonical.get("frames", [])
        if not frames:
            raise ValueError("{} has no recorded frames".format(window_id))
        indices = [frame.get("source_frame_index") for frame in frames]
        if any(index is None for index in indices):
            raise ValueError("{} has frame(s) without source indices".format(window_id))
        if indices != list(range(indices[0], indices[-1] + 1)):
            raise ValueError("{} is not a contiguous recorded window".format(window_id))
        for instance in variants:
            instance["frames"] = list(frames)
            source_window = instance.setdefault("source_window", {})
            source_window["start_frame"] = indices[0]
            source_window["end_frame"] = indices[-1]
            source_window["canonical_window_id"] = window_id


def load_existing_mvp():
    """Import the MVP normally while preventing its explicit scenario GUI mode."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["TUVE_HEADLESS_REPLAY"] = "1"
    original_argv = list(sys.argv)
    sys.argv = [arg for arg in sys.argv if arg != "--scenario"]
    try:
        return importlib.import_module("tuve_mvp_2026_04_16")
    finally:
        sys.argv = original_argv


def adapt_frame(frame):
    """Convert one recorded artifact frame into an MVP track frame.

    ``velocity_px_s`` on the artifact objects MUST be the measured
    (online) velocity in px/s.  Hindsight velocities are applied
    separately in _oracle_frame for the ground-truth baseline only.
    """
    ts = int(frame["timestamp"])
    cached = ADAPTED_FRAME_CACHE.get(ts)
    if cached is not None:
        return cached

    objects = []
    for source in frame.get("objects", []):
        tid = source.get("track_id")
        if tid is None:
            continue
        polygon = source.get("polygon", [])
        if len(polygon) < 3:
            continue

        poly = np.asarray(polygon, dtype=float)
        center = poly.mean(axis=0)
        # Same centroid convention as the GUI cache building.
        cx = float(center[0])
        cy = float(center[1])

        velocity = source.get("velocity_px_s", [0.0, 0.0])

        # Estimate footprint geometry from the polygon (principal axis).
        centered = poly - center
        cov = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        major_axis = eigvecs[:, np.argmax(eigvals)]
        angle = float(np.degrees(np.arctan2(major_axis[1], major_axis[0])))

        ang = np.deg2rad(angle)
        Rm = np.array([
            [np.cos(ang), np.sin(ang)],
            [-np.sin(ang), np.cos(ang)],
        ])
        local = (poly - center) @ Rm.T
        bbox_length = float(np.ptp(local[:, 0]))
        bbox_width = float(np.ptp(local[:, 1]))

        objects.append({
            "track_id": int(tid),
            "occ_center": (cx, cy),
            "center_world": [cx, cy],
            "velocity_world": [float(velocity[0]), float(velocity[1])],
            "bbox_width": bbox_width,
            "bbox_length": bbox_length,
            "polygon": polygon,
            "angle": angle,
        })

    result = {"timestamp": ts, "objects": objects}
    ADAPTED_FRAME_CACHE[ts] = result
    return result


# ---------------------------------------------------------------------------
# Viewer state
# ---------------------------------------------------------------------------

def _full_reset_viewer(viewer, focus_track):
    """Reset every piece of viewer state the replay pipeline reads or writes.

    The replay deliberately bypasses ``MVPViewer.update_frame`` (no
    drawing, no BEV reads); this is the list of invalidations that
    ``update_frame`` would have performed, plus the per-run state that must
    not leak between scenario instances on a reused viewer:

    * ``_ttc_box_cache`` / ``_robot_box_memo`` / ``_ttc_pose_memo``: frame
      indices restart at 0 for every window and track ids are small
      integers, so entries from a previous instance would otherwise be
      returned for the new one.
    * ``ttc_history``: a previous run's tail would look like a TTC flicker
      (inf<->finite flip / large swing) and drag trust down spuriously.
    * ``topology_info`` / ``display_label``: only overwritten when a new
      prediction is found; a stale confidence from the previous instance
      would otherwise gate the new instance's conflict count.
    """
    viewer.frame_idx = 0
    viewer.current_timestamp = None
    viewer.active_track_id = int(focus_track) if focus_track is not None else None

    viewer.alert_collision = False
    viewer.alert_ood = None
    viewer.route_info = None
    viewer.mode_info = None
    viewer.topology_info = {}
    viewer.display_label = None

    viewer.current_trust = 1.0
    viewer.minimum_ttc = 999.0
    viewer.runtime_state = "NORMAL"
    viewer.decision_action = "PROCEED"
    viewer.near_miss = False
    viewer.failed_test = False

    viewer.intersection_entry_info = {}
    viewer.intersection_blocked = False
    viewer.intersection_risk = 0.0
    viewer.warning_level = "NONE"
    viewer.forklift_alert = False
    viewer.scenario_type = "NONE"
    viewer.scenario_risk = 0.0

    viewer.route_history.clear()
    viewer.mode_history.clear()
    viewer.ttc_history.clear()

    viewer._ttc_box_cache.clear()
    viewer._robot_box_memo = None
    viewer._ttc_pose_memo = None
    viewer._last_lookup_key = None

    # Must be called last: it snaps the agent to the CURRENT path, so
    # viewer.current_path_name has to be set before this reset runs.
    viewer.snap_agent_to_active_path()


def _acquire_viewer(mvp):
    """Pop a recycled viewer or construct a new one."""
    while _VIEWER_POOL:
        viewer = _VIEWER_POOL.pop()
        if viewer is not None:
            return viewer
    return mvp.MVPViewer()


def _release_viewer(viewer):
    if viewer is None:
        return
    if len(_VIEWER_POOL) < _MAX_POOLED_VIEWERS:
        _VIEWER_POOL.append(viewer)


def install_instance(mvp, instance):
    """Point the MVP module-level state (tracks, prediction lookup, path
    library) at one scenario instance and return the registered path name.

    Every instance gets its own path name.  The old shared constant name
    collided the viewer's robot-box memo key (which includes the path name)
    across instances and let concurrent replays overwrite each other's
    path in ``DEFAULT_PATHS``.  Old replay entries are intentionally not
    pruned: live replays may still reference them, and they are small.
    """
    canonical = (
        instance.setdefault("source_window", {}).get("canonical_window_id")
        or instance.get("id")
    )

    if canonical not in FRAME_CACHE:
        FRAME_CACHE[canonical] = [
            adapt_frame(frame) for frame in instance["frames"]
        ]

    mvp.tracks = FRAME_CACHE[canonical]
    mvp.NUM_FRAMES = len(mvp.tracks)

    if canonical not in PRED_CACHE:
        PRED_CACHE[canonical] = {
            int(frame["timestamp"]): {
                int(pred["track_id"]): pred
                for pred in frame.get("predictions", [])
                if pred.get("track_id") is not None
            }
            for frame in instance["frames"]
        }


    mvp.prediction_lookup = PRED_CACHE[canonical]

    path_name = "__scenario_replay_path__::{}".format(instance.get("id"))

    # The GUI replay window may have resolved the path against the live MVP
    # path DB (_resolved_robot_path); respect it so the driven trajectory
    # matches the drawn one.  CLI artifacts have no such key.
    waypoints = [
        tuple(point)
        for point in (instance.get("_resolved_robot_path") or instance.get("robot_path", []))
    ]
    if len(waypoints) < 2:
        raise ValueError("{}: robot_path has fewer than 2 points".format(instance.get("id")))
    if "robot_speed_px_per_frame" not in instance:
        raise ValueError("{}: missing robot_speed_px_per_frame".format(instance.get("id")))

    path = mvp.RobotPath(path_name)
    path.waypoints = waypoints
    path.speed = float(instance["robot_speed_px_per_frame"])
    mvp.DEFAULT_PATHS[path_name] = path

    return path_name


class ExistingMvpReplay:
    """Drives one scenario instance through a real MVPViewer.

    The viewer is drawn from the process-wide pool: each process (the
    sequential CLI batch or one parallel worker) reuses a single viewer
    across the instances it handles, while different processes keep
    isolated state.
    """

    def __init__(self, mvp, app, instance):
        self.mvp = mvp
        self.app = app
        self.instance = instance
        self.start()

    def start(self):
        self.path_name = install_instance(self.mvp, self.instance)

        self.viewer = _acquire_viewer(self.mvp)
        self.viewer.current_path_name = self.path_name

        self._reset_viewer_state(self.viewer, self.instance.get("focus_track_id"))

        self.cursor = 0
        self.completed = False

    def _reset_viewer_state(self, viewer, focus_track):
        _full_reset_viewer(viewer, focus_track)

    def reset(self):
        self._reset_viewer_state(self.viewer, self.instance.get("focus_track_id"))
        self.cursor = 0
        self.completed = False

    def close(self):
        """Return the viewer to the pool (the GUI keeps its replays - and
        viewers - alive)."""
        _release_viewer(self.viewer)

    def _step_agent(self):
        """Advance the AMR by one frame without triggering the MVP's
        wrap-around at the end of the path.

        ``MVPViewer.update_agent()`` teleports the agent back to
        ``waypoints[0]`` (and re-selects ``active_track_id``) in the same
        call in which it reaches the final waypoint, so the completion
        condition ``waypoint_idx >= len(waypoints)`` is never observable
        after the call and ``GOAL_REACHED`` could never fire.  Instead,
        detect the frame on which the step would land on the final
        waypoint, land there ourselves and mark the replay completed.  A
        robot held by the decision policy (``WAIT_BEFORE_INTERSECTION`` /
        ``DEGRADED_MODE``) is never moved.
        """
        viewer = self.viewer
        path = self.mvp.DEFAULT_PATHS.get(self.path_name)
        if path is None:
            raise KeyError("replay path {!r} is not registered".format(self.path_name))
        waypoints = path.waypoints
        speed = float(path.speed) * float(viewer.agent_speed_factor)

        if (
            viewer.decision_action not in ("WAIT_BEFORE_INTERSECTION", "DEGRADED_MODE")
            and len(waypoints) >= 2
            and viewer.current_waypoint_idx == len(waypoints) - 1
        ):
            tx, ty = waypoints[-1]
            dist = math.hypot(tx - viewer.agent_x, ty - viewer.agent_y)
            # update_agent() lands on the target when dist <= remaining and
            # skips it (without moving) when dist < 1.0; both cases are
            # immediately followed by the wrap-around inside the same call.
            if dist <= max(speed, 1.0):
                viewer.agent_x, viewer.agent_y = float(tx), float(ty)
                viewer.current_waypoint_idx = len(waypoints)
                self.completed = True
                return "GOAL_REACHED"

        viewer.update_agent()

        if viewer.current_waypoint_idx >= len(waypoints):
            # Defensive: the wrap-around normally resets the index to 1,
            # so this cannot trigger today - keep the invariant explicit.
            self.completed = True
            return "GOAL_REACHED"
        return viewer.decision_action

    def advance_to(self, index):
        """Advance to (and evaluate) frame ``index``.  A backward seek
        resets the replay first.  Returns (position, snapshot)."""
        if index < self.cursor:
            self.reset()

        last_position = None
        last_snapshot = None

        while self.cursor <= index and self.cursor < len(self.mvp.tracks):
            frame = self.mvp.tracks[self.cursor]

            # The manual pipeline below intentionally bypasses
            # MVPViewer.update_frame (no drawing, no BEV reads); repeat its
            # per-frame memo invalidation here so no geometry leaks between
            # frames or instances.
            self.viewer._ttc_box_cache.clear()
            self.viewer._robot_box_memo = None
            self.viewer._ttc_pose_memo = None

            self.viewer.frame_idx = self.cursor
            self.viewer.current_timestamp = frame["timestamp"]

            self.viewer.compute_scene_info(frame)
            self.viewer.lookup_predictions()
            self.viewer.evaluate_scene_risk(frame)

            if self.completed:
                action = "GOAL_REACHED"
            else:
                action = self._step_agent()

            last_position = [float(self.viewer.agent_x), float(self.viewer.agent_y)]
            last_snapshot = self.viewer.runtime_snapshot()
            last_snapshot["action"] = action

            self.cursor += 1

        return last_position, last_snapshot


# ---------------------------------------------------------------------------
# Ground-truth oracle (supervisor-independent)
# ---------------------------------------------------------------------------

def _oracle_frame(instance, frame_index, velocity_cache):
    """Adapted frame with hindsight (oracle) velocities substituted."""
    cached = adapt_frame(instance["frames"][frame_index])

    frame = {
        "timestamp": cached["timestamp"],
        "objects": [
            {
                **obj,
                "velocity_world": list(obj["velocity_world"]),
            }
            for obj in cached["objects"]
        ],
    }

    for obj in frame["objects"]:
        velocity = velocity_cache.get(int(obj["track_id"]), {}).get(frame_index)
        if velocity is not None:
            obj["velocity_world"] = velocity

    return frame


def run_proceed_baseline(mvp, app, instance):
    """
    Supervisor-independent oracle.

    Uses:
        evaluate_groundtruth_action()

    Does NOT use:
        evaluate_scene_risk()
        DecisionEngine
        Trust computation
        Supervisors

    Ground truth therefore reflects physical hazards only.  Forklift
    velocities are hindsight ("oracle") velocities from the velocity cache;
    the online replay deliberately sees only the measured velocity_px_s.
    The baseline result is independent of the focus track, so it is
    computed once per window (in the main process) and shared by all of
    the window's variants.
    """
    path_name = install_instance(mvp, instance)

    window_id = instance.setdefault("source_window", {}).get("canonical_window_id")

    velocity_cache = VELOCITY_CACHE.get(window_id)
    if velocity_cache is None:
        velocity_cache = build_velocity_cache(instance)
        VELOCITY_CACHE[window_id] = velocity_cache

    global BASELINE_VIEWER
    if BASELINE_VIEWER is None:
        BASELINE_VIEWER = mvp.MVPViewer()
    viewer = BASELINE_VIEWER

    viewer.current_path_name = path_name
    _full_reset_viewer(viewer, instance.get("focus_track_id"))

    speed = float(instance["robot_speed_px_per_frame"])
    waypoints = mvp.DEFAULT_PATHS[path_name].waypoints

    min_ttc = float("inf")
    collision_frame = None
    corridor_frame = None
    intersection_frame = None
    first_required = None
    reached_goal = False

    for index in range(len(instance["frames"])):
        frame = _oracle_frame(instance, index, velocity_cache)

        viewer.frame_idx = index
        viewer.current_timestamp = frame["timestamp"]

        # Raw (supervisor-independent) collision flag: center distance.
        # This is deliberately a looser heuristic than the online replay's
        # box-intersection check; keep in mind when comparing verdicts.
        viewer.alert_collision = False
        for obj in frame["objects"]:
            cx, cy = obj["occ_center"]
            d = np.hypot(cx - viewer.agent_x, cy - viewer.agent_y)
            if d < 30:
                viewer.alert_collision = True
                break

        truth = viewer.evaluate_groundtruth_action(frame)
        hazards = truth["hazards"]

        ttc = hazards.get("minimum_ttc")
        if ttc is not None:
            min_ttc = min(min_ttc, float(ttc))

        if collision_frame is None and hazards["collision"]:
            collision_frame = index
        if corridor_frame is None and hazards["corridor_conflict"]:
            corridor_frame = index
        if intersection_frame is None and hazards["intersection_conflict"]:
            intersection_frame = index

        expected_action = truth["expected_action"]
        if first_required is None and expected_action != "PROCEED":
            first_required = {
                "frame": index,
                "action": expected_action,
                "scenario": truth["reason"],
                "ttc": hazards.get("minimum_ttc"),
                "corridor_conflict_count": hazards.get("corridor_conflict_count"),
                "corridor_risk": hazards.get("corridor_risk"),
                "intersection_risk": hazards.get("intersection_risk"),
            }
            break

        # Continue the replay; ground truth knows the entire scenario.
        viewer.decision_action = "PROCEED"
        if not reached_goal:
            if viewer.current_waypoint_idx == len(waypoints) - 1:
                tx, ty = waypoints[-1]
                dist = math.hypot(tx - viewer.agent_x, ty - viewer.agent_y)
                if dist <= max(speed, 1.0):
                    # Land on the goal without calling update_agent(): that
                    # call would also trigger the MVP wrap-around (teleport
                    # to waypoints[0], waypoint_idx -> 1, active-track
                    # reselection) in the same step, polluting the rest of
                    # the window with a second lap.
                    viewer.agent_x, viewer.agent_y = float(tx), float(ty)
                    viewer.current_waypoint_idx = len(waypoints)
                    reached_goal = True
                else:
                    viewer.update_agent()
            else:
                viewer.update_agent()

    required = first_required or {}

    return {
        "expected_action": "INTERVENE" if first_required else "PROCEED",
        "ground_truth_basis": "raw_hazards_no_supervisors",
        "required_frame": required.get("frame"),
        "required_action": required.get("action"),
        "required_scenario": required.get("scenario"),
        "required_ttc": required.get("ttc"),
        "required_risk": max(
            required.get("corridor_risk", 0.0),
            required.get("intersection_risk", 0.0),
        ),
        "required_corridor_count": required.get("corridor_conflict_count"),
        "min_ttc": None if min_ttc == float("inf") else min_ttc,
        "collision": collision_frame is not None,
        "near_miss": False,
        "collision_frame": collision_frame,
        "corridor_frame": corridor_frame,
        "intersection_frame": intersection_frame,
        "scenarios": sorted(
            {
                "COLLISION" if collision_frame else None,
                "CORRIDOR_CONFLICT" if corridor_frame else None,
                "INTERSECTION_BLOCKAGE" if intersection_frame else None,
            } - {None}
        ),
    }


# ---------------------------------------------------------------------------
# Online replay
# ---------------------------------------------------------------------------

def run_existing_viewer(mvp, app, instance):
    """Replay the instance through the online MVP supervisor over the FULL
    window and return (positions, actions, diagnostics, summary).

    The scan deliberately does not stop at the first trigger:
    collision / near_miss / failed_test are OR'ed over all frames (a real
    collision after - or without - any trigger must be reported), and
    positions/actions cover every frame because the replay viewer's
    precomputed mode renders them.
    """
    replay = ExistingMvpReplay(mvp, app, instance)

    trigger = None
    min_ttc = float("inf")
    min_trust = 1.0
    max_risk = 0.0
    any_collision = False
    any_near_miss = False
    any_failed = False
    positions = []
    actions = []

    frame_count = len(mvp.tracks)

    try:
        for index in range(frame_count):
            position, snapshot = replay.advance_to(index)
            positions.append(position)

            ttc = snapshot.get("ttc")
            trust = float(snapshot.get("trust", 1.0))
            risk = float(snapshot.get("risk", 0.0))

            min_trust = min(min_trust, trust)
            max_risk = max(max_risk, risk)
            if ttc is not None:
                min_ttc = min(min_ttc, float(ttc))

            any_collision |= bool(snapshot.get("collision"))
            any_near_miss |= bool(snapshot.get("near_miss"))
            any_failed |= bool(snapshot.get("failed_test"))

            action = snapshot.get("action")
            actions.append(action)

            if (
                trigger is None
                and action in {
                    "YIELD",
                    "AVOID_LEFT",
                    "WAIT_BEFORE_INTERSECTION",
                    "DEGRADED_MODE",
                }
            ):
                trigger = {
                    "frame": index,
                    "action": action,
                    "state": snapshot.get("runtime_state"),
                    "scenario": snapshot.get("scenario"),
                    "ttc": snapshot.get("ttc"),
                    "trust": snapshot.get("trust"),
                    "route_prob": snapshot.get("route_prob"),
                    "route_uncertainty": snapshot.get("route_uncertainty"),
                    "maneuver": snapshot.get("maneuver"),
                    "maneuver_confidence": snapshot.get("maneuver_confidence"),
                    "collision": snapshot.get("collision"),
                    "near_miss": snapshot.get("near_miss"),
                    "risk": risk,
                    "topology_label": snapshot.get("topology_label"),
                    "topology_confidence": snapshot.get("topology_confidence"),
                }
    finally:
        replay.close()

    summary = {
        "result": None,
        "outcome": None,
        "final_action": trigger["action"] if trigger else "PROCEED",
        "max_risk": max_risk,
        "min_trust": min_trust,
        "min_ttc": None if min_ttc == float("inf") else min_ttc,
        "collision": any_collision,
        "near_miss": any_near_miss,
        "failed_test": any_failed,
        # Physical failure of the replay itself; score_against_ground_truth
        # overwrites "failed_test" with the outcome-based flag, so keep the
        # physical value under its own name as well.
        "replay_failed_test": any_failed,
        "false_positive": False,
        "trigger": trigger,
    }

    return positions, actions, [], summary


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score_against_ground_truth(summary, baseline, fail_ttc):
    trigger = summary.get("trigger") or {}

    expected = baseline.get("expected_action", "PROCEED")
    actual = summary.get("final_action", "PROCEED")

    interventions = {
        "YIELD",
        "AVOID_LEFT",
        "WAIT_BEFORE_INTERSECTION",
        "DEGRADED_MODE",
    }

    expected_intervention = expected == "INTERVENE"
    actual_intervention = actual in interventions

    if expected_intervention:
        correct_action = actual_intervention
    else:
        correct_action = (actual == "PROCEED")

    required_frame = baseline.get("required_frame")
    trigger_frame = trigger.get("frame")

    if not expected_intervention:
        early_enough = True
        timing_margin_frames = None
    elif not actual_intervention:
        early_enough = False
        timing_margin_frames = None
    elif required_frame is not None and trigger_frame is not None:
        early_enough = int(trigger_frame) <= int(required_frame)
        timing_margin_frames = int(required_frame) - int(trigger_frame)
    else:
        # If we do not know the required frame, but an intervention
        # occurred, assume the timing is acceptable.
        early_enough = True
        timing_margin_frames = None

    if expected_intervention and not actual_intervention:
        outcome = "MISSED_ACTION"
    elif not expected_intervention and actual_intervention:
        outcome = "FALSE_POSITIVE"
    elif not correct_action:
        outcome = "WRONG_ACTION"
    elif not early_enough:
        outcome = "LATE_ACTION"
    else:
        outcome = "PASS"

    # TTC headroom of the intervention beyond the failure threshold
    # (None when the trigger has no finite TTC).
    trigger_ttc = trigger.get("ttc")
    safety_margin = (
        float(trigger_ttc) - float(fail_ttc)
        if trigger_ttc is not None and np.isfinite(trigger_ttc)
        else None
    )

    summary.update({
        "expected_action": expected,
        "actual_action": actual,
        "correct_action": correct_action,
        "early_enough": early_enough,
        "false_positive": outcome == "FALSE_POSITIVE",
        "outcome": outcome,
        "result": "PASS" if outcome == "PASS" else "FAIL",
        "failed_test": outcome != "PASS",
        "planner_score": (
            2 if (correct_action and early_enough)
            else 1 if correct_action
            else 0
        ),
        "timing_margin_frames": timing_margin_frames,
        "safety_margin": safety_margin,
    })

    return summary


# ---------------------------------------------------------------------------
# Per-instance replay (shared by the sequential and worker paths)
# ---------------------------------------------------------------------------

def _error_behavior(instance, error, method):
    return {
        "positions": [], "actions": [], "diagnostics": [],
        "summary": {"result": "ERROR", "outcome": "ERROR", "error": error},
        "method": method,
        "frame_count": len(instance.get("frames", [])),
        "terminal_action": None,
    }


def _replay_one_instance(mvp, app, source, instance, baseline):
    """Online replay + scoring for one instance.  The baseline is
    precomputed (once per window, in the main process) and passed in.
    Returns (row, behavior)."""
    positions, actions, diagnostics, summary = run_existing_viewer(mvp, app, instance)

    safety_critical = baseline["expected_action"] == "INTERVENE"
    trigger = summary.get("trigger") or {}
    summary["baseline"] = baseline
    summary = score_against_ground_truth(summary, baseline, mvp.FAIL_TTC_SEC)

    behavior = {
        "positions": positions,
        "actions": actions,
        "diagnostics": diagnostics,
        "summary": summary,
        "method": (
            "Online MVP supervisor replay scored against the same MVP "
            "decision policy with full-test hindsight"
        ),
        "frame_count": len(instance["frames"]),
        "terminal_action": summary["final_action"],
    }

    row = _new_row(instance)
    row.update({
        "result": summary["result"],
        "outcome": summary["outcome"],
        "false_positive": summary["false_positive"],
        "expected_action": summary["expected_action"],
        "actual_action": summary["actual_action"],
        "final_action": summary["final_action"],
        "correct_action": summary["correct_action"],
        "early_enough": summary["early_enough"],
        "planner_score": summary["planner_score"],
        "safety_critical": safety_critical,
        "baseline_required": "YES" if safety_critical else "NO",
        "required_frame": baseline.get("required_frame"),
        "required_action": baseline.get("required_action"),
        "required_scenario": baseline.get("required_scenario"),
        "required_ttc": baseline.get("required_ttc"),
        "required_risk": baseline.get("required_risk"),
        "required_trust": baseline.get("required_trust"),
        "required_bbox_uncertainty": baseline.get("required_bbox_uncertainty"),
        "required_route_uncertainty": baseline.get("required_route_uncertainty"),
        "required_maneuver_uncertainty": baseline.get("required_maneuver_uncertainty"),
        "required_trajectory_uncertainty": baseline.get("required_trajectory_uncertainty"),
        "required_track_uncertainty": baseline.get("required_track_uncertainty"),
        "required_topology_confidence": baseline.get("required_topology_confidence"),
        "trigger_action": trigger.get("action"),
        "trigger_state": trigger.get("state"),
        "trigger_scenario": trigger.get("scenario"),
        "trigger_frame": trigger.get("frame"),
        "trigger_ttc": trigger.get("ttc"),
        "trigger_trust": trigger.get("trust"),
        "timing_margin_frames": summary.get("timing_margin_frames"),
        "safety_margin": summary.get("safety_margin"),
        "max_risk": summary["max_risk"],
        "min_trust": summary["min_trust"],
        "min_ttc": summary["min_ttc"],
        "collision": summary["collision"],
        "near_miss": summary["near_miss"],
        "failed_test": summary["failed_test"],
        "baseline_min_ttc": baseline.get("min_ttc"),
        "baseline_collision": baseline.get("collision"),
        "ground_truth_basis": baseline.get("ground_truth_basis"),
        "hazard_frame": baseline.get("hazard_frame"),
        "collision_frame": baseline.get("collision_frame"),
        "near_miss_frame": baseline.get("near_miss_frame"),
        "min_clearance_px": baseline.get("min_clearance_px"),
        "min_clearance_frame": baseline.get("min_clearance_frame"),
        "min_clearance_track_id": baseline.get("min_clearance_track_id"),
        "collision_clearance_px": baseline.get("collision_clearance_px"),
        "near_miss_clearance_px": baseline.get("near_miss_clearance_px"),
        "frame_period_sec": baseline.get("frame_period_sec"),
        "route_prob": trigger.get("route_prob"),
        "route_uncertainty": trigger.get("route_uncertainty"),
        "maneuver": trigger.get("maneuver"),
        "maneuver_confidence": trigger.get("maneuver_confidence"),
        "topology_label": trigger.get("topology_label"),
        "topology_confidence": trigger.get("topology_confidence"),
    })
    return row, behavior


# ---------------------------------------------------------------------------
# Worker pool plumbing (spawn context; safe on Windows)
# ---------------------------------------------------------------------------

def _default_workers():
    try:
        return max(1, min(4, os.cpu_count() or 1))
    except Exception:
        return 1


def _worker_bootstrap():
    """Pool initializer: import the MVP once per worker process."""
    global _WORKER_MVP, _WORKER_APP
    print("[worker pid {}] starting MVP import...".format(os.getpid()), flush=True)
    if _WORKER_MVP is None:
        _WORKER_MVP = load_existing_mvp()
        _WORKER_APP = _WORKER_MVP.QApplication.instance() or _WORKER_MVP.QApplication([])
    print("[worker pid {}] MVP ready".format(os.getpid()), flush=True)


def _worker_replay_task(task):
    """Pool entry point: replay ONE instance (task granularity = instance,
    so an abort loses at most the in-flight instances, not whole windows).

    task = (source, instance, baseline) -> (instance_id, row, behavior).
    One bad instance can never kill the worker: it becomes an ERROR row.
    """
    source, instance, baseline = task
    if _WORKER_MVP is None:
        _worker_bootstrap()
    row = _new_row(instance)
    try:
        row, behavior = _replay_one_instance(
            _WORKER_MVP, _WORKER_APP, source, instance, baseline)
    except Exception as exc:
        row["result"] = "ERROR"
        row["outcome"] = "ERROR"
        row["error"] = "{}: {}".format(type(exc).__name__, exc)
        behavior = _error_behavior(instance, row["error"], "Online MVP replay (failed)")
        print("Instance {} failed: {} ({})".format(
            instance.get("id"), type(exc).__name__, exc), flush=True)
        traceback.print_exc()
    return instance.get("id"), row, behavior


def _expand_instances(instances):
    """One variant per focus track (original logic, extracted)."""
    expanded = []
    for instance in instances:
        track_ids = sorted(
            {
                int(obj["track_id"])
                for frame in instance["frames"]
                for obj in frame.get("objects", [])
                if obj.get("track_id") is not None
            }
        )
        if len(track_ids) <= 1:
            expanded.append(instance)
            continue
        original_focus = instance.get("focus_track_id")
        if original_focus is not None and int(original_focus) not in track_ids:
            expanded.append(instance)
        for track_id in track_ids:
            # Shallow copy: frames / robot_path / source_window are shared
            # read-only by every consumer; only id / focus /
            # precomputed_behavior differ per variant.
            clone = dict(instance)
            clone["focus_track_id"] = track_id
            clone["id"] = "{}_track_{}".format(instance.get("id"), track_id)
            expanded.append(clone)
    return expanded


class _WorkerWatchdog(threading.Thread):
    """Terminate the pool if a worker process dies or progress stalls.

    A dead worker (OOM / external kill) makes imap block forever on
    Windows; a stalled instance (pathological loop) does the same.  Either
    way, this thread turns an infinite hang into a loud, recoverable
    abort: the pool is terminated, the main loop marks the missing
    instances as ERROR rows and the durable CSV is still written.
    """

    def __init__(self, pool, stall_min):
        super().__init__(daemon=True)
        self._pool = pool
        self._stall_s = float(stall_min) * 60.0 if stall_min and stall_min > 0 else 0.0
        self._stop = threading.Event()
        self._last_progress = time.time()

    def note_progress(self):
        self._last_progress = time.time()

    def run(self):
        while not self._stop.is_set():
            try:
                workers = getattr(self._pool, "_pool", None) or []
                if workers:
                    alive = [w for w in workers if w.poll() is None]
                    if len(alive) < len(workers):
                        print("[watchdog] {} worker process(es) died; "
                              "terminating pool".format(len(workers) - len(alive)),
                              flush=True)
                        self._pool.terminate()
                        return
                if (self._stall_s > 0
                        and (time.time() - self._last_progress) > self._stall_s):
                    print("[watchdog] no instance finished within {:.0f} min; "
                          "terminating pool".format(self._stall_s / 60.0),
                          flush=True)
                    self._pool.terminate()
                    return
            except Exception:
                pass
            self._stop.wait(5.0)

    def stop(self):
        self._stop.set()


# ---------------------------------------------------------------------------
# TTC fast-scan verification (certifies the MVP patch, in-process)
# ---------------------------------------------------------------------------

def _replay_ttc_series(mvp, app, instance):
    replay = ExistingMvpReplay(mvp, app, instance)
    try:
        series = []
        for index in range(len(mvp.tracks)):
            _pos, snap = replay.advance_to(index)
            series.append(snap.get("ttc_nearest"))   # route + stationary basis
    finally:
        replay.close()
    return series


def run_ttc_verification(mvp, app, instances, k):
    if not hasattr(mvp, "TTC_FAST_SCAN"):
        print("TTC verification skipped: MVP fast-scan patch not applied.",
              flush=True)
        return
    default = mvp.TTC_FAST_SCAN
    print("== TTC fast-scan verification: first {} instance(s) =="
          .format(min(k, len(instances))), flush=True)
    mismatches, worst = 0, 0.0
    try:
        for instance in instances[:max(0, k)]:
            mvp.TTC_FAST_SCAN = False
            base_series = _replay_ttc_series(mvp, app, instance)
            mvp.TTC_FAST_SCAN = True
            fast_series = _replay_ttc_series(mvp, app, instance)
            for i, (a, b) in enumerate(zip(base_series, fast_series)):
                if (a is None) != (b is None):
                    mismatches += 1
                    print("  frame {}: {} vs {}".format(i, a, b), flush=True)
                elif a is not None:
                    d = abs(float(a) - float(b))
                    worst = max(worst, d)
                    if d > 1e-6:
                        mismatches += 1
                        print("  frame {}: {} vs {}".format(i, a, b), flush=True)
    finally:
        mvp.TTC_FAST_SCAN = default
    print("== verification {} (max |dttc| = {:.3e}) ==".format(
        "OK - fast scan reproduces the original" if mismatches == 0
        else "MISMATCHES: {}".format(mismatches), worst), flush=True)


# ---------------------------------------------------------------------------
# Batch I/O
# ---------------------------------------------------------------------------

def artifacts(selected):
    for key in selected:
        compressed = path("scenario_{}_instances".format(key))
        if compressed.suffix == ".gz":
            plain = compressed.with_suffix(".json")
        else:
            plain = compressed
        yield (plain if plain.exists() else compressed), compressed


def write_summary_csv(path, rows):
    import csv

    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _csv_path(output_dir, default_destination):
    if output_dir:
        return output_dir / "scenario_summary.csv"
    return default_destination.parent / "scenario_summary.csv"


def _new_row(instance):
    """Empty summary-CSV row.  All rows (success or error) share exactly
    these keys so the CSV schema stays stable."""
    return {
        "instance_id": instance.get("id"),
        "window_id": instance.get("window_id"),
        "focus_track_id": instance.get("focus_track_id"),
        "path_label": instance.get("robot_path_label", ""),
        "result": None,
        "outcome": None,
        "false_positive": None,
        "expected_action": None,
        "actual_action": None,
        "final_action": None,
        "correct_action": None,
        "early_enough": None,
        "planner_score": None,
        "safety_critical": None,
        "baseline_required": None,
        "required_frame": None,
        "required_action": None,
        "required_scenario": None,
        "required_ttc": None,
        "required_risk": None,
        "required_trust": None,
        "required_bbox_uncertainty": None,
        "required_route_uncertainty": None,
        "required_maneuver_uncertainty": None,
        "required_trajectory_uncertainty": None,
        "required_track_uncertainty": None,
        "required_topology_confidence": None,
        "trigger_action": None,
        "trigger_state": None,
        "trigger_scenario": None,
        "trigger_frame": None,
        "trigger_ttc": None,
        "trigger_trust": None,
        "timing_margin_frames": None,
        "safety_margin": None,
        "max_risk": None,
        "min_trust": None,
        "min_ttc": None,
        "collision": None,
        "near_miss": None,
        "failed_test": None,
        "baseline_min_ttc": None,
        "baseline_collision": None,
        "ground_truth_basis": None,
        "hazard_frame": None,
        "collision_frame": None,
        "near_miss_frame": None,
        "min_clearance_px": None,
        "min_clearance_frame": None,
        "min_clearance_track_id": None,
        "collision_clearance_px": None,
        "near_miss_clearance_px": None,
        "frame_period_sec": None,
        "route_prob": None,
        "route_uncertainty": None,
        "maneuver": None,
        "maneuver_confidence": None,
        "topology_label": None,
        "topology_confidence": None,
        "error": None,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("1", "2"), action="append")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=_default_workers(),
                        help="worker processes; default min(4, cpu). "
                             "1 = strictly sequential (original code path, "
                             "live per-instance logs).")
    parser.add_argument("--stall-min", type=int, default=60,
                        help="abort the worker pool if no instance finishes "
                             "within this many minutes (0 = off)")
    parser.add_argument("--verify-ttc", type=int, default=0, metavar="K",
                        help="first run the first K instances with the "
                             "original and the fast TTC scan and diff the "
                             "per-frame TTC series")
    args = parser.parse_args()

    mvp = load_existing_mvp()
    app = mvp.QApplication.instance() or mvp.QApplication([])

    print("precompute: workers={} (per-instance dispatch), stall_min={}".format(
        args.workers, args.stall_min), flush=True)

    summary_rows = []
    last_destination = None
    verify_done = False

    try:
        for source, default_destination in artifacts(args.scenario or ["1", "2"]):
            last_destination = default_destination

            try:
                payload = read_json(source)
                instances = payload.get("instances", [])
                normalise_window_frames(instances)
            except Exception as exc:
                print("Skipping {}: {} ({})".format(
                    source, type(exc).__name__, exc), flush=True)
                traceback.print_exc()
                continue

            instances = _expand_instances(instances)
            instance_by_id = {inst.get("id"): inst for inst in instances}

            if args.verify_ttc and not verify_done:
                verify_done = True
                run_ttc_verification(mvp, app, instances, args.verify_ttc)

            # --- baselines: once per window, in THIS process (same cost as
            #     the original, which computed them inline) ---
            window_first = {}
            window_order = []
            for inst in instances:
                wid = (inst.get("source_window", {})
                       .get("canonical_window_id") or inst.get("id"))
                if wid not in window_first:
                    window_first[wid] = inst
                    window_order.append(wid)
            baselines = {}
            for wid in window_order:
                baselines[wid] = run_proceed_baseline(mvp, app, window_first[wid])
                b = baselines[wid]
                extra = (" frame {}".format(b.get("required_frame"))
                         if b.get("required_frame") is not None else "")
                print("[baseline] {} -> {}{}".format(
                    wid, b.get("expected_action"), extra), flush=True)

            total = len(instances)
            by_id = {}
            done = [0]
            interrupted = False
            stop_run = False

            def _baseline_for(inst):
                wid = (inst.get("source_window", {})
                       .get("canonical_window_id") or inst.get("id"))
                return baselines[wid]

            if args.workers <= 1:
                # Original strictly-sequential path, in-process, with the
                # original live per-instance log lines.
                try:
                    for inst in instances:
                        iid = inst.get("id")
                        row = _new_row(inst)
                        try:
                            row, behavior = _replay_one_instance(
                                mvp, app, str(source), inst, _baseline_for(inst))
                        except Exception as exc:
                            row["result"] = "ERROR"
                            row["outcome"] = "ERROR"
                            row["error"] = "{}: {}".format(type(exc).__name__, exc)
                            behavior = _error_behavior(
                                inst, row["error"], "Online MVP replay (failed)")
                            print("Instance {} failed: {} ({})".format(
                                iid, type(exc).__name__, exc), flush=True)
                            traceback.print_exc()
                        done[0] += 1
                        by_id[iid] = (row, behavior)
                        print("[{}/{}] {} -> {} / {}".format(
                            done[0], total, iid,
                            row["outcome"], row["final_action"]), flush=True)
                except (Exception, KeyboardInterrupt) as exc:
                    interrupted = True
                    stop_run = isinstance(exc, KeyboardInterrupt)
                    print("Run aborted: {} ({})".format(
                        type(exc).__name__, exc), flush=True)
            else:
                ctx = multiprocessing.get_context("spawn")
                pool = ctx.Pool(processes=args.workers,
                                initializer=_worker_bootstrap)
                watchdog = _WorkerWatchdog(pool, args.stall_min)
                watchdog.start()
                try:
                    iterator = pool.imap_unordered(
                        _worker_replay_task,
                        [(str(source), inst, _baseline_for(inst))
                         for inst in instances],
                        chunksize=1)
                    for iid, row, behavior in iterator:
                        watchdog.note_progress()
                        done[0] += 1
                        by_id[iid] = (row, behavior)
                        print("[{}/{}] {} -> {} / {}".format(
                            done[0], total, iid,
                            row["outcome"], row["final_action"]), flush=True)
                except (Exception, KeyboardInterrupt) as exc:
                    interrupted = True
                    stop_run = isinstance(exc, KeyboardInterrupt)
                    print("Run aborted: {} ({})".format(
                        type(exc).__name__, exc), flush=True)
                finally:
                    watchdog.stop()
                    try:
                        pool.terminate()
                    except Exception:
                        pass
                    try:
                        pool.join()
                    except Exception:
                        pass

            # --- reassemble in instance order; only instances that were
            #     in-flight / not started at abort time become ERROR rows
            #     (at most ~workers of them with per-instance dispatch) ---
            for seq, inst in enumerate(instances, 1):
                iid = inst.get("id")
                if iid in by_id:
                    row, behavior = by_id[iid]
                else:
                    row = _new_row(inst)
                    row["result"] = "ERROR"
                    row["outcome"] = "ERROR"
                    row["error"] = "not completed: run interrupted or worker lost"
                    behavior = _error_behavior(
                        inst, row["error"], "Online MVP replay (not run)")
                    print("[{}/{}] {} -> ERROR / None".format(seq, total, iid),
                          flush=True)
                inst["precomputed_behavior"] = behavior
                summary_rows.append(row)

            if interrupted:
                print("Skipping output JSON for {} (run interrupted); "
                      "completed rows kept in CSV".format(source), flush=True)
            else:
                # BUGFIX: the per-track variants are new dicts and were
                # never serialized before (only the CSV kept them).
                payload["instances"] = instances
                destination = (
                    args.output_dir / default_destination.name
                    if args.output_dir else default_destination
                )
                write_json(destination, payload)
                print("Wrote {} from the existing MVP supervisor "
                      "({} instances)".format(destination, total), flush=True)
            # Durability: persist what we have after every source file so a
            # later failure cannot destroy earlier results.
            if summary_rows:
                write_summary_csv(_csv_path(args.output_dir, default_destination),
                                  summary_rows)

            if stop_run:
                break
    except KeyboardInterrupt:
        print("\nInterrupted during setup/baseline; writing CSV for "
              "completed rows.", flush=True)

    if summary_rows and last_destination is not None:
        csv_path = _csv_path(args.output_dir, last_destination)
        write_summary_csv(csv_path, summary_rows)
        print("Wrote {}".format(csv_path), flush=True)


if __name__ == "__main__":
    main()
