"""Dedicated, read-only GUI for generated Scenario 1/2 replay artifacts.

This module is launched only by ``tuve_mvp_2026_04_16.py --scenario`` so the
ordinary MVP viewer and its layout remain unchanged.

Info panel (updated):
  * per-frame block: action (colored), runtime state, scenario, trust,
    risk, TTC breakdown (min / nearest / front / stationary, colored
    against the configured alert/avoid thresholds), collision /
    near-miss / failed flags, and the intersection entry-gate status
    (blocked reason, blocking track, block time);
  * window-evaluation block from the recorded summary: PASS/FAIL +
    outcome, expected vs. actual, trigger frame/action/TTC, timing margin
    vs. the ground-truth required frame, safety margin, planner score,
    window min-TTC / min-trust / max-risk, physical collision flags, and
    the ground-truth hazard frames;
  * parallel mode: PASS/FAIL/ERROR counts, action + outcome histograms,
    collision and wait-at-gate counts, and a per-instance one-liner
    (result, outcome, trigger, margin).

In live mode the per-frame block comes from the running MVP; the window
evaluation block is the recorded one and is labeled as such (regenerate
the artifacts to rescore with the current code).
"""

import gzip
import html
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import QTimer, Qt
from PyQt6.QtGui import QFontDatabase
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QFrame, QHBoxLayout, QLabel, QMainWindow,
    QPushButton, QSlider, QTextBrowser, QVBoxLayout, QWidget,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.patches import Polygon as MplPolygon


ROOT = Path(__file__).resolve().parent
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
          "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]

# Panel colors
GREEN = "#1e7e34"
AMBER = "#b26a00"
ORANGE = "#ef6c00"
RED = "#c62828"
BLUE = "#1565c0"
GRAY = "#666"
FAINT = "#999"

ACTION_COLORS = {
    "PROCEED": GREEN,
    "GOAL_REACHED": BLUE,
    "AVOID_LEFT": AMBER,
    "YIELD": AMBER,
    "WAIT_BEFORE_INTERSECTION": ORANGE,
    "DEGRADED_MODE": RED,
    "EMERGENCY_STOP": RED,
}
STATE_COLORS = {
    "NORMAL": GREEN,
    "WARNING": AMBER,
    "DEGRADED": ORANGE,
    "UNSAFE": RED,
}


def read_json(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as source:
        return json.load(source)


def resolve_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _as_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def load_mvp_paths(config):
    path_db = (
        resolve_path(config["paths"]["dataset_root"])
        / config["extra_paths"]["robot_paths"]
    )

    if not path_db.exists():
        return {}

    with open(path_db, "r") as f:
        return json.load(f)


def load_config():
    with (ROOT / "mvp-config.json").open() as source:
        config = json.load(source)
    required = ("scenario_1_instances", "scenario_2_instances",
                "intersection_area", "robot_operating_area")
    missing = [key for key in required if key not in config.get("scenario_paths", {})]
    if missing:
        raise KeyError("mvp-config.json scenario_paths is missing: {}".format(
            ", ".join(missing)))
    return config


def scenario_files(config):
    paths = config["scenario_paths"]
    return {
        "Scenario 1 — Intersection": resolve_path(paths["scenario_1_instances"]),
        "Scenario 2 — Outside intersection": resolve_path(paths["scenario_2_instances"]),
    }


def load_polygon(path):
    if not path.exists():
        return []
    return read_json(path).get("polygon_image_px", [])


def configured_bev_folders(config):
    """Return BEV directories from the normal MVP dataset configuration.

    Mirrors the MVP, which resolves the mask folder from ``extra_paths``
    (``paths["mask_folder"]`` is only a fallback, not the source of
    truth there).
    """
    dataset_root = resolve_path(config["paths"]["dataset_root"])
    folders = []
    extra_mask = config.get("extra_paths", {}).get("mask_folder")
    if extra_mask:
        folders.append(dataset_root / extra_mask)
    if config["paths"].get("mask_folder"):
        folders.append(dataset_root / config["paths"]["mask_folder"])
    return folders


def find_bev_images(config):
    """Index numeric and camera-prefixed BEV image filenames by timestamp."""
    images = {}
    for folder in configured_bev_folders(config):
        if not folder.is_dir():
            continue
        for image in folder.glob("*.jpg"):
            match = re.search(r"(\d+)$", image.stem)
            if match is None:
                continue
            images.setdefault(int(match.group(1)), image)
        if images:
            break
    return images


class ReplayCanvas(FigureCanvasQTAgg):
    def __init__(self, intersection, operating_area, images):
        self.figure = Figure(figsize=(10, 7), tight_layout=True)
        self.ax = self.figure.add_subplot(111)
        super().__init__(self.figure)
        self.intersection = intersection
        self.operating_area = operating_area
        self.images = images
        self.last_image = None

    @staticmethod
    def cached_position(instance, index):
        if "_live_position" in instance:
            return instance["_live_position"]
        cached = instance.get("precomputed_behavior", {})
        positions = cached.get("positions", [])
        if positions:
            return positions[min(index, len(positions) - 1)]
        path = instance.get(
            "_resolved_robot_path",
            instance.get("robot_path", [])
        )
        return path[-1] if path else [0.0, 0.0]

    @staticmethod
    def cached_result(instance, index):
        """Per-frame result dict.

        Live mode returns the full runtime snapshot; precomputed mode
        returns the recorded entry.  Newer artifacts store a bare action
        string per frame, which is wrapped so callers can always use
        ``.get(...)``.
        """
        if "_live_result" in instance:
            return instance["_live_result"] or {}
        results = instance.get("precomputed_behavior", {}).get("actions", [])
        if not results:
            return {}
        entry = results[min(index, len(results) - 1)]
        if isinstance(entry, dict):
            return entry
        return {"action": entry}

    def render_replay(self, instances, index, mode_label="precomputed MVP"):
        self.ax.clear()
        if not instances:
            self.ax.set_xlim(0, 1500)
            self.ax.set_ylim(600, 0)
            self.ax.set_title("Scenario replay — no instances selected")
            self.draw_idle()
            return

        base = max(instances, key=lambda item: len(item.get("frames", [])))
        frames = base.get("frames", [])
        frame = frames[min(index, len(frames) - 1)] if frames else {}
        timestamp = int(frame.get("timestamp", 0))
        image_path = self.images.get(timestamp)
        if image_path:
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if image is not None:
                self.ax.imshow(image, cmap="gray", origin="upper")
                height, width = image.shape[:2]
            else:
                height, width = 600, 1500
        else:
            height, width = 600, 1500
            self.ax.imshow(np.zeros((height, width)), cmap="gray", origin="upper")

        if self.operating_area:
            self.ax.add_patch(MplPolygon(self.operating_area, closed=True, facecolor="limegreen",
                              edgecolor="lime", alpha=0.14, linewidth=2, zorder=10))
            self.ax.text(0.02, 0.035, "ROBOT OPERATING AREA", transform=self.ax.transAxes,
                         color="lime", weight="bold", fontsize=8, va="bottom", zorder=30)
        if self.intersection:
            self.ax.add_patch(MplPolygon(self.intersection, closed=True, facecolor="deepskyblue",
                              edgecolor="cyan", alpha=0.20, linewidth=2, zorder=11))
            self.ax.text(0.02, 0.075, "INTERSECTION", transform=self.ax.transAxes,
                         color="cyan", weight="bold", fontsize=8, va="bottom", zorder=30)

        focus_id = _as_int(base.get("focus_track_id"))
        for obj in frame.get("objects", []):
            polygon = obj.get("polygon", [])
            if len(polygon) < 3:
                continue
            obj_id = _as_int(obj.get("track_id"))
            focus = focus_id is not None and obj_id == focus_id
            self.ax.add_patch(MplPolygon(polygon, closed=True, fill=False,
                              edgecolor="red" if focus else "orange", linewidth=2 if focus else 1,
                              zorder=20))
            center = np.mean(np.asarray(polygon, dtype=float), axis=0)
            self.ax.text(center[0], center[1], str(obj.get("track_id")), color="yellow",
                         fontsize=7, zorder=21)

        for color_index, instance in enumerate(instances):
            # Same source the position dot uses, so line and dot match even
            # when the path was resolved against the live MVP path DB.
            path_pts = (instance.get("_resolved_robot_path")
                        or instance.get("robot_path", []))
            if len(path_pts) >= 2:
                x, y = zip(*path_pts)
                color = COLORS[color_index % len(COLORS)]
                self.ax.plot(x, y, "--", color=color, linewidth=1.6, alpha=0.75, zorder=15)
                px, py = self.cached_position(instance, index)
                if px is not None:
                    self.ax.scatter([px], [py], s=65, color=color, edgecolors="white",
                                    linewidths=0.5, zorder=25)

        self.ax.set_xlim(0, width)
        self.ax.set_ylim(height, 0)
        self.ax.set_aspect("equal", adjustable="box")
        self.ax.set_title("Scenario replay — recorded forklifts; {} AMR behavior".format(mode_label))
        self.draw_idle()


class ScenarioReplayWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("TUVE MVP — Scenario Replay")
        self.resize(1500, 900)
        self.config = load_config()
        self.mvp_paths = load_mvp_paths(self.config)
        scenario_paths = self.config["scenario_paths"]
        self.intersection = load_polygon(resolve_path(scenario_paths["intersection_area"]))
        self.operating_area = load_polygon(resolve_path(scenario_paths["robot_operating_area"]))
        self.canvas = ReplayCanvas(self.intersection, self.operating_area,
                                   find_bev_images(self.config))

        # Same TTC thresholds the MVP decision logic uses (mvp-config.json).
        self.ttc_alert_sec = float(self.config.get("ttc_alert_sec", 5.0))
        self.ttc_avoid_sec = float(self.config.get("ttc_avoid_sec", 3.0))

        self.payloads = {label: read_json(path) for label, path in scenario_files(self.config).items()
                         if path.exists()}
        if not self.payloads:
            raise FileNotFoundError(
                "No scenario replay artifacts found at paths configured in mvp-config.json"
            )
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.advance)
        self.frame_index = 0
        self.use_precomputed = "--precomputed" in sys.argv
        self.live_replays = {}
        self.live_mvp = None
        self.live_app = None

        self.scenario_select = QComboBox()
        self.scenario_select.addItems(self.payloads.keys())
        self.window_select = QComboBox()
        self.path_select = QComboBox()
        self.load_button = QPushButton("Load selection")
        self.play_button = QPushButton("▶ Play")
        self.reset_button = QPushButton("↻ Reset")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_label = QLabel()

        # Rich, scrollable, color-coded info panel (replaces the plain
        # QLabel that clipped once the content grew).
        self.info_label = QTextBrowser()
        self.info_label.setOpenExternalLinks(False)
        self.info_label.setFrameShape(QFrame.Shape.NoFrame)
        self.info_label.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))

        controls = QVBoxLayout()
        controls.addWidget(QLabel("Scenario")); controls.addWidget(self.scenario_select)
        controls.addWidget(QLabel("Recorded time window")); controls.addWidget(self.window_select)
        controls.addWidget(QLabel("Robot instance")); controls.addWidget(self.path_select)
        controls.addWidget(self.load_button)
        controls.addWidget(self.play_button); controls.addWidget(self.reset_button)
        controls.addWidget(self.frame_label); controls.addWidget(self.slider)
        controls.addWidget(QLabel("Replay details"))
        controls.addWidget(self.info_label, 1)
        panel = QWidget(); panel.setLayout(controls); panel.setFixedWidth(300)
        layout = QHBoxLayout(); layout.addWidget(self.canvas, 1); layout.addWidget(panel)
        root = QWidget(); root.setLayout(layout); self.setCentralWidget(root)

        self.scenario_select.currentTextChanged.connect(self.populate_windows)
        self.window_select.currentTextChanged.connect(self.populate_paths)
        self.load_button.clicked.connect(self.load_selection)
        self.play_button.clicked.connect(self.toggle_play)
        self.reset_button.clicked.connect(self.reset)
        self.slider.valueChanged.connect(self.seek)
        self.populate_windows()

    # ------------------------------------------------------------------
    # Selection
    # ------------------------------------------------------------------
    def resolve_robot_path(self, instance):
        label = instance.get("robot_path_label")

        if label and label in self.mvp_paths:
            waypoints = self.mvp_paths[label].get("waypoints", [])
            if len(waypoints) >= 2:
                return waypoints

        return instance.get("robot_path", [])

    def instances_for_window(self):
        window_id = self.window_select.currentData()
        return [item for item in self.payloads[self.scenario_select.currentText()]["instances"]
                if item.get("window_id", item.get("id")) == window_id]

    def selected_instances(self):
        variants = self.instances_for_window()
        selected = self.path_select.currentData()
        return variants if selected == "__all__" else [item for item in variants if item["id"] == selected]

    def populate_windows(self):
        payload = self.payloads[self.scenario_select.currentText()]
        windows = {}
        for item in payload["instances"]:
            windows.setdefault(item.get("window_id", item["id"]), item)
        self.window_select.blockSignals(True); self.window_select.clear()
        for window_id, item in windows.items():
            self.window_select.addItem("{} — forklift {}".format(window_id, item.get("focus_track_id", "?")), window_id)
        self.window_select.blockSignals(False)
        self.populate_paths()

    def populate_paths(self):
        variants = self.instances_for_window()
        self.path_select.blockSignals(True); self.path_select.clear()
        self.path_select.addItem("All robot instances (parallel)", "__all__")
        for item in variants:
            self.path_select.addItem(item.get("robot_path_label", item["id"]), item["id"])
        self.path_select.blockSignals(False)
        self.load_selection()

    def load_selection(self):
        self.timer.stop(); self.play_button.setText("▶ Play"); self.frame_index = 0
        self.live_replays = {}
        instances = self.selected_instances()
        if not instances:
            self.slider.blockSignals(True)
            self.slider.setRange(0, 0); self.slider.setValue(0)
            self.slider.blockSignals(False)
            self.render()
            return
        maximum = max(len(item.get("frames", [])) for item in instances) - 1
        self.slider.blockSignals(True); self.slider.setRange(0, max(0, maximum)); self.slider.setValue(0); self.slider.blockSignals(False)
        for instance in instances:
            instance["_resolved_robot_path"] = self.resolve_robot_path(instance)
            # Drop the previous session's live state so a fresh set of
            # replays cannot reuse stale positions/results.
            for key in ("_live_frame", "_live_position", "_live_result"):
                instance.pop(key, None)
        self.render()

    # ------------------------------------------------------------------
    # Live behavior
    # ------------------------------------------------------------------
    def render_live_behavior(self, instances):
        if self.live_mvp is None:
            from precompute_scenario_behaviors import (
                ExistingMvpReplay,
                load_existing_mvp,
            )

            self.live_mvp = load_existing_mvp()
            self.live_app = QApplication.instance()
            self._live_replay_type = ExistingMvpReplay

        for instance in instances:
            key = instance["id"]

            replay = self.live_replays.get(key)
            if replay is None:
                replay = self._live_replay_type(
                    self.live_mvp,
                    self.live_app,
                    instance,
                )
                self.live_replays[key] = replay
            cached = instance.get("_live_frame")
            if cached == self.frame_index:
                continue
            position, result = replay.advance_to(self.frame_index)
            instance["_live_frame"] = self.frame_index
            instance["_live_position"] = position
            instance["_live_result"] = result

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def _mode_label(self):
        return "live" if not self.use_precomputed else "precomputed"

    def render(self):
        instances = self.selected_instances()

        if not instances:
            self.frame_label.setText("Frame – / –")
            self.canvas.render_replay([], self.frame_index, self._mode_label())
            self.info_label.setHtml('<b>No robot instances for this window.</b>')
            return

        if not self.use_precomputed:
            self.render_live_behavior(instances)

        self.canvas.render_replay(instances, self.frame_index, self._mode_label())
        self.frame_label.setText("Frame {} / {}".format(self.frame_index, self.slider.maximum()))

        if self.path_select.currentData() == "__all__":
            self.info_label.setHtml(self._multi_instance_html(instances))
        else:
            self.info_label.setHtml(self._single_instance_html(instances[0]))

    # ------------------------------------------------------------------
    # Info panel helpers
    # ------------------------------------------------------------------
    def _span(self, text, color=None, bold=False):
        style = []
        if color:
            style.append("color:{};".format(color))
        if bold:
            style.append("font-weight:bold;")
        escaped = html.escape(str(text))
        if style:
            return '<span style="{}">{}</span>'.format("".join(style), escaped)
        return escaped

    def _section(self, title):
        return ('<div style="margin-top:10px;font-weight:bold;border-top:1px solid #cccccc;'
                'padding-top:4px;">{}</div>').format(html.escape(str(title)))

    def _kv(self, key, value_html):
        return '<div><span style="color:{};">{}</span> {}</div>'.format(GRAY, html.escape(str(key)), value_html)

    @staticmethod
    def _fmt(value, default="–", spec=None):
        if value is None:
            return default
        if spec is None:
            return html.escape(str(value))
        try:
            return format(float(value), spec)
        except (TypeError, ValueError):
            return html.escape(str(value))

    def _ttc_one(self, value, colored=False):
        if value is None:
            return self._span("N/A", FAINT)
        try:
            value = float(value)
        except (TypeError, ValueError):
            return html.escape(str(value))
        if not np.isfinite(value):
            return self._span("N/A", FAINT)
        text = "{:.1fs}".format(value)
        if not colored:
            return text
        # Colored against the same thresholds the MVP alert/avoid logic uses.
        if value < self.ttc_avoid_sec:
            return self._span(text, RED, True)
        if value < self.ttc_alert_sec:
            return self._span(text, AMBER, True)
        return self._span(text, GREEN)

    def _gate_html(self, snap):
        """Intersection entry-gate status (the v3 headline)."""
        entry = snap.get("intersection_entry") or {}
        if snap.get("intersection_blocked"):
            detail = str(entry.get("reason") or "blocked")
            track = entry.get("blocking_track")
            if track is not None:
                detail += " · track {}".format(track)
            block_time = entry.get("block_time")
            if block_time is not None:
                detail += " · t≈{}s".format(block_time)
            return self._kv("Gate", self._span("BLOCKED — " + detail, RED, True))
        return self._kv("Gate", self._span("clear", GREEN))

    def _frame_html(self, snap):
        """Per-frame block.  Live mode: full snapshot; precomputed mode:
        whatever the artifact recorded (action in current artifacts)."""
        parts = [self._section("frame {}".format(self.frame_index))]

        action = snap.get("action")
        if action is not None:
            parts.append(self._kv("Action", self._span(action, ACTION_COLORS.get(str(action)), True)))
        state = snap.get("runtime_state")
        if state:
            parts.append(self._kv("State", self._span(state, STATE_COLORS.get(str(state)), True)))
        scenario = snap.get("scenario")
        if scenario not in (None, "NONE", ""):
            parts.append(self._kv("Scenario", scenario))
        if snap.get("trust") is not None:
            parts.append(self._kv("Trust", self._fmt(snap.get("trust"), spec=".2f")))
        if snap.get("risk") is not None:
            parts.append(self._kv("Risk", self._fmt(snap.get("risk"), spec=".2f")))

        if any(key in snap for key in ("ttc", "ttc_nearest", "ttc_front", "ttc_stationary")):
            parts.append(self._kv("TTC min", self._ttc_one(snap.get("ttc"))))
            parts.append(self._kv("TTC nearest", self._ttc_one(snap.get("ttc_nearest"), colored=True)))
            parts.append(self._kv("TTC front/station",
                                  self._ttc_one(snap.get("ttc_front")) + " / "
                                  + self._ttc_one(snap.get("ttc_stationary"))))

        if any(key in snap for key in ("collision", "near_miss", "failed_test")):
            flags = []
            if snap.get("collision"):
                flags.append(self._span("COLLISION", RED, True))
            if snap.get("near_miss"):
                flags.append(self._span("near-miss", ORANGE, True))
            if snap.get("failed_test"):
                flags.append(self._span("failed", RED, True))
            parts.append(self._kv("Flags", " ".join(flags) if flags else self._span("clean", GREEN)))

        if "intersection_blocked" in snap or snap.get("intersection_entry"):
            parts.append(self._gate_html(snap))

        if snap.get("topology_label") is not None or snap.get("topology_confidence") is not None:
            parts.append(self._kv("Topology", "{} ({})".format(
                snap.get("topology_label") or "–",
                self._fmt(snap.get("topology_confidence"), spec=".2f"))))
        if snap.get("route_prob") is not None or snap.get("route_uncertainty") is not None:
            parts.append(self._kv("Route", "prob {} · unc {}".format(
                self._fmt(snap.get("route_prob"), spec=".2f"),
                self._fmt(snap.get("route_uncertainty"), spec=".2f"))))
        if snap.get("maneuver"):
            parts.append(self._kv("Maneuver", "{} ({})".format(
                snap.get("maneuver"),
                self._fmt(snap.get("maneuver_confidence"), spec=".2f"))))

        if self.use_precomputed:
            parts.append(self._span("per-frame readout recorded: action only — run live for full values", FAINT))
        return parts

    def _summary_html(self, instance):
        """Window-evaluation block from the recorded summary."""
        summary = (instance.get("precomputed_behavior") or {}).get("summary") or {}
        if not summary:
            return [self._section("window evaluation"),
                    self._span("no recorded summary — regenerate artifacts", FAINT)]

        trigger = summary.get("trigger") or {}
        baseline = summary.get("baseline") or {}
        note = " (recorded)" if not self.use_precomputed else ""
        parts = [self._section("window evaluation" + note)]

        result = summary.get("result")
        if result == "ERROR":
            parts.append(self._kv("Result", self._span("ERROR", RED, True)))
            if summary.get("error"):
                parts.append(self._span(str(summary.get("error")), RED))
            return parts
        color = GREEN if result == "PASS" else RED if result == "FAIL" else GRAY
        parts.append(self._kv("Result", self._span("{} · {}".format(result, summary.get("outcome", "–")), color, True)))
        parts.append(self._kv("Expected", summary.get("expected_action", "–")))
        parts.append(self._kv("Actual", summary.get("actual_action", summary.get("final_action", "–"))))
        if summary.get("planner_score") is not None:
            parts.append(self._kv("Planner score", "{:d} / 2".format(int(summary.get("planner_score")))))

        required = baseline.get("required_frame")
        if trigger:
            detail = "f{} {}".format(trigger.get("frame"), trigger.get("action"))
            ttc = trigger.get("ttc")
            if ttc is not None and np.isfinite(ttc):
                detail += " · ttc {:.1fs}".format(ttc)
            parts.append(self._kv("Trigger", detail))
            timing = "req f{}".format(required) if required is not None else "req –"
            margin = summary.get("timing_margin_frames")
            if margin is not None:
                timing += " · margin {:+d}f".format(int(margin))
            parts.append(self._kv("Timing", timing))
        else:
            detail = "none"
            if required is not None:
                detail += " (GT required f{})".format(required)
            parts.append(self._kv("Trigger", detail))

        if summary.get("safety_margin") is not None:
            parts.append(self._kv("Safety margin", "{:.1fs".format(summary.get("safety_margin")).rstrip("s") + "s"))

        parts.append(self._kv("Window", "minTTC {} · minTrust {} · maxRisk {}".format(
            self._fmt(summary.get("min_ttc"), spec=".1f"),
            self._fmt(summary.get("min_trust"), spec=".2f"),
            self._fmt(summary.get("max_risk"), spec=".2f"))))

        phys = []
        if summary.get("collision"):
            phys.append(self._span("collision", RED, True))
        if summary.get("near_miss"):
            phys.append(self._span("near-miss", ORANGE, True))
        if summary.get("failed_test"):
            phys.append(self._span("failed", RED, True))
        parts.append(self._kv("Physical", " ".join(phys) if phys else self._span("none", GREEN)))

        hazards = []
        for label, key in (("collision", "collision_frame"),
                           ("corridor", "corridor_frame"),
                           ("intersection", "intersection_frame")):
            value = baseline.get(key)
            if value is not None:
                hazards.append("{} f{}".format(label, value))
        if hazards:
            parts.append(self._kv("GT hazards", ", ".join(hazards)))
        if baseline.get("required_action"):
            parts.append(self._kv("GT required", "{} ({}) @f{}".format(
                baseline.get("required_action"),
                baseline.get("required_scenario", "–"),
                baseline.get("required_frame", "–"))))
        return parts

    def _single_instance_html(self, instance):
        snap = ReplayCanvas.cached_result(instance, self.frame_index)

        parts = [self._header_html()]
        parts.append(self._kv("Forklift", instance.get("focus_track_id", "–")))
        parts.append(self._kv("Path", instance.get("robot_path_label", instance.get("id", "–"))))
        parts.extend(self._frame_html(snap))
        parts.extend(self._summary_html(instance))
        return "".join(parts)

    def _multi_instance_html(self, instances):
        parts = [self._header_html()]

        summaries = [
            (i.get("precomputed_behavior") or {}).get("summary") or {}
            for i in instances
        ]
        pass_count = sum(1 for s in summaries if s.get("result") == "PASS")
        error_count = sum(1 for s in summaries if s.get("result") == "ERROR")
        fail_count = len(summaries) - pass_count - error_count

        outcomes, actions = {}, {}
        collisions = 0
        waits = 0
        for s in summaries:
            key = s.get("outcome", "UNKNOWN")
            outcomes[key] = outcomes.get(key, 0) + 1
            trig = s.get("trigger") or {}
            action = trig.get("action") or s.get("final_action") or "NONE"
            actions[action] = actions.get(action, 0) + 1
            if s.get("collision"):
                collisions += 1
            if action == "WAIT_BEFORE_INTERSECTION":
                waits += 1

        result_bits = "PASS {}".format(pass_count)
        if fail_count:
            result_bits += " · FAIL {}".format(fail_count)
        if error_count:
            result_bits += " · ERROR {}".format(error_count)

        parts.append(self._section("{} robot instances (parallel)".format(len(instances))))
        parts.append(self._kv("Result", result_bits))
        parts.append(self._kv("Actions", ", ".join("{}={}".format(k, v) for k, v in sorted(actions.items())) or "–"))
        parts.append(self._kv("Outcomes", ", ".join("{}={}".format(k, v) for k, v in sorted(outcomes.items())) or "–"))
        parts.append(self._kv("Collisions", "{}{}".format(
            collisions, " · {} wait-at-gate".format(waits) if waits else "")))

        parts.append(self._section("per instance"))
        for instance, s in zip(instances, summaries):
            label = instance.get("robot_path_label", instance.get("id", "?"))
            result = s.get("result")
            if result is None:
                parts.append("<div>· {}: {}</div>".format(
                    html.escape(str(label)), self._span("no recorded summary", FAINT)))
                continue
            color = GREEN if result == "PASS" else RED
            line = "· {}: {}".format(html.escape(str(label)), self._span(result, color, True))
            if result == "ERROR":
                parts.append("<div>{}</div>".format(line))
                continue
            trig = s.get("trigger") or {}
            baseline = s.get("baseline") or {}
            if trig:
                detail = "f{} {}".format(trig.get("frame"), trig.get("action"))
                margin = s.get("timing_margin_frames")
                if margin is not None:
                    detail += " (+{}f)".format(int(margin))
            else:
                required = baseline.get("required_frame")
                detail = "no trigger" + (" (req f{})".format(required) if required is not None else "")
            line += " · {}<br>&nbsp;&nbsp;&nbsp;&nbsp;{}".format(
                html.escape(str(s.get("outcome", "–"))), detail)
            parts.append("<div>{}</div>".format(line))
        return "".join(parts)

    def _header_html(self):
        mode = self._mode_label()
        color = BLUE if mode == "live" else GRAY
        return ('<div style="font-weight:bold;font-size:11px;">'
                + html.escape(str(self.window_select.currentData() or "–"))
                + "&nbsp;&nbsp;" + self._span(mode.upper(), color, True)
                + "</div>")

    # ------------------------------------------------------------------
    # Playback
    # ------------------------------------------------------------------
    def seek(self, value):
        self.frame_index = value
        self.render()

    def advance(self):
        if self.frame_index >= self.slider.maximum():
            self.timer.stop(); self.play_button.setText("↻ Replay"); return
        self.slider.setValue(self.frame_index + 1)

    def toggle_play(self):
        if self.timer.isActive():
            self.timer.stop(); self.play_button.setText("▶ Play")
        else:
            if self.frame_index >= self.slider.maximum():
                self.reset()
            self.timer.start(); self.play_button.setText("⏸ Pause")

    def reset(self):
        self.timer.stop(); self.play_button.setText("▶ Play")
        self.frame_index = 0
        self.slider.blockSignals(True)
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.render()


def run():
    app = QApplication(sys.argv)
    window = ScenarioReplayWindow()
    window.show()
    return app.exec()
