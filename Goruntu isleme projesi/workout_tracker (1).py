"""
WORKOUT TRACKER  -  OpenCV + NumPy + MediaPipe pose, phone camera via IP Webcam
=============================================================================

Install:   pip install opencv-python numpy mediapipe
Optional:  pip install pyttsx3        (spoken voice; beeps work without it)

Run:       python workout_tracker.py                       (uses PHONE_URL below)
           python workout_tracker.py http://IP:8080/video
           python workout_tracker.py 0                     (PC webcam, for testing)
           add  --rotate 90  if the picture is sideways

Turn features ON/OFF:
   * in the code      -> edit the FEATURES dictionary below (True / False)
   * in the interface -> Menu > Settings (click a feature to switch it)

Keys
   Menu:     1-6 exercise | R routines | S stats | T settings | F fullscreen | Q quit
   Session:  SPACE skip rest / start | N next set | E end & summary | M menu
             G graph | B body guide | X mirror | V voice+beep | K recalibrate
             F fullscreen | Q quit
   Others:   ESC = back
"""
import argparse
import csv
import json
import math
import os
import queue
import socket
import sqlite3
import threading
import time
import urllib.request
from collections import deque
from contextlib import closing
from datetime import date, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

try:
    import winsound  # Windows only (beeps)
except ImportError:
    winsound = None

# =====================================================================
#  CONFIG  -  change things here
# =====================================================================
PHONE_URL = "http://10.243.30.13:8080/video"   # <- your IP Webcam address

# Switch features ON (True) or OFF (False). Can also be toggled in Settings.
FEATURES = {
    "form_feedback":    True,   # warn about sagging hips, caving knees, swinging...
    "half_rep_check":   True,   # do not count reps that are not deep enough
    "auto_calibration": True,   # first reps measure YOUR range of motion
    "tempo_check":      True,   # warn if you move too fast
    "sound":            True,   # beeps
    "voice":            True,   # spoken counts and warnings (needs pyttsx3)
    "history":          True,   # save sets to SQLite + CSV, records, streaks
    "dashboard":        True,   # phone web dashboard
    "angle_graph":      True,   # picture-in-picture angle-over-time graph
    "pose_guide":       True,   # picture-in-picture "how your body should look"
    "skeleton":         True,   # draw the tracked skeleton on the video
    "mirror":           False,  # flip the picture like a mirror
}
FEATURE_LABELS = {
    "form_feedback": "Form feedback",
    "half_rep_check": "Half-rep detection",
    "auto_calibration": "Auto-calibration",
    "tempo_check": "Tempo check",
    "sound": "Beep sounds",
    "voice": "Voice (pyttsx3)",
    "history": "Save history",
    "dashboard": "Web dashboard",
    "angle_graph": "Angle graph (PiP)",
    "pose_guide": "Body guide (PiP)",
    "skeleton": "Draw skeleton",
    "mirror": "Mirror view",
}

DASH_PORT = 8000
CALIB_REPS = 3          # reps used to measure your own range of motion
CALIB_MIN_RANGE = 40    # degrees a calibration rep must travel
MIN_PHASE_S = 0.5       # down/up phase shorter than this = "too fast"
READY_FIRST = 8         # seconds to get into position before the first set
READY_NEXT = 4          # seconds before each following set
GRAPH_WINDOW_S = 8.0    # seconds shown in the angle graph
MIN_VISIBILITY = 0.5

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "pose_landmarker_full.task")
DB_PATH = os.path.join(BASE, "workout_history.db")
CSV_PATH = os.path.join(BASE, "workout_history.csv")
CALIB_PATH = os.path.join(BASE, "calibration.json")
SETTINGS_PATH = os.path.join(BASE, "settings.json")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_full/float16/latest/pose_landmarker_full.task")

W, H = 1280, 720
WINDOW = "Workout Tracker"

# =====================================================================
#  EXERCISE DEFINITIONS
#  Angle thresholds (degrees): rest_th = back at start, leave_th = started
#  moving, target_th = deep enough to count. They are replaced by your own
#  values after auto-calibration.
# =====================================================================
EXERCISES = [
    dict(key="pushup", name="Push-ups", mode="reps", rest="high",
         rest_th=155, leave_th=140, target_th=100,
         joints=((11, 13, 15), (12, 14, 16)), met=8.0, sec_per_rep=3.0,
         deeper="Go lower!",
         tip="Phone on floor, SIDE view, full body in frame",
         cues=("Body in a straight line", "Elbows to about 90 deg")),
    dict(key="squat", name="Squats", mode="reps", rest="high",
         rest_th=160, leave_th=150, target_th=105,
         joints=((23, 25, 27), (24, 26, 28)), met=5.0, sec_per_rep=3.5,
         deeper="Go deeper!",
         tip="SIDE view (or front for knee check), full body",
         cues=("Chest up, knees over toes", "Thighs parallel to floor")),
    dict(key="curl", name="Bicep curls", mode="reps", rest="high",
         rest_th=150, leave_th=130, target_th=55,
         joints=((11, 13, 15), (12, 14, 16)), met=3.5, sec_per_rep=3.0,
         deeper="Curl higher!",
         tip="Side or front view, upper body in frame",
         cues=("Elbows stay by your sides", "No swinging")),
    dict(key="press", name="Shoulder press", mode="reps", rest="low",
         rest_th=105, leave_th=125, target_th=155,
         joints=((11, 13, 15), (12, 14, 16)), met=4.0, sec_per_rep=3.5,
         deeper="Press higher!",
         tip="FRONT view, arms and head in frame",
         cues=("Press straight overhead", "Both arms evenly")),
    dict(key="situp", name="Sit-ups", mode="reps", rest="high",
         rest_th=120, leave_th=105, target_th=80,
         joints=((11, 23, 25), (12, 24, 26)), met=4.0, sec_per_rep=3.0,
         deeper="Sit up higher!",
         tip="SIDE view, body and knees in frame",
         cues=("Knees bent, feet flat", "Curl up, do not pull your neck")),
    dict(key="plank", name="Plank (timer)", mode="hold", hold_min=155,
         joints=((11, 23, 27), (12, 24, 28)), met=3.8, sec_per_rep=1.0,
         tip="SIDE view, shoulders to ankles in frame",
         cues=("Straight line head to heels", "Do not let hips sag")),
]
EX_INDEX = {e["key"]: i for i, e in enumerate(EXERCISES)}

# Stick figures for the body guide. Joint order:
# head, shoulder, elbow, wrist, hip, knee, ankle   (x, y in 0..1, facing right)
POSES = {
    "pushup": dict(floor=0.84,
        start=[(0.92, 0.38), (0.80, 0.45), (0.79, 0.62), (0.78, 0.80),
               (0.44, 0.615), (0.26, 0.70), (0.08, 0.78)],
        end=[(0.90, 0.62), (0.78, 0.68), (0.60, 0.62), (0.70, 0.82),
             (0.43, 0.74), (0.25, 0.771), (0.08, 0.80)]),
    "squat": dict(floor=0.93,
        start=[(0.50, 0.10), (0.50, 0.24), (0.55, 0.36), (0.66, 0.34),
               (0.50, 0.48), (0.50, 0.70), (0.50, 0.92)],
        end=[(0.51, 0.34), (0.47, 0.48), (0.57, 0.52), (0.68, 0.50),
             (0.38, 0.70), (0.60, 0.72), (0.46, 0.92)]),
    "curl": dict(floor=0.93,
        start=[(0.50, 0.10), (0.50, 0.24), (0.52, 0.40), (0.53, 0.56),
               (0.50, 0.50), (0.50, 0.72), (0.50, 0.92)],
        end=[(0.50, 0.10), (0.50, 0.24), (0.52, 0.40), (0.66, 0.30),
             (0.50, 0.50), (0.50, 0.72), (0.50, 0.92)]),
    "press": dict(floor=0.96,
        start=[(0.50, 0.19), (0.50, 0.33), (0.56, 0.46), (0.56, 0.28),
               (0.50, 0.57), (0.50, 0.77), (0.50, 0.95)],
        end=[(0.50, 0.19), (0.50, 0.33), (0.57, 0.20), (0.56, 0.04),
             (0.50, 0.57), (0.50, 0.77), (0.50, 0.95)]),
    "situp": dict(floor=0.88,
        start=[(0.07, 0.84), (0.18, 0.85), (0.24, 0.79), (0.17, 0.75),
               (0.45, 0.86), (0.62, 0.62), (0.76, 0.86)],
        end=[(0.38, 0.47), (0.40, 0.60), (0.53, 0.62), (0.60, 0.56),
             (0.45, 0.86), (0.62, 0.62), (0.76, 0.86)]),
    "plank": dict(floor=0.84,
        start=[(0.90, 0.46), (0.76, 0.55), (0.76, 0.80), (0.92, 0.82),
               (0.42, 0.685), (0.25, 0.752), (0.08, 0.82)],
        end=[(0.90, 0.46), (0.76, 0.55), (0.76, 0.80), (0.92, 0.82),
             (0.42, 0.685), (0.25, 0.752), (0.08, 0.82)]),
}
POSES = {k: dict(floor=v["floor"],
                 start=np.array(v["start"], np.float32),
                 end=np.array(v["end"], np.float32)) for k, v in POSES.items()}

# (exercise key, sets, reps or seconds)
ROUTINES = [
    dict(name="Quick Starter", rest=20, desc="Short full-body warm-up",
         steps=[("squat", 2, 10), ("pushup", 2, 8), ("plank", 1, 30)]),
    dict(name="Upper Body", rest=30, desc="Chest, arms and shoulders",
         steps=[("pushup", 3, 10), ("curl", 3, 12), ("press", 3, 10)]),
    dict(name="Leg Day", rest=30, desc="Legs and a core finisher",
         steps=[("squat", 4, 15), ("plank", 2, 30)]),
    dict(name="Core Crusher", rest=25, desc="Abs and stability",
         steps=[("situp", 3, 15), ("plank", 2, 45)]),
    dict(name="Full Body Burn", rest=30, desc="Everything, the big one",
         steps=[("pushup", 3, 10), ("squat", 3, 15), ("situp", 3, 12),
                ("plank", 2, 45)]),
]

DEFAULT_SETTINGS = dict(sets=3, reps=10, hold=30, rest=30, weight=70)
SETTING_STEPPERS = [  # key, label, min, max, step
    ("sets", "Sets", 1, 10, 1),
    ("reps", "Reps per set", 1, 50, 1),
    ("hold", "Plank hold (s)", 10, 180, 5),
    ("rest", "Rest between sets (s)", 5, 180, 5),
    ("weight", "Body weight (kg)", 30, 200, 1),
]

WHITE, GRAY, GOLD = (255, 255, 255), (170, 170, 170), (80, 200, 255)
GREEN, RED, ORANGE, CYAN = (0, 220, 0), (60, 60, 255), (0, 165, 255), (255, 255, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX


# =====================================================================
#  SMALL HELPERS (NumPy / OpenCV)
# =====================================================================
def load_json(path, default):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def save_json(path, data):
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        print("could not save", path, e)


def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading pose model (one time, ~9 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Done.")


def angle3(a, b, c):
    """Angle at b (degrees) between points a-b-c, using NumPy vectors."""
    v1, v2 = np.asarray(a, float) - b, np.asarray(c, float) - b
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if n < 1e-9:
        return 180.0
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / n, -1.0, 1.0))))


def side_angle(P, joints):
    """Angle of whichever body side (left/right) is more visible."""
    best_a, best_side, best_vis = None, 0, 0.0
    for sd, (a, b, c) in enumerate(joints):
        pts = P[[a, b, c]]
        vis = float(pts[:, 3].min())
        if vis > best_vis:
            best_vis, best_side = vis, sd
            best_a = angle3(pts[0, :2], pts[1, :2], pts[2, :2])
    if best_vis < MIN_VISIBILITY:
        return None, 0
    return best_a, best_side


def local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def estimate(steps, rest, weight):
    """(minutes, kcal) estimate for a routine from MET values."""
    secs = kcal = 0.0
    for key, sets, target in steps:
        ex = EXERCISES[EX_INDEX[key]]
        work = target * ex["sec_per_rep"]
        kcal += sets * ex["met"] * weight * work / 3600.0
        secs += sets * (work + READY_NEXT + rest)
    return secs / 60.0, kcal


def txt(img, s, org, scale=0.7, color=WHITE, thick=1, center=False,
        vcenter=False, shadow=True):
    (tw, th), _ = cv2.getTextSize(s, FONT, scale, thick)
    x, y = org
    if center:
        x -= tw // 2
    if vcenter:
        y += th // 2
    if shadow:   # dark outline so text is readable on any video
        cv2.putText(img, s, (x, y), FONT, scale, (0, 0, 0),
                    thick + (3 if scale >= 0.7 else 1), cv2.LINE_AA)
    cv2.putText(img, s, (x, y), FONT, scale, color, thick, cv2.LINE_AA)


def panel(img, x1, y1, x2, y2, color=(0, 0, 0), alpha=0.55):
    """Semi-transparent rectangle (alpha blend with cv2.addWeighted)."""
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(img.shape[1], int(x2)), min(img.shape[0], int(y2))
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    overlay = np.full_like(roi, color)
    img[y1:y2, x1:x2] = cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0)


def letterbox(frame, w=W, h=H):
    canvas = np.zeros((h, w, 3), np.uint8)
    fh, fw = frame.shape[:2]
    scale = min(w / fw, h / fh)
    nw, nh = int(fw * scale), int(fh * scale)
    x0, y0 = (w - nw) // 2, (h - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = cv2.resize(frame, (nw, nh))
    return canvas


SKELETON = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23),
            (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28)]


def draw_skeleton(frame, Pn, joints=None, ang=None):
    """Draw the skeleton; highlight the joints used for counting."""
    h, w = frame.shape[:2]
    px = (Pn[:, :2] * np.array([w, h], np.float32)).astype(int)
    vis = Pn[:, 3] > MIN_VISIBILITY
    for a, b in SKELETON:
        if vis[a] and vis[b]:
            cv2.line(frame, tuple(px[a]), tuple(px[b]), (0, 200, 0), 2, cv2.LINE_AA)
    for i in {i for pair in SKELETON for i in pair}:
        if vis[i]:
            cv2.circle(frame, tuple(px[i]), 4, (0, 0, 255), -1, cv2.LINE_AA)
    if joints is not None and all(vis[list(joints)]):
        a, b, c = joints
        cv2.line(frame, tuple(px[a]), tuple(px[b]), (0, 255, 255), 4, cv2.LINE_AA)
        cv2.line(frame, tuple(px[b]), tuple(px[c]), (0, 255, 255), 4, cv2.LINE_AA)
        cv2.circle(frame, tuple(px[b]), 8, (0, 255, 255), -1, cv2.LINE_AA)
        if ang is not None:
            cv2.putText(frame, f"{ang:.0f}", (px[b][0] + 12, px[b][1] - 10), FONT,
                        0.8, (0, 255, 255), 2, cv2.LINE_AA)


class LatestFrameReader:
    """Reads the stream in a thread and keeps only the newest frame (no lag)."""

    def __init__(self, source):
        self.cap = cv2.VideoCapture(source)
        self.frame = None
        self.last_ok = 0.0
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            with self.lock:
                self.frame = frame
                self.last_ok = time.time()

    def read(self):
        with self.lock:
            f, self.frame = self.frame, None
            return f

    @property
    def connected(self):
        return time.time() - self.last_ok < 2.0

    def stop(self):
        self.running = False
        self.cap.release()


# =====================================================================
#  SOUND  (beeps + voice in a background thread)
# =====================================================================
class Sound:
    def __init__(self, features):
        self.f = features
        self.q = queue.Queue()
        self.engine = None
        self.tried = False
        threading.Thread(target=self._worker, daemon=True).start()

    def beep(self, freq=900, ms=70):
        if self.f["sound"]:
            self.q.put(("beep", freq, ms))

    def say(self, text, force=False):
        if not self.f["voice"]:
            return
        if not force and self.q.qsize() > 1:   # never build up a backlog
            return
        self.q.put(("say", text))

    def _worker(self):
        while True:
            kind, *a = self.q.get()
            try:
                if kind == "beep":
                    if winsound:
                        winsound.Beep(int(a[0]), int(a[1]))
                    else:
                        print("\a", end="", flush=True)
                elif kind == "say":
                    if not self.tried:
                        self.tried = True
                        try:
                            import pyttsx3
                            self.engine = pyttsx3.init()
                            self.engine.setProperty("rate", 175)
                        except Exception:
                            print("[voice] pyttsx3 missing: pip install pyttsx3 "
                                  "(beeps still work)")
                    if self.engine:
                        self.engine.say(a[0])
                        self.engine.runAndWait()
            except Exception:
                pass


# =====================================================================
#  HISTORY  (SQLite + CSV, records, streaks, weekly summary)
# =====================================================================
class History:
    def __init__(self, features):
        self.f = features
        with closing(sqlite3.connect(DB_PATH)) as con:
            con.execute("CREATE TABLE IF NOT EXISTS sessions(id INTEGER PRIMARY KEY "
                        "AUTOINCREMENT, start TEXT, end TEXT, plan TEXT, kcal REAL)")
            con.execute("CREATE TABLE IF NOT EXISTS sets(id INTEGER PRIMARY KEY "
                        "AUTOINCREMENT, session_id INTEGER, ts TEXT, day TEXT, "
                        "exercise TEXT, set_no INTEGER, value REAL, unit TEXT, "
                        "target REAL, duration REAL, kcal REAL, form_warnings INTEGER, "
                        "half_reps INTEGER, avg_down REAL, avg_up REAL)")
            con.commit()

    def start_session(self, plan):
        if not self.f["history"]:
            return None
        with closing(sqlite3.connect(DB_PATH)) as con:
            cur = con.execute("INSERT INTO sessions(start, plan) VALUES(?,?)",
                              (datetime.now().isoformat(timespec="seconds"), plan))
            con.commit()
            return cur.lastrowid

    def end_session(self, sid, kcal):
        if sid is None:
            return
        with closing(sqlite3.connect(DB_PATH)) as con:
            con.execute("UPDATE sessions SET end=?, kcal=? WHERE id=?",
                        (datetime.now().isoformat(timespec="seconds"), kcal, sid))
            con.commit()

    def best(self, key):
        with closing(sqlite3.connect(DB_PATH)) as con:
            row = con.execute("SELECT MAX(value) FROM sets WHERE exercise=?",
                              (key,)).fetchone()
        return row[0] if row and row[0] is not None else None

    def log_set(self, sid, rec):
        if not self.f["history"]:
            return
        now = datetime.now()
        row = (sid, now.isoformat(timespec="seconds"), now.date().isoformat(),
               rec["key"], rec["set_no"], rec["value"], rec["unit"], rec["target"],
               rec["duration"], rec["kcal"], rec["form"], rec["half"],
               rec["avg_down"], rec["avg_up"])
        with closing(sqlite3.connect(DB_PATH)) as con:
            con.execute("INSERT INTO sets(session_id, ts, day, exercise, set_no, value,"
                        " unit, target, duration, kcal, form_warnings, half_reps,"
                        " avg_down, avg_up) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)", row)
            con.commit()
        new = not os.path.exists(CSV_PATH)
        with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["session", "timestamp", "date", "exercise", "set", "value",
                            "unit", "target", "duration_s", "kcal", "form_warnings",
                            "half_reps", "avg_down_s", "avg_up_s"])
            w.writerow(row)

    def streak(self):
        with closing(sqlite3.connect(DB_PATH)) as con:
            days = {r[0] for r in con.execute("SELECT DISTINCT day FROM sets")}
        d = date.today()
        if d.isoformat() not in days:
            d -= timedelta(days=1)
        n = 0
        while d.isoformat() in days:
            n += 1
            d -= timedelta(days=1)
        return n

    def summary(self):
        days = [(date.today() - timedelta(days=i)) for i in range(6, -1, -1)]
        with closing(sqlite3.connect(DB_PATH)) as con:
            rows = con.execute(
                "SELECT day, SUM(CASE WHEN unit='reps' THEN value ELSE 0 END), "
                "SUM(kcal), COUNT(*) FROM sets WHERE day>=? GROUP BY day",
                (days[0].isoformat(),)).fetchall()
            pbs = con.execute("SELECT exercise, MAX(value), unit FROM sets "
                              "GROUP BY exercise ORDER BY exercise").fetchall()
            recent = con.execute(
                "SELECT ts, exercise, value, unit, kcal, form_warnings FROM sets "
                "ORDER BY id DESC LIMIT 10").fetchall()
            tot = con.execute(
                "SELECT COUNT(*), COALESCE(SUM(kcal),0), COALESCE(SUM(CASE WHEN "
                "unit='reps' THEN value END),0) FROM sets").fetchone()
        by_day = {r[0]: r for r in rows}
        week = []
        for d in days:
            r = by_day.get(d.isoformat())
            week.append(dict(day=d.isoformat(), label=d.strftime("%a"),
                             reps=int(r[1]) if r else 0,
                             kcal=round(r[2], 1) if r else 0.0,
                             sets=r[3] if r else 0))
        names = {e["key"]: e["name"] for e in EXERCISES}
        return dict(
            week=week, streak=self.streak(),
            pbs=[dict(name=names.get(p[0], p[0]), value=p[1], unit=p[2]) for p in pbs],
            recent=[dict(ts=r[0][5:16].replace("T", " "), name=names.get(r[1], r[1]),
                         value=r[2], unit=r[3], kcal=round(r[4], 1), form=r[5])
                    for r in recent],
            totals=dict(sets=tot[0], kcal=round(tot[1], 1), reps=int(tot[2])))


# =====================================================================
#  WEB DASHBOARD  (phone friendly, standard library only)
# =====================================================================
DASH_HTML = r"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Workout Dashboard</title><style>
*{box-sizing:border-box}body{margin:0;font-family:system-ui,Segoe UI,sans-serif;
background:#10131a;color:#eef2ff}header{padding:16px 18px;font-size:20px;font-weight:700;
background:#171c27;position:sticky;top:0}.wrap{padding:12px;max-width:760px;margin:auto}
.card{background:#1a2030;border-radius:16px;padding:16px;margin-bottom:12px}
.k{color:#8fa0c4;font-size:12px;text-transform:uppercase;letter-spacing:.06em}
.big{font-size:56px;font-weight:800;line-height:1.05}.row{display:flex;gap:12px;
flex-wrap:wrap}.row>div{flex:1;min-width:90px}.pill{display:inline-block;padding:4px 10px;
border-radius:99px;background:#2a3350;font-size:13px}.warn{color:#ffb454;min-height:22px;
font-weight:600}.bars{display:flex;align-items:flex-end;gap:8px;height:120px;margin-top:10px}
.bar{flex:1;background:#4f8cff;border-radius:6px 6px 0 0;min-height:3px;position:relative}
.bar span{position:absolute;top:-18px;left:0;right:0;text-align:center;font-size:11px;
color:#cfd8ff}.lbl{display:flex;gap:8px}.lbl div{flex:1;text-align:center;font-size:11px;
color:#8fa0c4;margin-top:4px}table{width:100%;border-collapse:collapse;font-size:13px}
td,th{padding:6px 4px;border-bottom:1px solid #26304a;text-align:left}button{background:#4f8cff;
border:0;color:#fff;padding:10px 14px;border-radius:10px;font-size:14px}img{width:100%;
border-radius:12px;margin-top:10px}</style></head><body>
<header>Workout Dashboard <span class="pill" id="conn">connecting</span></header>
<div class="wrap">
<div class="card"><div class="k" id="plan">Live</div>
<div id="ex" style="font-size:22px;font-weight:700">-</div>
<div class="big" id="reps">-</div><div id="sub" class="k"></div>
<div class="warn" id="warn"></div>
<div class="row"><div><div class="k">Phase</div><div id="phase">-</div></div>
<div><div class="k">Kcal</div><div id="kcal">0</div></div>
<div><div class="k">Time</div><div id="time">0:00</div></div></div>
<button id="vbtn" style="margin-top:10px">Watch live video</button>
<img id="vid" style="display:none"></div>
<div class="card"><div class="row"><div><div class="k">Streak</div>
<div class="big" style="font-size:36px" id="streak">0</div><div class="k">days</div></div>
<div><div class="k">Total reps</div><div class="big" style="font-size:36px" id="treps">0</div></div>
<div><div class="k">Total kcal</div><div class="big" style="font-size:36px" id="tkcal">0</div></div></div></div>
<div class="card"><div class="k">Reps - last 7 days</div><div class="bars" id="bars"></div>
<div class="lbl" id="lbls"></div></div>
<div class="card"><div class="k">Personal bests</div><table id="pbs"></table></div>
<div class="card"><div class="k">Recent sets</div><table id="recent"></table></div>
</div><script>
const $=id=>document.getElementById(id);
async function j(u){const r=await fetch(u,{cache:'no-store'});return r.json()}
function mmss(s){s=Math.max(0,Math.round(s));return Math.floor(s/60)+':'+String(s%60).padStart(2,'0')}
async function live(){try{const d=await j('/api/live');$('conn').textContent='online';
$('plan').textContent=d.plan||'Idle';$('ex').textContent=d.exercise||'No workout running';
$('reps').textContent=d.value===undefined?'-':d.value+(d.target?' / '+d.target:'');
$('sub').textContent=d.set?('Set '+d.set+' of '+d.sets+' ('+d.unit+')'):'';
$('warn').textContent=d.warning||'';$('phase').textContent=d.phase||'-';
$('kcal').textContent=(d.kcal||0).toFixed(1);$('time').textContent=mmss(d.elapsed||0);
}catch(e){$('conn').textContent='offline'}}
async function summ(){try{const d=await j('/api/summary');$('streak').textContent=d.streak;
$('treps').textContent=d.totals.reps;$('tkcal').textContent=d.totals.kcal;
const mx=Math.max(1,...d.week.map(x=>x.reps));$('bars').innerHTML=d.week.map(x=>
'<div class="bar" style="height:'+Math.max(3,x.reps/mx*100)+'%"><span>'+x.reps+'</span></div>').join('');
$('lbls').innerHTML=d.week.map(x=>'<div>'+x.label+'</div>').join('');
$('pbs').innerHTML=d.pbs.map(p=>'<tr><td>'+p.name+'</td><td>'+p.value+' '+p.unit+'</td></tr>').join('')||'<tr><td>No data yet</td></tr>';
$('recent').innerHTML='<tr><th>When</th><th>Exercise</th><th>Result</th><th>Kcal</th></tr>'+d.recent.map(r=>
'<tr><td>'+r.ts+'</td><td>'+r.name+'</td><td>'+r.value+' '+r.unit+'</td><td>'+r.kcal+'</td></tr>').join('');
}catch(e){}}
$('vbtn').onclick=()=>{const v=$('vid');if(v.style.display==='none'){v.src='/stream';v.style.display='block';
$('vbtn').textContent='Hide video'}else{v.src='';v.style.display='none';$('vbtn').textContent='Watch live video'}};
setInterval(live,1000);setInterval(summ,5000);live();summ();
</script></body></html>"""


class Dash:
    def __init__(self, history, features):
        self.history, self.f = history, features
        self.live = {}
        self.jpeg = None
        self.clients = 0
        self.server = None

    def start(self):
        if self.server is not None:
            return
        dash = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code, ctype, body):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = self.path.split("?")[0]
                if not dash.f["dashboard"]:
                    return self._send(503, "text/plain", b"Dashboard is switched off")
                if path == "/":
                    self._send(200, "text/html; charset=utf-8", DASH_HTML.encode())
                elif path == "/api/live":
                    self._send(200, "application/json", json.dumps(dash.live).encode())
                elif path == "/api/summary":
                    self._send(200, "application/json",
                               json.dumps(dash.history.summary()).encode())
                elif path == "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type",
                                     "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    dash.clients += 1
                    try:
                        last = None
                        while True:
                            jpg = dash.jpeg
                            if jpg is not None and jpg is not last:
                                self.wfile.write(
                                    b"--frame\r\nContent-Type: image/jpeg\r\n"
                                    b"Content-Length: " + str(len(jpg)).encode()
                                    + b"\r\n\r\n" + jpg + b"\r\n")
                                last = jpg
                            time.sleep(0.05)
                    except Exception:
                        pass
                    finally:
                        dash.clients -= 1
                else:
                    self._send(404, "text/plain", b"not found")

        try:
            self.server = ThreadingHTTPServer(("0.0.0.0", DASH_PORT), Handler)
            self.server.daemon_threads = True
            threading.Thread(target=self.server.serve_forever, daemon=True).start()
            print(f"Dashboard:  http://{local_ip()}:{DASH_PORT}   "
                  f"(open on your phone, same Wi-Fi)")
        except OSError as e:
            print("Dashboard could not start:", e)
            self.server = None


# =====================================================================
#  COUNTING LOGIC
# =====================================================================
class RepCounter:
    """
    Hysteresis state machine on the (median + EMA smoothed) joint angle.
    Everything is computed in "u" space (u = sign * angle) so the same code
    handles exercises whose rest position is a large angle (push-up) or a
    small angle (shoulder press).
        wait -> rest -> move -> (back at rest) -> rep counted / half rep
    """

    def __init__(self, ex, features, calib=None):
        self.ex, self.f = ex, features
        self.sgn = 1.0 if ex["rest"] == "high" else -1.0
        self.rest_u = self.sgn * ex["rest_th"]
        self.leave_u = self.sgn * ex["leave_th"]
        self.tgt_u = self.sgn * ex["target_th"]
        self.calibrating = bool(features["auto_calibration"] and calib is None)
        self.calibrated = False
        if features["auto_calibration"] and calib:
            self.apply_calib(calib["top"], calib["bottom"])
        self.cal_data = []
        self.reps = 0
        self.phase = "wait"
        self.buf = deque(maxlen=3)
        self.s = None
        self.rest_best, self.top, self.ext = -1e9, 0.0, 1e9
        self.t_leave = self.t_ext = 0.0
        self.reached = False

    @property
    def value(self):
        return self.reps

    def apply_calib(self, top, bottom):
        rng = top - bottom
        if rng < 25:
            return
        self.rest_u = bottom + 0.80 * rng
        self.leave_u = bottom + 0.65 * rng
        self.tgt_u = bottom + 0.25 * rng
        self.calibrated = True

    def thresholds(self):
        """[(raw angle, label, colour)] for the graph."""
        return [(self.sgn * self.rest_u, "rest", (120, 200, 120)),
                (self.sgn * self.tgt_u, "target", (120, 160, 255))]

    def update(self, ang, now):
        ev = []
        if ang is None:
            return ev
        self.buf.append(ang)
        med = float(np.median(self.buf))
        self.s = med if self.s is None else 0.5 * self.s + 0.5 * med
        u = self.sgn * self.s
        if self.phase == "wait":
            if u >= self.rest_u:
                self.phase, self.rest_best = "rest", u
            return ev
        if self.phase == "rest":
            self.rest_best = max(self.rest_best, u)
            if u <= self.leave_u:
                self.phase, self.t_leave, self.t_ext = "move", now, now
                self.ext, self.top = u, self.rest_best
            return ev
        # phase == "move"
        if u < self.ext:
            self.ext, self.t_ext = u, now
        if u <= self.tgt_u:
            self.reached = True
        if u >= self.rest_u:
            ev += self._finish_cycle(now)
            self.phase, self.rest_best, self.reached = "rest", u, False
        return ev

    def _finish_cycle(self, now):
        ev = []
        rng = self.top - self.ext
        if self.calibrating:
            ok = rng >= CALIB_MIN_RANGE
        elif self.f["half_rep_check"]:
            ok = self.reached
        else:
            ok = True
        if not ok:
            return [("half", self.ex["deeper"])]
        self.reps += 1
        down, up = self.t_ext - self.t_leave, now - self.t_ext
        ev.append(("rep", self.reps, down, up))
        if self.f["tempo_check"] and (down < MIN_PHASE_S or up < MIN_PHASE_S):
            ev.append(("tempo", "Too fast - slow down!"))
        if self.calibrating:
            self.cal_data.append((self.top, self.ext))
            if len(self.cal_data) >= CALIB_REPS:
                top = float(np.median([a for a, _ in self.cal_data]))
                bot = float(np.median([b for _, b in self.cal_data]))
                self.apply_calib(top, bot)
                self.calibrating = False
                ev.append(("calibrated", {"top": top, "bottom": bot}))
        return ev


class PlankTimer:
    def __init__(self, ex, features, calib=None):
        self.ex = ex
        self.hold, self.holding = 0.0, False
        self.last, self.s = None, None
        self.buf = deque(maxlen=3)
        self.next_mark = 10
        self.reps = 0
        self.phase = "hold"
        self.calibrating = False
        self.calibrated = False

    @property
    def value(self):
        return self.hold

    def thresholds(self):
        return [(self.ex["hold_min"], "straight", (120, 200, 120))]

    def update(self, ang, now):
        dt = 0.0 if self.last is None else min(now - self.last, 0.5)
        self.last = now
        if ang is None:
            self.holding = False
            return []
        self.buf.append(ang)
        med = float(np.median(self.buf))
        self.s = med if self.s is None else 0.5 * self.s + 0.5 * med
        self.holding = self.s >= self.ex["hold_min"]
        ev = []
        if self.holding:
            self.hold += dt
            if self.hold >= self.next_mark:
                ev.append(("milestone", self.next_mark))
                self.next_mark += 10
        return ev


# ---------------------------------------------------------------- form
def _vis(P, idx):
    return all(P[i, 3] >= MIN_VISIBILITY for i in idx)


def _body_line(P, sd):
    s, h, a = 11 + sd, 23 + sd, 27 + sd
    if not _vis(P, (s, h, a)):
        return None
    ps, ph, pa = P[s, :2], P[h, :2], P[a, :2]
    dx = pa[0] - ps[0]
    if abs(dx) < 1e-3:
        return None
    t = (ph[0] - ps[0]) / dx
    y_line = ps[1] + t * (pa[1] - ps[1])
    off = (ph[1] - y_line) / float(np.linalg.norm(pa - ps))
    if off > 0.07:
        return "Hips sagging - tighten your core"
    if off < -0.09:
        return "Hips too high - lower them"
    return None


def _squat(P, sd):
    if abs(P[11, 0] - P[12, 0]) > 0.10 and _vis(P, (25, 26, 27, 28)):  # front view
        kd, ad = abs(P[25, 0] - P[26, 0]), abs(P[27, 0] - P[28, 0])
        if ad > 0.06 and kd < 0.75 * ad:
            return "Knees caving in - push them out"
    s, h = 11 + sd, 23 + sd
    if _vis(P, (s, h)):
        dx, dy = abs(P[s, 0] - P[h, 0]), P[h, 1] - P[s, 1]
        if dy > 0 and math.degrees(math.atan2(dx, dy)) > 60:
            return "Chest up - leaning too far forward"
    return None


def _curl(P, sd):
    s, e, h = 11 + sd, 13 + sd, 23 + sd
    if _vis(P, (s, e)):
        dx, dy = abs(P[e, 0] - P[s, 0]), P[e, 1] - P[s, 1]
        if dy > 0.02 and math.degrees(math.atan2(dx, dy)) > 35:
            return "Keep your elbow still - no swinging"
    if _vis(P, (s, h)):
        dx, dy = abs(P[s, 0] - P[h, 0]), P[h, 1] - P[s, 1]
        if dy > 0 and math.degrees(math.atan2(dx, dy)) > 20:
            return "Do not lean back"
    return None


def _press(P, sd):
    if _vis(P, (15, 16)) and abs(P[15, 1] - P[16, 1]) > 0.10:
        return "Press both arms evenly"
    return None


def _situp(P, sd):
    h, k, a = 23 + sd, 25 + sd, 27 + sd
    if _vis(P, (h, k, a)) and angle3(P[h, :2], P[k, :2], P[a, :2]) > 150:
        return "Keep your knees bent"
    return None


FORM_CHECKS = {"pushup": _body_line, "plank": _body_line, "squat": _squat,
               "curl": _curl, "press": _press, "situp": _situp}


def check_form(key, P, sd):
    fn = FORM_CHECKS.get(key)
    return fn(P, sd) if fn else None


# =====================================================================
#  WORKOUT RUNNER  (sets, rest, routines, scoring, saving)
# =====================================================================
class Runner:
    def __init__(self, app, name, steps):
        self.app, self.name, self.steps = app, name, steps
        self.blocks = [(i, k) for i, s in enumerate(steps) for k in range(s["sets"])]
        self.bi = 0
        self.hist = deque(maxlen=600)
        self.warn_msg, self.warn_t, self.warn_counted, self.last_spoken = "", 0.0, 0.0, 0.0
        self.banner = ("", 0.0, GOLD)
        self.total_kcal, self.total_reps = 0.0, 0
        self.set_log, self.records = [], []
        self.start_t = time.time()
        self.ang, self.side = None, 0
        self.streak = 0
        self.session_id = app.history.start_session(name)
        self.last_set = None
        self.prepare_block()
        self.begin("ready", READY_FIRST)
        app.sound.say("Get ready. " + self.ex["name"], force=True)

    # ---- bookkeeping
    @property
    def phase_total(self):
        return len(self.blocks)

    def begin(self, phase, length=0):
        self.phase, self.t0, self.length, self.last_sec = phase, time.time(), length, None

    def prepare_block(self):
        si, k = self.blocks[self.bi]
        self.step = self.steps[si]
        self.ex = EXERCISES[self.step["ex"]]
        feat, calib = self.app.features, self.app.calib.get(self.ex["key"])
        cls = PlankTimer if self.ex["mode"] == "hold" else RepCounter
        self.counter = cls(self.ex, feat, calib)
        self.set_no, self.target = k + 1, self.step["target"]
        self.unit = "s" if self.ex["mode"] == "hold" else "reps"
        self.form_count = self.half = 0
        self.downs, self.ups = [], []
        self.set_t0 = None
        self.hist.clear()

    def next_ex(self):
        if self.bi + 1 < len(self.blocks):
            return EXERCISES[self.steps[self.blocks[self.bi + 1][0]]["ex"]]
        return None

    def warn(self, msg, now):
        if msg != self.warn_msg or now - self.warn_counted > 3.0:
            self.warn_counted = now
            self.form_count += 1
            self.app.sound.beep(300, 120)
            if now - self.last_spoken > 5.0:
                self.app.sound.say(msg)
                self.last_spoken = now
        self.warn_msg, self.warn_t = msg, now

    def set_banner(self, text, color=GOLD, secs=4.0):
        self.banner = (text, time.time() + secs, color)

    # ---- per-frame update
    def update(self, P, ang, side, now, new):
        self.ang, self.side = ang, side
        ph = self.phase
        if ph in ("ready", "rest"):
            rem = self.length - (time.time() - self.t0)
            sec = int(math.ceil(rem))
            if sec != self.last_sec and sec in (3, 2, 1):
                self.app.sound.beep(700, 100)
            self.last_sec = sec
            if rem <= 0:
                if ph == "ready":
                    self.set_t0 = time.time()
                    self.phase = "active"
                    self.app.sound.beep(1200, 250)
                    self.app.sound.say("Go", force=True)
                else:
                    self.prepare_block()
                    self.begin("ready", READY_NEXT)
                    self.app.sound.say("Next: " + self.ex["name"], force=True)
            return
        if ph != "active":
            return
        c = self.counter
        if new:
            for e in c.update(ang, now):
                self.handle(e, now)
            if self.app.features["form_feedback"] and P is not None and ang is not None:
                msg = check_form(self.ex["key"], P, side)
                if msg:
                    self.warn(msg, now)
            if ang is not None and c.s is not None:
                self.hist.append((now, c.s))
        if c.value >= self.target:
            self.finish_set(now)

    def handle(self, e, now):
        snd, kind = self.app.sound, e[0]
        if kind == "rep":
            n = e[1]
            self.downs.append(e[2])
            self.ups.append(e[3])
            snd.beep(900, 60)
            if n == self.target // 2 and self.target >= 6:
                snd.say("Halfway")
            elif n == self.target - 1 and self.target >= 4:
                snd.say("One more")
            else:
                snd.say(str(n))
        elif kind == "half":
            self.half += 1
            self.warn(e[1], now)
        elif kind == "tempo":
            self.warn(e[1], now)
        elif kind == "calibrated":
            self.app.calib[self.ex["key"]] = e[1]
            save_json(CALIB_PATH, self.app.calib)
            self.set_banner("CALIBRATED to your range of motion", GREEN, 3.0)
            snd.say("Calibrated")
        elif kind == "milestone":
            snd.beep(1000, 80)
            snd.say(str(e[1]) + " seconds")

    def finish_set(self, now, early=False):
        c, ex = self.counter, self.ex
        value = float(c.value)
        dur = max(0.1, time.time() - (self.set_t0 or time.time()))
        kcal = ex["met"] * self.app.settings["weight"] * dur / 3600.0
        if early and value <= 0:
            return self.advance(now, logged=False)
        rec = dict(key=ex["key"], name=ex["name"], set_no=self.set_no,
                   value=round(value, 1) if ex["mode"] == "hold" else int(value),
                   unit=self.unit, target=self.target, duration=round(dur, 1),
                   kcal=round(kcal, 2), form=self.form_count, half=self.half,
                   avg_down=round(float(np.mean(self.downs)), 2) if self.downs else 0.0,
                   avg_up=round(float(np.mean(self.ups)), 2) if self.ups else 0.0)
        self.total_kcal += kcal
        if ex["mode"] == "reps":
            self.total_reps += int(value)
        prev = self.app.history.best(ex["key"]) if self.app.features["history"] else None
        self.app.history.log_set(self.session_id, rec)
        if prev is not None and value > prev:
            rec["record"] = True
            self.records.append(f'{ex["name"]}: {rec["value"]} {self.unit}')
            self.set_banner("NEW RECORD!", GOLD, 5.0)
            self.app.sound.beep(800, 100)
            self.app.sound.beep(1000, 100)
            self.app.sound.beep(1300, 200)
            self.app.sound.say("New record!", force=True)
        self.set_log.append(rec)
        self.last_set = rec
        self.advance(now)

    def advance(self, now, logged=True):
        if self.bi + 1 >= len(self.blocks):
            return self.finish_all()
        rest = self.step["rest"]
        self.bi += 1
        self.begin("rest", rest)
        if logged:
            self.app.sound.beep(1000, 100)
            self.app.sound.say(f"Set done. Rest {rest} seconds", force=True)

    def finish_all(self, early=False):
        if self.phase == "done":
            return
        if self.phase == "active" and self.counter.value > 0 and early:
            self.finish_set(time.time(), early=True)
            if self.phase == "done":
                return
        self.phase = "done"
        self.streak = self.app.history.streak() if self.app.features["history"] else 0
        self.app.history.end_session(self.session_id, self.total_kcal)
        self.app.sound.beep(900, 100)
        self.app.sound.say("Workout complete", force=True)

    def skip(self):
        """SPACE: start now / skip rest."""
        if self.phase in ("ready", "rest"):
            self.t0 = time.time() - self.length

    def next_set(self):
        """N: finish this set early and go on."""
        if self.phase == "active":
            self.finish_set(time.time(), early=True)
        elif self.phase in ("ready", "rest"):
            self.skip()

    def recalibrate(self):
        if self.ex["mode"] == "hold" or self.counter.reps > 0:
            self.set_banner("Recalibrate before your first rep", ORANGE, 2.5)
            return
        self.app.calib.pop(self.ex["key"], None)
        save_json(CALIB_PATH, self.app.calib)
        self.counter = RepCounter(self.ex, self.app.features, None)
        self.set_banner("Recalibrating: do 3 slow full reps", CYAN, 3.0)

    def live(self):
        now = time.time()
        d = dict(plan=self.name, exercise=self.ex["name"], phase=self.phase,
                 set=self.set_no, sets=self.step["sets"], unit=self.unit,
                 target=self.target, kcal=round(self.total_kcal, 1),
                 elapsed=round(now - self.start_t),
                 warning=self.warn_msg if now - self.warn_t < 2.5 else "")
        v = self.counter.value
        d["value"] = round(v, 1) if self.unit == "s" else int(v)
        return d


# =====================================================================
#  THE APP  (screens, mouse, keys, main loop)
# =====================================================================
class App:
    def __init__(self, source, rotate):
        self.source = int(source) if str(source).isdigit() else source
        self.rot = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
                    270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(rotate)
        self.features = dict(FEATURES)
        saved = load_json(SETTINGS_PATH, {})
        self.settings = {k: int(saved.get(k, v)) for k, v in DEFAULT_SETTINGS.items()}
        self.calib = load_json(CALIB_PATH, {})
        self.sound = Sound(self.features)
        self.history = History(self.features)
        self.dash = Dash(self.history, self.features)
        if self.features["dashboard"]:
            self.dash.start()
        self.screen = "menu"
        self.runner = None
        self.regions, self.clicks = [], []
        self.mouse = (-1, -1)
        self.fullscreen = False
        self.stats = None
        self.last_frame, self.last_draw, self.last_live = None, 0.0, 0.0
        self.frame_no, self.last_ts = 0, 0

    # ---------- mouse / buttons
    def on_mouse(self, event, x, y, flags, param):
        self.mouse = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            for rect, action in reversed(self.regions):
                if rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]:
                    self.clicks.append(action)
                    break

    def hovered(self, rect):
        x, y = self.mouse
        return rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]

    def box(self, img, rect, action, fill=(55, 55, 55)):
        hov = self.hovered(rect)
        x1, y1, x2, y2 = rect
        cv2.rectangle(img, (x1, y1), (x2, y2), (85, 72, 40) if hov else fill, -1)
        cv2.rectangle(img, (x1, y1), (x2, y2),
                      (255, 200, 80) if hov else (110, 110, 110), 2)
        if action:
            self.regions.append((rect, action))

    def button(self, img, rect, label, action, scale=0.9):
        self.box(img, rect, action)
        cx, cy = (rect[0] + rect[2]) // 2, (rect[1] + rect[3]) // 2
        txt(img, label, (cx, cy), scale, WHITE, 2, center=True, vcenter=True,
            shadow=False)

    def toggle(self, img, rect, label, on, action):
        self.box(img, rect, action)
        x1, y1, x2, y2 = rect
        txt(img, label, (x1 + 14, (y1 + y2) // 2), 0.7, WHITE, 1, vcenter=True,
            shadow=False)
        pill = (x2 - 90, y1 + 8, x2 - 12, y2 - 8)
        cv2.rectangle(img, pill[:2], pill[2:], (0, 140, 0) if on else (70, 70, 70), -1)
        txt(img, "ON" if on else "OFF", ((pill[0] + pill[2]) // 2, (y1 + y2) // 2),
            0.6, WHITE, 2, center=True, vcenter=True, shadow=False)

    # ---------- actions
    def do(self, act):
        kind = act[0]
        if kind == "ex":
            self.start_single(act[1])
        elif kind == "routine":
            self.start_routine(act[1])
        elif kind == "goto":
            self.goto(act[1])
        elif kind == "toggle":
            key = act[1]
            self.features[key] = not self.features[key]
            if key == "dashboard" and self.features[key]:
                self.dash.start()
        elif kind == "step":
            key, lo, hi, st = act[1], act[2], act[3], act[4] * act[5]
            self.settings[key] = int(min(hi, max(lo, self.settings[key] + st)))
            save_json(SETTINGS_PATH, self.settings)
        elif kind == "quit":
            self.running = False

    def goto(self, screen):
        if screen == "stats":
            self.stats = self.history.summary()
        self.screen = screen

    def start_single(self, i):
        ex, s = EXERCISES[i], self.settings
        target = s["hold"] if ex["mode"] == "hold" else s["reps"]
        steps = [dict(ex=i, sets=s["sets"], target=target, rest=s["rest"])]
        self.runner = Runner(self, ex["name"], steps)
        self.screen = "session"

    def start_routine(self, i):
        r = ROUTINES[i]
        steps = [dict(ex=EX_INDEX[k], sets=n, target=t, rest=r["rest"])
                 for k, n, t in r["steps"]]
        self.runner = Runner(self, r["name"], steps)
        self.screen = "session"

    def end_session_to_menu(self):
        if self.runner and self.runner.phase != "done":
            self.runner.finish_all(early=True)
        self.runner = None
        self.screen = "menu"

    # ---------- screens
    def footer(self, img, text):
        ok = self.reader.connected
        cv2.circle(img, (60, H - 40), 9, GREEN if ok else RED, -1)
        txt(img, "Phone camera connected" if ok else
            "Waiting for camera... check PHONE_URL / Wi-Fi", (82, H - 33), 0.6,
            GREEN if ok else RED, 1, shadow=False)
        (tw, _), _ = cv2.getTextSize(text, FONT, 0.55, 1)
        txt(img, text, (W - tw - 40, H - 33), 0.55, GRAY, 1, shadow=False)

    def draw_menu(self):
        img = np.full((H, W, 3), (30, 30, 30), np.uint8)
        s = self.settings
        txt(img, "WORKOUT TRACKER", (50, 80), 1.8, WHITE, 4, shadow=False)
        txt(img, f"Single exercise: {s['sets']} sets x {s['reps']} reps "
                 f"(plank {s['hold']} s), rest {s['rest']} s   (change in Settings)",
            (50, 122), 0.62, GRAY, 1, shadow=False)
        for i, ex in enumerate(EXERCISES):
            x1, y1 = 50 + (i % 3) * 410, 150 + (i // 3) * 165
            rect = (x1, y1, x1 + 380, y1 + 145)
            self.box(img, rect, ("ex", i))
            txt(img, str(i + 1), (x1 + 18, y1 + 50), 1.3, GOLD, 3, shadow=False)
            txt(img, ex["name"], (x1 + 18, y1 + 95), 1.1, WHITE, 2, shadow=False)
            tip = ex["tip"]
            txt(img, tip[:38], (x1 + 18, y1 + 122), 0.52, GRAY, 1, shadow=False)
        by = 490
        self.button(img, (50, by, 430, by + 85), "ROUTINES (R)", ("goto", "routines"))
        self.button(img, (460, by, 840, by + 85), "STATS (S)", ("goto", "stats"))
        self.button(img, (870, by, 1250, by + 85), "SETTINGS (T)", ("goto", "settings"))
        self.footer(img, "F fullscreen   Q quit")
        return img

    def draw_routines(self):
        img = np.full((H, W, 3), (30, 30, 30), np.uint8)
        txt(img, "ROUTINES", (50, 70), 1.5, WHITE, 3, shadow=False)
        self.button(img, (1080, 30, 1250, 85), "BACK (Esc)", ("goto", "menu"), 0.7)
        w8 = self.settings["weight"]
        for i, r in enumerate(ROUTINES):
            y = 110 + i * 108
            rect = (50, y, 1230, y + 98)
            self.box(img, rect, ("routine", i))
            mins, kcal = estimate(r["steps"], r["rest"], w8)
            txt(img, f"{i + 1}. {r['name']}", (70, y + 38), 1.0, WHITE, 2, shadow=False)
            txt(img, r["desc"], (70, y + 66), 0.55, GRAY, 1, shadow=False)
            line = "  |  ".join(
                f"{EXERCISES[EX_INDEX[k]]['name'].split(' (')[0]} {n}x{t}"
                + ("s" if EXERCISES[EX_INDEX[k]]["mode"] == "hold" else "")
                for k, n, t in r["steps"])
            txt(img, line, (70, y + 89), 0.5, (200, 200, 120), 1, shadow=False)
            txt(img, f"~{mins:.0f} min", (1010, y + 42), 0.9, WHITE, 2, shadow=False)
            txt(img, f"~{kcal:.0f} kcal", (1010, y + 80), 0.9, GOLD, 2, shadow=False)
        txt(img, f"Calories are estimates from MET values at {w8} kg (set your weight in "
                 f"Settings).", (50, H - 22), 0.5, GRAY, 1, shadow=False)
        return img

    def draw_stats(self):
        img = np.full((H, W, 3), (30, 30, 30), np.uint8)
        txt(img, "STATS", (50, 70), 1.5, WHITE, 3, shadow=False)
        self.button(img, (1080, 30, 1250, 85), "BACK (Esc)", ("goto", "menu"), 0.7)
        d = self.stats or self.history.summary()
        # weekly bar chart (NumPy scaled)
        cx1, cy1, cx2, cy2 = 50, 140, 700, 560
        txt(img, "Reps - last 7 days", (cx1, cy1 - 12), 0.8, GRAY, 1, shadow=False)
        reps = np.array([w["reps"] for w in d["week"]], float)
        top = max(1.0, reps.max())
        heights = np.interp(reps, [0, top], [4, cy2 - cy1 - 50]).astype(int)
        bw = (cx2 - cx1) // 7
        for i, (w, hgt) in enumerate(zip(d["week"], heights)):
            x1 = cx1 + i * bw + 12
            cv2.rectangle(img, (x1, cy2 - hgt - 30), (x1 + bw - 24, cy2 - 30),
                          (255, 140, 60), -1)
            txt(img, str(w["reps"]), (x1 + (bw - 24) // 2, cy2 - hgt - 40), 0.6,
                WHITE, 1, center=True, shadow=False)
            txt(img, w["label"], (x1 + (bw - 24) // 2, cy2 - 8), 0.6, GRAY, 1,
                center=True, shadow=False)
        cv2.line(img, (cx1, cy2 - 30), (cx2, cy2 - 30), (110, 110, 110), 1)
        # numbers
        t = d["totals"]
        txt(img, f"Streak: {d['streak']} day(s)", (50, 610), 0.95, GOLD, 2, shadow=False)
        txt(img, f"Total: {t['sets']} sets, {t['reps']} reps, {t['kcal']} kcal",
            (50, 650), 0.75, WHITE, 1, shadow=False)
        txt(img, "Personal bests", (760, 160), 0.85, GRAY, 1, shadow=False)
        for i, p in enumerate(d["pbs"][:8]):
            val = int(p["value"]) if p["unit"] == "reps" else round(p["value"], 1)
            txt(img, f"{p['name']}", (760, 205 + i * 40), 0.75, WHITE, 1, shadow=False)
            txt(img, f"{val} {p['unit']}", (1080, 205 + i * 40), 0.75, GOLD, 2,
                shadow=False)
        if not d["pbs"]:
            txt(img, "No workouts saved yet.", (760, 205), 0.7, GRAY, 1, shadow=False)
        txt(img, f"Phone dashboard: http://{local_ip()}:{DASH_PORT}", (760, 640), 0.6,
            CYAN, 1, shadow=False)
        return img

    def draw_settings(self):
        img = np.full((H, W, 3), (30, 30, 30), np.uint8)
        txt(img, "SETTINGS", (50, 70), 1.5, WHITE, 3, shadow=False)
        self.button(img, (1080, 30, 1250, 85), "BACK (Esc)", ("goto", "menu"), 0.7)
        txt(img, "Features (click to switch ON / OFF)", (50, 112), 0.7, GRAY, 1,
            shadow=False)
        for i, (key, label) in enumerate(FEATURE_LABELS.items()):
            y = 128 + i * 47
            self.toggle(img, (50, y, 600, y + 42), label, self.features[key],
                        ("toggle", key))
        txt(img, "Workout numbers", (680, 112), 0.7, GRAY, 1, shadow=False)
        for i, (key, label, lo, hi, st) in enumerate(SETTING_STEPPERS):
            y = 135 + i * 80
            txt(img, label, (680, y + 28), 0.75, WHITE, 1, shadow=False)
            txt(img, str(self.settings[key]), (1000, y + 30), 1.0, GOLD, 2,
                center=True, shadow=False)
            self.button(img, (880, y, 940, y + 50), "-", ("step", key, lo, hi, st, -1), 1.0)
            self.button(img, (1060, y, 1120, y + 50), "+", ("step", key, lo, hi, st, 1), 1.0)
        txt(img, "Numbers are saved. Feature switches reset to the FEATURES",
            (680, 560), 0.55, GRAY, 1, shadow=False)
        txt(img, "dictionary in the code each time you start the program.",
            (680, 585), 0.55, GRAY, 1, shadow=False)
        return img

    def draw_summary(self):
        img = np.full((H, W, 3), (30, 30, 30), np.uint8)
        r = self.runner
        txt(img, "WORKOUT COMPLETE", (50, 90), 1.8, GOLD, 4, shadow=False)
        txt(img, r.name, (50, 135), 0.9, GRAY, 1, shadow=False)
        mins = (time.time() - r.start_t) / 60
        txt(img, f"Time {mins:.1f} min   Reps {r.total_reps}   "
                 f"Calories ~{r.total_kcal:.1f} kcal", (50, 190), 0.95, WHITE, 2,
            shadow=False)
        if self.features["history"]:
            txt(img, f"Streak: {r.streak} day(s)", (50, 235), 0.85, GREEN, 2, shadow=False)
        y = 285
        for rec in r.set_log[-10:]:
            star = "  NEW RECORD!" if rec.get("record") else ""
            txt(img, f"{rec['name']} set {rec['set_no']}: {rec['value']} {rec['unit']}"
                     f"  ({rec['duration']}s, form warnings {rec['form']}, "
                     f"half reps {rec['half']}){star}", (70, y), 0.6,
                GOLD if star else WHITE, 1, shadow=False)
            y += 34
        self.button(img, (50, H - 110, 380, H - 40), "BACK TO MENU", ("goto", "menu"), 0.8)
        return img

    # ---------- session overlays
    def draw_guide(self, img, ex, now, x, y, size, title="BODY GUIDE"):
        panel(img, x, y, x + size, y + size + 70, (20, 20, 20), 0.7)
        txt(img, title, (x + 10, y + 22), 0.55, (200, 200, 200), 1)
        pose = POSES[ex["key"]]
        ph = 0.5 - 0.5 * math.cos(2 * math.pi * now / 3.0)        # 0..1..0
        pts = pose["start"] + (pose["end"] - pose["start"]) * ph  # NumPy lerp
        inner = size - 30
        px = (pts * inner + np.array([x + 15, y + 30])).astype(int)
        floor_y = int(y + 30 + pose["floor"] * inner)
        cv2.line(img, (x + 10, floor_y), (x + size - 10, floor_y), (110, 110, 110), 2)
        for a, b in ((1, 4), (4, 5), (5, 6), (1, 2), (2, 3), (0, 1)):
            cv2.line(img, tuple(px[a]), tuple(px[b]), (255, 255, 255), 4, cv2.LINE_AA)
        cv2.circle(img, tuple(px[0]), int(inner * 0.05), (255, 255, 255), 2, cv2.LINE_AA)
        for i in (2, 4, 5):
            cv2.circle(img, tuple(px[i]), 5, (0, 200, 255), -1, cv2.LINE_AA)
        for i, c in enumerate(ex["cues"]):
            txt(img, c, (x + 10, y + size + 18 + i * 22), 0.46, (220, 220, 140), 1)

    def draw_graph(self, img, r, now, x1, y1, x2, y2):
        panel(img, x1, y1, x2, y2, (20, 20, 20), 0.7)
        txt(img, "JOINT ANGLE (deg) - last 8 s", (x1 + 10, y1 + 22), 0.5,
            (200, 200, 200), 1)
        gx1, gy1, gx2, gy2 = x1 + 10, y1 + 34, x2 - 10, y2 - 10
        gh, gw = gy2 - gy1, gx2 - gx1
        for a in (0, 90, 180):
            yy = int(gy2 - a / 180.0 * gh)
            cv2.line(img, (gx1, yy), (gx2, yy), (70, 70, 70), 1)
            txt(img, str(a), (gx1 + 2, yy - 3), 0.38, (120, 120, 120), 1, shadow=False)
        for val, label, col in r.counter.thresholds():
            yy = int(gy2 - np.clip(val, 0, 180) / 180.0 * gh)
            cv2.line(img, (gx1, yy), (gx2, yy), col, 1, cv2.LINE_AA)
            txt(img, label, (gx2 - 60, yy - 4), 0.4, col, 1, shadow=False)
        pts = np.array([(t, a) for t, a in r.hist if now - t <= GRAPH_WINDOW_S],
                       np.float64)
        if len(pts) >= 2:
            xs = gx2 - (now - pts[:, 0]) / GRAPH_WINDOW_S * gw
            ys = gy2 - np.clip(pts[:, 1], 0, 180) / 180.0 * gh
            poly = np.stack([xs, ys], 1).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [poly], False, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(img, tuple(poly[-1, 0]), 5, (0, 255, 255), -1, cv2.LINE_AA)

    def draw_session(self, canvas, now):
        r, f = self.runner, self.features
        ex, c = r.ex, r.counter
        # --- top bar
        panel(canvas, 0, 0, W, 140, (0, 0, 0), 0.6)
        txt(canvas, ex["name"], (24, 42), 1.0, GOLD, 2)
        if ex["mode"] == "hold":
            txt(canvas, f"HOLD {c.hold:4.1f} / {r.target} s", (24, 112), 1.6, WHITE, 4)
        else:
            txt(canvas, f"REPS {c.reps} / {r.target}", (24, 112), 1.6, WHITE, 4)
        step_txt = f"SET {r.set_no}/{r.step['sets']}"
        txt(canvas, step_txt, (520, 42), 0.9, WHITE, 2)
        txt(canvas, f"{r.name}  -  set {r.bi + 1} of {r.phase_total} overall",
            (520, 74), 0.55, GRAY, 1)
        if r.ang is None:
            status, col = "NO BODY DETECTED", ORANGE
        elif ex["mode"] == "hold":
            status, col = ("GOOD - body straight", GREEN) if c.holding else \
                          ("BODY NOT STRAIGHT", RED)
        elif c.phase == "wait":
            status, col = "Get to the START position", ORANGE
        else:
            status, col = ("READY" if c.phase == "rest" else "MOVING"), GREEN
        txt(canvas, status, (520, 112), 0.9, col, 2)
        txt(canvas, f"{r.total_kcal:5.1f} kcal", (W - 230, 42), 0.8, WHITE, 2)
        txt(canvas, f"{(now - r.start_t) / 60:4.1f} min", (W - 230, 80), 0.7, GRAY, 1)
        if r.ang is not None:
            txt(canvas, f"angle {r.ang:5.1f}", (W - 230, 118), 0.65, GRAY, 1)
        # --- banners
        y = 170
        if now - r.warn_t < 2.2 and r.warn_msg:
            panel(canvas, W // 2 - 360, y - 34, W // 2 + 360, y + 14, (0, 0, 120), 0.75)
            txt(canvas, r.warn_msg, (W // 2, y), 1.0, (120, 200, 255), 2, center=True)
            y += 62
        if getattr(c, "calibrating", False) and r.phase == "active":
            txt(canvas, f"CALIBRATING {len(c.cal_data)}/{CALIB_REPS}: do slow, full reps",
                (W // 2, y), 0.8, CYAN, 2, center=True)
            y += 50
        if now < r.banner[1]:
            txt(canvas, r.banner[0], (W // 2, y + 20), 1.6, r.banner[2], 4, center=True)
        # --- picture in picture
        show_guide = f["pose_guide"] or r.phase in ("ready", "rest")
        if f["angle_graph"] and r.phase == "active":
            self.draw_graph(canvas, r, now, 20, H - 255, 470, H - 45)
        if show_guide:
            g_ex = r.next_ex() if r.phase == "rest" and r.next_ex() else ex
            self.draw_guide(canvas, g_ex, now, W - 300, H - 385, 280)
        # --- ready / rest overlays
        if r.phase in ("ready", "rest"):
            rem = max(0.0, r.length - (time.time() - r.t0))
            panel(canvas, W // 2 - 330, 230, W // 2 + 330, 550, (0, 0, 0), 0.7)
            if r.phase == "ready":
                txt(canvas, f"GET READY: {ex['name']}", (W // 2, 280), 1.0, GOLD, 2,
                    center=True)
                txt(canvas, ex["tip"][:60], (W // 2, 318), 0.6, GRAY, 1, center=True)
                txt(canvas, "SPACE = start now", (W // 2, 525), 0.6, GRAY, 1, center=True)
            else:
                nx = r.next_ex() or ex
                txt(canvas, "REST", (W // 2, 280), 1.2, GREEN, 3, center=True)
                ls = r.last_set
                if ls:
                    txt(canvas, f"Last set: {ls['value']} {ls['unit']}, "
                                f"{ls['kcal']:.1f} kcal, warnings {ls['form']}",
                        (W // 2, 318), 0.6, WHITE, 1, center=True)
                txt(canvas, f"Next: {nx['name']}", (W // 2, 495), 0.8, GOLD, 2, center=True)
                txt(canvas, "SPACE = skip rest", (W // 2, 525), 0.55, GRAY, 1, center=True)
            txt(canvas, str(int(math.ceil(rem))), (W // 2, 400), 3.2, WHITE, 6,
                center=True, vcenter=True)
        # --- bottom hints
        panel(canvas, 0, H - 34, W, H, (0, 0, 0), 0.65)
        txt(canvas, "SPACE skip  N next set  E end  G graph  B guide  X mirror  "
                    "V sound  K recalibrate  M menu", (20, H - 12), 0.5, GRAY, 1,
            shadow=False)
        return canvas

    # ---------- session frame processing
    def session_step(self, now):
        r = self.runner
        frame = self.reader.read()
        new = frame is not None
        P = None
        ang, side = None, 0
        if new:
            if self.rot is not None:
                frame = cv2.rotate(frame, self.rot)
            if self.features["mirror"]:
                frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ts = max(self.last_ts + 1, int((time.time() - self.t_start) * 1000))
            self.last_ts = ts
            res = self.landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
            if res.pose_landmarks:
                Pn = np.array([[l.x, l.y, l.z, l.visibility]
                               for l in res.pose_landmarks[0]], np.float32)
                P = Pn.copy()
                P[:, 0] *= w / h            # aspect-correct so angles are true
                ang, side = side_angle(P, r.ex["joints"])
                if self.features["skeleton"]:
                    draw_skeleton(frame, Pn, r.ex["joints"][side] if ang is not None
                                  else None, ang)
            self.last_frame = frame
        r.update(P, ang, side, now, new)
        if r.phase == "done":
            return None
        if new or now - self.last_draw > 0.1:
            self.last_draw = now
            if self.last_frame is not None:
                canvas = letterbox(self.last_frame)
            else:
                canvas = np.zeros((H, W, 3), np.uint8)
                txt(canvas, "Waiting for camera...", (W // 2, H // 2), 1.0, ORANGE, 2,
                    center=True)
            return self.draw_session(canvas, now)
        return None

    # ---------- keys
    def on_key(self, key):
        if key == 255 or key == -1:
            return
        if key == ord("q"):
            self.running = False
            return
        if key == ord("f"):
            self.fullscreen = not self.fullscreen
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if self.fullscreen
                                  else cv2.WINDOW_NORMAL)
            if not self.fullscreen:
                cv2.resizeWindow(WINDOW, W, H)
            return
        s = self.screen
        if s == "menu":
            if ord("1") <= key <= ord("0") + len(EXERCISES):
                self.start_single(key - ord("1"))
            elif key == ord("r"):
                self.goto("routines")
            elif key == ord("s"):
                self.goto("stats")
            elif key == ord("t"):
                self.goto("settings")
        elif s == "routines":
            if ord("1") <= key <= ord("0") + len(ROUTINES):
                self.start_routine(key - ord("1"))
            elif key == 27:
                self.goto("menu")
        elif s in ("stats", "settings"):
            if key == 27:
                self.goto("menu")
        elif s == "summary":
            self.runner = None
            self.screen = "menu"
        elif s == "session":
            r = self.runner
            if key == ord(" "):
                r.skip()
            elif key == ord("n"):
                r.next_set()
            elif key == ord("e"):
                r.finish_all(early=True)
            elif key in (ord("m"), 27):
                self.end_session_to_menu()
            elif key == ord("g"):
                self.features["angle_graph"] = not self.features["angle_graph"]
            elif key == ord("b"):
                self.features["pose_guide"] = not self.features["pose_guide"]
            elif key == ord("x"):
                self.features["mirror"] = not self.features["mirror"]
            elif key == ord("v"):
                on = not (self.features["sound"] or self.features["voice"])
                self.features["sound"] = self.features["voice"] = on
            elif key == ord("k"):
                r.recalibrate()

    # ---------- main loop
    def run(self):
        ensure_model()
        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO, num_poses=1,
            min_pose_detection_confidence=0.5, min_tracking_confidence=0.5)
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, W, H)
        cv2.setMouseCallback(WINDOW, self.on_mouse)
        self.reader = LatestFrameReader(self.source)
        self.t_start = time.time()
        self.running = True
        with vision.PoseLandmarker.create_from_options(options) as lmk:
            self.landmarker = lmk
            while self.running:
                now = time.time()
                canvas, delay = None, 30
                if self.screen == "session":
                    canvas, delay = self.session_step(now), 1
                    if self.runner.phase == "done":
                        self.screen = "summary"
                        canvas, delay = None, 1
                else:
                    self.reader.read()  # discard frames outside a workout
                    self.regions = []
                    canvas = {"menu": self.draw_menu, "routines": self.draw_routines,
                              "stats": self.draw_stats, "settings": self.draw_settings,
                              "summary": self.draw_summary}[self.screen]()
                if canvas is not None:
                    self.publish(canvas, now)
                    cv2.imshow(WINDOW, canvas)
                key = cv2.waitKey(delay) & 0xFF
                self.on_key(key)
                while self.clicks:
                    self.do(self.clicks.pop(0))
        if self.runner and self.runner.phase != "done":
            self.runner.finish_all(early=True)
        self.reader.stop()
        cv2.destroyAllWindows()

    def publish(self, canvas, now):
        """Send live data / video to the phone dashboard."""
        if not (self.features["dashboard"] and self.dash.server):
            return
        if now - self.last_live > 0.3:
            self.last_live = now
            self.dash.live = (self.runner.live() if self.runner and
                              self.screen == "session" else {})
        self.frame_no += 1
        if self.dash.clients > 0 and self.frame_no % 3 == 0:
            small = cv2.resize(canvas, (640, 360))
            ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 60])
            if ok:
                self.dash.jpeg = buf.tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url", nargs="?", default=PHONE_URL,
                    help="IP Webcam address, or 0 for the PC webcam")
    ap.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270])
    args = ap.parse_args()
    App(args.url, args.rotate).run()


if __name__ == "__main__":
    main()
