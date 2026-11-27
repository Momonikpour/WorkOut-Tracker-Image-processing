<div align="center">

# 🏋️ AI Workout Tracker

### Your phone is the camera. Your PC is the personal trainer.

Real-time exercise counting, form feedback and workout history, built on **OpenCV**, **NumPy** and **MediaPipe** pose estimation.

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-computer%20vision-5C3EE8?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-math-013243?logo=numpy&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-pose%20landmarker-00A67E)
![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey)

</div>

---

## ✨ What is this?

Point any phone at yourself, start **IP Webcam**, and this program turns the live video into a smart workout coach. It tracks your body, counts your reps, tells you when your form is off, times your rests, saves every set, and shows your progress on your phone.

No wearables. No cloud. No subscription. Everything runs on your own computer.

<div align="center">

| Menu | Routines | Settings |
|:---:|:---:|:---:|
| <img src="docs/menu.png" width="300"> | <img src="docs/routines.png" width="300"> | <img src="docs/settings.png" width="300"> |

</div>

> 💡 *Add your own screenshots of a live workout to `docs/` and link them here.*

---

## 🚀 Features

| | Feature | What it does |
|---|---|---|
| 🔢 | **Rep counting** | Counts push-ups, squats, curls, shoulder presses and sit-ups, and times planks |
| 🧍 | **Form feedback** | Warns about sagging hips, caving knees, swinging elbows, uneven presses and more |
| ✂️ | **Half-rep detection** | Shows "Go lower!" and does not count reps that are not deep enough |
| 🎯 | **Auto-calibration** | Your first 3 reps measure *your* range of motion, so no manual tuning |
| ⏱️ | **Tempo check** | Times the down and up phase of every rep and warns if you rush |
| 🔁 | **Sets and rest timer** | Pick sets and reps, get a countdown, rest automatically, move on |
| 🔊 | **Voice and beeps** | Hear counts, milestones and warnings without looking at the screen |
| 📋 | **Routines** | Ready-made workouts with estimated time and calories |
| 💾 | **History** | Every set saved to SQLite and CSV, with personal bests and streaks |
| 📱 | **Phone dashboard** | Live stats and weekly progress in your phone browser, even a live video feed |
| 📈 | **Angle graph** | Picture-in-picture graph of your joint angle over time |
| 🧑‍🏫 | **Body guide** | Animated stick figure showing how the exercise should look |
| 🎛️ | **Switchable** | Turn any feature on or off in the code or in the interface |

---

## 🧠 How it works

```mermaid
flowchart LR
    A[📱 Phone<br/>IP Webcam] -->|MJPEG over Wi-Fi| B[LatestFrameReader<br/>background thread]
    B --> C[OpenCV<br/>rotate / flip / convert]
    C --> D[MediaPipe<br/>PoseLandmarker<br/>33 landmarks]
    D --> E[NumPy<br/>joint angles<br/>form geometry]
    E --> F[RepCounter<br/>state machine]
    F --> G[Runner<br/>sets, rest, routines]
    G --> H[🖥️ OpenCV UI<br/>HUD, graph, guide]
    G --> I[(SQLite + CSV)]
    G --> J[🔊 Beeps / Voice]
    I --> K[📱 Web dashboard]
    H -.->|MJPEG| K
```

### 1. Joint angle (NumPy)

For three landmarks A, B, C (for example shoulder, elbow, wrist), the angle at B is:

```
θ = arccos( (BA · BC) / (|BA| · |BC|) )
```

Landmark coordinates are converted to height-normalized units first, so angles stay correct on any camera aspect ratio. The program uses whichever body side (left or right) is more visible.

### 2. Smoothing

Raw angles are noisy, so each value goes through a **3-sample median filter** followed by an **exponential moving average**.

### 3. Rep state machine

```
 wait ──(reach start position)──▶ rest ──(angle leaves rest zone)──▶ move
                                    ▲                                  │
                                    └──── rep counted / half rep ◀─────┘
```

- A rep counts only after the angle **reached the target** and returned to the start position.
- The same code handles exercises that *start* at a large angle (push-up) or a small one (shoulder press), by working in a sign-flipped space.
- Starting in the bottom position never gives a free rep.

### 4. Auto-calibration

During the first 3 reps the program records your top and bottom angles. It takes the medians and rebuilds the thresholds:

```
range  = top - bottom
rest   = bottom + 0.80 · range
leave  = bottom + 0.65 · range
target = bottom + 0.25 · range
```

The result is saved in `calibration.json`.

### 5. Form checks

Examples of the geometry used:

- **Hip sag (push-up, plank):** the hip's vertical offset from the shoulder-to-ankle line, divided by body length.
- **Knee cave (squat, front view):** distance between knees compared with distance between ankles.
- **Elbow swing (curl):** angle of the upper arm from vertical.

---

## 📦 Installation

**Requirements:** Python 3.9 or newer (works on 3.14), a phone with the **IP Webcam** app (Android), and both devices on the same Wi-Fi.

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

The pose model (about 9 MB) downloads automatically on the first run.

> **Note:** this project uses the MediaPipe **Tasks API** (`PoseLandmarker`), so it works with current MediaPipe versions that no longer include `mp.solutions`.

---

## 🎬 Quick start

1. **Phone:** open IP Webcam, scroll down and tap **Start server**. Note the address, for example `http://192.168.1.23:8080`.
2. **Computer:** check it in a browser first. If you see the IP Webcam page, the connection works.
3. **Run:**

```bash
python workout_tracker.py http://192.168.1.23:8080/video
```

Or set `PHONE_URL` at the top of `workout_tracker.py` and just run `python workout_tracker.py`.

| Option | Meaning |
|---|---|
| `python workout_tracker.py 0` | Use the PC webcam instead of a phone (good for testing) |
| `--rotate 90` | Rotate the picture if the body appears sideways (also 180 and 270) |

### 📐 Camera placement

| Exercise | Joint measured | Best view |
|---|---|---|
| Push-ups | shoulder, elbow, wrist | **Side**, phone on the floor |
| Squats | hip, knee, ankle | **Side** (or front for the knee check) |
| Bicep curls | shoulder, elbow, wrist | Side or front |
| Shoulder press | shoulder, elbow, wrist | **Front** |
| Sit-ups | shoulder, hip, knee | **Side** |
| Plank | shoulder, hip, ankle | **Side** |

Keep your whole body in frame, use good lighting, and avoid very baggy sleeves.

---

## 📋 Routines

| Routine | Exercises | About |
|---|---|---|
| **Quick Starter** | Squats 2x10, Push-ups 2x8, Plank 1x30s | 4 min, 16 kcal |
| **Upper Body** | Push-ups 3x10, Curls 3x12, Press 3x10 | 10 min, 30 kcal |
| **Leg Day** | Squats 4x15, Plank 2x30s | 8 min, 25 kcal |
| **Core Crusher** | Sit-ups 3x15, Plank 2x45s | 6 min, 17 kcal |
| **Full Body Burn** | Push-ups 3x10, Squats 3x15, Sit-ups 3x12, Plank 2x45s | 14 min, 44 kcal |

*Estimates at 70 kg, using MET values and active time only. Set your own weight in Settings. Calories are approximate.*

---

## 🎮 Controls

| Screen | Keys |
|---|---|
| **Menu** | `1`-`6` exercise, `R` routines, `S` stats, `T` settings, `F` fullscreen, `Q` quit |
| **Workout** | `SPACE` skip rest or start, `N` next set, `E` end and summary, `M` menu |
| | `G` graph, `B` body guide, `X` mirror, `V` sound on/off, `K` recalibrate |
| **Anywhere** | `Esc` back, `F` fullscreen, `Q` quit, plus mouse clicks on every button |

---

## ⚙️ Configuration

### Switch features on or off

**In the code:** edit the `FEATURES` dictionary near the top of `workout_tracker.py`.

```python
FEATURES = {
    "form_feedback":    True,
    "half_rep_check":   True,
    "auto_calibration": True,
    "tempo_check":      True,
    "sound":            True,
    "voice":            True,
    "history":          True,
    "dashboard":        True,
    "angle_graph":      True,
    "pose_guide":       True,
    "skeleton":         True,
    "mirror":           False,
}
```

**In the interface:** open **Settings** and click a feature to toggle it. Sets, reps, plank time, rest time and body weight are also set there and saved to `settings.json`.

### Tune an exercise

Every exercise is a dictionary in the `EXERCISES` list. The angle thresholds are in degrees:

```python
dict(key="pushup", name="Push-ups", mode="reps", rest="high",
     rest_th=155,    # back at the start position
     leave_th=140,   # started moving
     target_th=100,  # deep enough to count
     ...)
```

Auto-calibration replaces these values with your own after 3 reps.

---

## 📱 Phone dashboard

When the program starts, it prints an address like:

```
Dashboard:  http://192.168.1.50:8000   (open on your phone, same Wi-Fi)
```

Open it on your phone to see:

- live exercise, reps, set, warnings, calories and time
- streak, total reps and total calories
- a 7-day reps chart
- personal bests and recent sets
- a **Watch live video** button for the annotated stream

The server uses only the Python standard library. On Windows, allow Python through the firewall on private networks when asked.

| Endpoint | Returns |
|---|---|
| `/` | The dashboard page |
| `/api/live` | Current workout state (JSON) |
| `/api/summary` | History, bests and weekly totals (JSON) |
| `/stream` | Live MJPEG video |

---

## 💾 Your data

| File | Contents |
|---|---|
| `workout_history.db` | SQLite database with `sessions` and `sets` tables |
| `workout_history.csv` | The same sets as a spreadsheet-friendly file |
| `calibration.json` | Your personal range of motion per exercise |
| `settings.json` | Sets, reps, rest, hold time and weight |

Each saved set stores the date, exercise, reps or seconds, duration, calories, form warnings, half reps and average down and up tempo. Everything stays on your computer.

---

## 🗂️ Project structure

```
.
├── workout_tracker.py   # the whole application
├── requirements.txt
├── docs/                # screenshots for this README
└── README.md
```

Main parts of `workout_tracker.py`:

| Part | Role |
|---|---|
| `EXERCISES`, `POSES`, `ROUTINES` | Exercise definitions, stick-figure poses, routines |
| `RepCounter`, `PlankTimer` | Counting logic, calibration, tempo |
| `check_form` | Per-exercise form rules |
| `Runner` | Sets, rest, routines, records, saving |
| `History` | SQLite and CSV storage, streaks, weekly summary |
| `Dash` | Phone web dashboard |
| `Sound` | Beeps and voice on a background thread |
| `App` | Screens, mouse, keyboard, main loop |

---

## 🛠️ Troubleshooting

| Problem | Fix |
|---|---|
| `Connection to tcp://... failed` | The PC cannot reach the phone. Check that IP Webcam shows **Start server**, that the IP is current, and that both devices are on the same Wi-Fi. Test the address in a browser first. |
| `the following arguments are required: url` | Pass the stream address, or set `PHONE_URL` in the code. |
| `module 'mediapipe' has no attribute 'solutions'` | You are using an old version of this script. This version uses the Tasks API and works without it. |
| Skeleton is sideways | Run with `--rotate 90` (or 270). |
| "NO BODY DETECTED" | Show your full body, improve the lighting, or move the phone further away. |
| Reps missed or double counted | Press `K` to recalibrate, or adjust the thresholds in `EXERCISES`. |
| No spoken voice | Run `pip install pyttsx3`. Beeps work without it. |
| Dashboard does not open on the phone | Allow Python through the Windows firewall, and check both devices share the same network. |

---

## 🎓 OpenCV and NumPy in this project

**NumPy**
- joint angles with `np.arccos`, `np.dot` and `np.linalg.norm`
- median filtering of the angle signal
- hip-line and knee geometry for form checks
- linear interpolation for the stick-figure animation
- scaling of bar charts and the angle graph
- vectorized landmark arrays of shape `(33, 4)`

**OpenCV**
- frame capture from a network stream
- rotation, flipping and BGR to RGB conversion
- letterbox resizing
- skeleton, chart and HUD drawing
- alpha-blended overlays with `cv2.addWeighted`
- `cv2.polylines` for the live angle graph
- MJPEG encoding with `cv2.imencode` for the phone stream
- the window, mouse and keyboard interface

---

## 🗺️ Roadmap

- [ ] Auto-detect the exercise from the pose
- [ ] Rep-by-rep video replay
- [ ] More exercises (lunges, pull-ups, jumping jacks)
- [ ] Custom routine builder in the interface
- [ ] Export progress charts as images
- [ ] Multi-person support

---

## 🙏 Acknowledgments

- [MediaPipe](https://developers.google.com/mediapipe) for pose estimation
- [OpenCV](https://opencv.org/) and [NumPy](https://numpy.org/)
- **IP Webcam** for turning a phone into a network camera

---

## 📄 License

Add a `LICENSE` file of your choice (MIT is a common default for projects like this).

<div align="center">

Made with 💪 for an image processing project

</div>
