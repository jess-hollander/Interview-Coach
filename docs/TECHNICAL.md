# Interview Coach: Technical Documentation

This guide explains how Interview Coach is built and how each part of the code works. It's written for developers who want to understand, debug, or extend the project. To install and use the app, see the main [README](../README.md). To make changes, see [Modifying and Extending Interview Coach](EXTENDING.md).

## Contents

1. [Architecture](#architecture)
2. [Project Structure](#project-structure)
3. [Backend API](#backend-api)
4. [The Four Analysis Components](#the-four-analysis-components)
5. [Configuration Reference](#configuration-reference)
6. [Data and Model Files](#data-and-model-files)

---

## Architecture

Interview Coach has two parts that run at the same time:

- A **Python backend** built with Flask, running on port `6767`. It opens your camera and microphone, runs the analysis models, and serves the results.
- A **React frontend** running on port `3000`. This is the web page you interact with. It asks the backend for new data several times per second.

```mermaid
flowchart LR
    subgraph Browser["Frontend (React, localhost:3000)"]
        UI[Start / Stop buttons]
        VID[Video panel]
        ST[Live stats panel]
        TR[Transcript panel]
        FS[Final score page]
    end

    subgraph Backend["Backend (Flask, localhost:6767)"]
        CAM[Camera capture] --> PROC[Frame processing loop]
        PROC --> EMO[Emotion CNN<br/>nervousness]
        PROC --> EYE[Eye tracker<br/>MediaPipe + HMM]
        MIC[Microphone] --> SPEECH[Speech worker<br/>AssemblyAI + Whisper]
        SPEECH --> PROC
        EMO --> RL[Q-learning agent<br/>decides when to interrupt]
        EYE --> RL
        SPEECH --> RL
    end

    UI -- "POST /start, /stop" --> Backend
    CAM -- "GET /video (MJPEG)" --> VID
    PROC -- "GET /stats (every 0.5s)" --> ST
    RL -- "GET /interruption (every 0.5s)" --> VID
    SPEECH -- "GET /transcript (every 1s)" --> TR
    ST --> FS
```

**What happens during one session:**

1. The user clicks **start interview**. The frontend sends `POST /start`. The backend finds a working camera, loads the saved reinforcement learning table, and starts two background threads: one for video analysis and one for speech.
2. **Video thread:** up to 20 times per second, the backend takes the newest camera frame and:
   - finds the user's face and runs the emotion classifier, which produces a *nervousness score*;
   - runs the eye tracker, which produces an *eye contact score*;
   - reads the newest speech numbers (WPM, filler rate, silence length);
   - asks the reinforcement learning agent whether it should show a coaching alert now.
3. **Speech thread:** the backend records the microphone in **3-second chunks**. It sends each chunk to AssemblyAI, a cloud service, for an accurate transcript. At the same time, it runs Whisper locally to catch filler words, which AssemblyAI tends to clean out of transcripts. Both results are combined and saved to `backend/models/speech/transcript.txt`.
4. The frontend checks `/stats`, `/interruption`, and `/transcript` on a timer and updates the screen.
5. The user clicks **end & get score**. The frontend sends `POST /stop`. The backend releases the camera, stops the microphone, and saves what the reinforcement learning agent learned during the session. The frontend then shows the results page.

---

## Project Structure

```
Interview-Coach/
├── .env.example                  # Template for your AssemblyAI API key
├── requirements.txt              # Python dependencies
├── docs/
│   ├── TECHNICAL.md              # This file
│   ├── EXTENDING.md              # How to modify and extend the project
│   └── images/                   # Screenshots used in the README
├── backend/
│   ├── api.py                    # Flask server: routes, frame processing loop, issue detection, RL loop
│   ├── Q_table_10000_0.999.pickle# Saved Q-learning table (updated after every session)
│   └── models/
│       ├── emotion/
│       │   ├── classifier.py     # ConvNet architecture (PyTorch) + class labels
│       │   └── train.py          # Script to train the emotion CNN
│       ├── eye_tracking/
│       │   └── tracker.py        # EyeTracker (MediaPipe Face Mesh) + HMM smoother
│       ├── rl/
│       │   └── q_learning.py     # State hashing, reward function, epsilon-greedy, Q-update
│       └── speech/
│           ├── detection.py      # ACTIVE speech pipeline: mic capture, AssemblyAI + Whisper, WPM/filler stats
│           ├── assemblyai.py     # LEGACY: earlier real-time streaming attempt (not used)
│           └── transcript.txt    # Transcript of the most recent session (overwritten each run)
├── frontend/
│   ├── package.json
│   ├── public/index.html
│   └── src/
│       ├── App.js                # Main component: start/stop, timer, transcript polling, page switching
│       └── components/
│           ├── Webcam.js         # Video stream, polls /stats and /interruption, shows alert overlay
│           ├── Stats.js          # Live stats panel with color thresholds
│           ├── Transcript.js     # Auto-scrolling transcript panel
│           ├── FinalScore.js     # Results page: score math, grade, tips
│           └── InterruptionAlert.js  # LEGACY: standalone alert component (replaced by Webcam overlay)
├── weights/
│   ├── emotion_cnn.pt            # Trained emotion CNN weights (loaded at startup)
│   └── labels.json               # Class label order used by the model
├── data/
│   ├── train/<emotion>/*.png     # 28,709 48×48 grayscale face images, 7 classes
│   └── test/<emotion>/*.png      # 7,178 test images
└── scripts/                      # LEGACY: early command-line prototypes (see note below)
    ├── run_interviewer.py
    └── test_video.py
```

> **Note on `scripts/`:** These were the first command-line versions of the app, written before the Flask/React version. They import modules that have since been renamed or removed (`speech_to_text.speechDetection`, `models.eye_tracking.tracker_alt`), so **they will not run as-is**. Use `backend/api.py` instead.

---

## Backend API

All endpoints are served by `backend/api.py` on `http://localhost:6767`. CORS is enabled so the React app can call them.

| Method | Endpoint | Purpose | Response |
|---|---|---|---|
| `POST` | `/start` | Opens the camera, resets session state, loads the Q-table, and starts the processing and speech threads. | `{"status": "started", "camera_index": 0, "eye_tracker": true, "model_loaded": true}`. Returns **500** with an `error` message if no camera is found. |
| `POST` | `/stop` | Releases the camera, saves the Q-table, and stops the speech thread. | `{"status": "stopped"}` |
| `GET` | `/video` | Live MJPEG video stream (used directly as an `<img src>`). | `multipart/x-mixed-replace` stream. Returns **400** if not running. |
| `GET` | `/stats` | The newest analysis values. | `{"emotion", "confidence", "eyeContact", "wpm", "nervousness", "fillerWords", "silence"}` |
| `GET` | `/interruption` | The current coaching alert, if any. | `{"active": bool, "type": "eye_contact" \| …, "message": str}` |
| `GET` | `/transcript` | The last 15 transcribed lines from `transcript.txt`. | `{"lines": [str, …]}` |
| `GET` | `/health` | Diagnostics: whether the camera, model, and eye tracker are available, and whether a session is running. | See [Running the App](../README.md#running-the-app). `is_running` is `false` whenever no interview is in progress. |

**Threading model:** Flask runs with `threaded=True`. During a session, three loops run side by side:
- `gen_frames()` reads the camera and streams JPEGs. It also stores the newest frame in `last_frame`, protected by `fr_lock`.
- `processing_loop()` copies `last_frame` every 50 ms and passes it to `process_frame()`.
- `detection.run()` (speech) captures microphone audio and runs the transcription worker.

---

## The Four Analysis Components

### 1. Nervousness: Emotion CNN

**Files:** `backend/models/emotion/classifier.py`, `backend/api.py` (`process_frame`, `compute_nervous_score`)

A **convolutional neural network (CNN)** is a type of machine learning model designed for images. It learns to recognize visual patterns, in this case facial expressions.

1. OpenCV's Haar cascade (`haarcascade_frontalface_default.xml`) finds faces in each frame.
2. Each face is cropped with a little padding, converted to grayscale, resized to **48×48**, and passed through `ConvNet`.
3. `ConvNet` has 4 convolutional layers (32 → 64 → 64 → 128 filters) with batch normalization and max pooling, followed by a 256-unit fully connected layer and a 7-class output. Training used dropout (0.25 and 0.5) to reduce overfitting.
4. The predicted emotion and its confidence are turned into a **nervousness score** by `compute_nervous_score()`:

| Predicted emotion | Nervousness score |
|---|---|
| angry, disgusted, fearful, sad | confidence × 1.0 |
| surprised | confidence × 0.4 |
| neutral | confidence × 0.3 |
| happy | confidence × 0.05 |

The model runs on Apple Silicon (MPS), an NVIDIA GPU (CUDA), or the CPU, whichever is available.

### 2. Eye Contact: MediaPipe + Hidden Markov Model

**File:** `backend/models/eye_tracking/tracker.py`

A **Hidden Markov Model (HMM)** is a statistical model that estimates something you can't measure directly (here, whether the user is *focused* or *distracted*) from a series of noisy observations. It keeps a single bad frame from changing the result too much.

1. **MediaPipe Face Mesh** (with `refine_landmarks=True`) finds 478 face landmarks, including the irises.
2. **Horizontal gaze:** the tracker measures where each iris sits between the corners of its eye (0 = left edge, 0.5 = centered, 1 = right edge) and averages both eyes.
3. **Vertical gaze (head pitch):** it compares the distance from forehead to nose with the distance from nose to chin. The first **15 frames** set the user's personal baseline.
4. Small deviations (under 0.08) are ignored. The gaze score is 60% horizontal and 40% vertical. It is then combined with a head-centering score (how close the nose is to the middle of the frame): 70% gaze, 30% head position.
5. This raw score becomes a `HIGH` / `MEDIUM` / `LOW` observation, which is fed into a two-state HMM (`FOCUSED` / `DISTRACTED`). The HMM smooths out quick blinks and glances, so the score doesn't jump around.
6. The probability of `FOCUSED` is averaged over the last 15 frames. That average becomes the **eye contact score** shown in the app.

### 3. Speech: AssemblyAI + Whisper Hybrid

**File:** `backend/models/speech/detection.py`

AssemblyAI produces accurate transcripts but **removes filler words**. Whisper keeps filler words, especially when prompted with them, but is less accurate overall. Interview Coach uses both:

1. `sounddevice` records 16 kHz mono audio into a queue.
2. Every **3 seconds** of audio becomes a chunk, which is processed by two threads at the same time:
   - **AssemblyAI** (`speech_model: "best"`): the chunk is uploaded as a WAV file, and the backend checks repeatedly until the transcript is ready.
   - **Whisper `tiny`** (runs locally): transcribes the same chunk with an `initial_prompt` full of fillers ("Umm… like, hmm…") so that it keeps them. `extract_fillers_from_whisper()` then picks out words from the `FILLER_WORDS` list. If more than 10 fillers are found in one chunk, the result is treated as a hallucination and thrown out.
3. **Metrics:**
   - **WPM** for a chunk = (words in AssemblyAI text ÷ 3 s) × 60. `get_speech_state()` limits this to between 0 and 260 and takes the **median of the last 20 readings** to remove spikes.
   - **Filler rate** = total fillers ÷ total words for the whole session.
   - **Silence** = seconds since the last chunk that contained speech. After more than 4 seconds of silence, `get_speech_state()` reports the session's average WPM instead of the live value.
4. Each chunk's AssemblyAI text is added to `transcript.txt` as a line beginning with `AssemblyAI:`. The `/transcript` endpoint reads these lines.

### 4. Coaching Alerts: Q-Learning Agent

**Files:** `backend/models/rl/q_learning.py`, `backend/api.py` (`process_frame`)

**Reinforcement learning (RL)** is a kind of machine learning where an *agent* learns by trial and error which actions lead to good results. **Q-learning** is a common RL method that keeps a table (the *Q-table*) scoring how good each action is in each situation.

Deciding *when* to interrupt is framed as an RL problem with two actions: **0 = stay quiet**, **1 = interrupt**.

- **State:** the five measurements `[nervousness, eye_contact, wpm, filler_rate, silence]` are each sorted into a small number of bins (3, 3, 4, 4, and 3 bins). `hash_state()` combines the bins into a single number, giving **432 possible states**.
- **Reward:** `compute_reward()` turns each state into a weighted *confidence score*: 30% nervousness (reversed), 30% eye contact, 15% speech pace (best at 150 WPM), 15% filler rate, and 10% silence. The reward is the **change in confidence** from the previous state to the current one, with adjustments:
  - Interrupting costs **−0.1**, so the agent doesn't nag.
  - Interrupting when confidence was very low (below 0.4) earns a bonus.
  - Staying quiet earns a small bonus when the user was doing well.
- **Policy:** epsilon-greedy. Epsilon starts at 0.3, is multiplied by 0.999 each step, and never goes below 0.05.
- **Learning:** standard Q-learning update with γ = 0.95 and a learning rate of `1 / (1 + visit count)` for each state-action pair.
- **Persistence:** the Q-table and visit counts are loaded from `Q_table_10000_0.999.pickle` at `/start` and saved at `/stop`. **The agent keeps learning from every session.** This is why the pickle file shows up as modified in `git status`.

**How an alert is actually shown:** the agent's choice is only one of the checks. For an alert to appear, all of these must be true:
1. At least 100 frames have been processed (warm-up is over).
2. The issue has been active for at least 5 frames in a row (`trigger_frames`).
3. No other alert is currently showing.
4. At least 30 frames have passed since the last alert.
5. The agent picks action 1 (interrupt).

An alert clears once its issue has been fine for 5 frames in a row (`clear_frames`).

---

## Configuration Reference

There is no configuration file yet. These values are constants in the code.

| Setting | Value | Location | Effect |
|---|---|---|---|
| `nerv_thresh` | `0.25` | `backend/api.py` | Nervousness at or above this counts as a problem |
| `eye_thresh` | `0.5` | `backend/api.py` | Eye contact below this counts as a problem |
| `fast_talk_thresh` | `220.0` | `backend/api.py` | WPM at or above this is "too fast" |
| `slow_talk_thresh` | `60.0` | `backend/api.py` | WPM at or below this (and above 0) is "too slow" |
| `filler_thresh` | `0.2` | `backend/api.py` | Filler rate at or above this counts as a problem |
| `silence_thresh` | `5.0` | `backend/api.py` | Silence (in seconds) at or above this counts as a problem |
| `trigger_frames` / `clear_frames` | `5` / `5` | `backend/api.py` | Frames in a row needed to start or clear an issue |
| `issue_order` | `no_face, nervous, eye_contact, …` | `backend/api.py` | Priority order when several issues are active |
| `warmup` / `cooldown` | `100` / `30` frames | `backend/api.py` (`process_frame`) | Startup delay / minimum gap between alerts |
| Port | `6767` | `backend/api.py` and every `fetch` call in `frontend/src/` | Backend port (hard-coded in both places) |
| `CHUNK_DURATION` | `3.0` s | `backend/models/speech/detection.py` | Audio chunk length (affects transcript delay) |
| `FILLER_WORDS` | set of 25 entries | `backend/models/speech/detection.py` | Words counted as fillers |
| `GAMMA`, `EPSILON_*`, `INTERRUPT_COST` | `0.95`, `0.3`/`0.999`/`0.05`, `0.1` | `backend/models/rl/q_learning.py` | Reinforcement learning settings |
| Final score formulas | | `frontend/src/components/FinalScore.js` | How the results page calculates scores |
| Stat colors | | `frontend/src/components/Stats.js` | Green/yellow/red cutoffs in the live panel |

> If you change `nerv_thresh` or `eye_thresh`, also update the matching color cutoffs in `Stats.js` so the live panel turns yellow at the same point an alert can appear.

---

## Data and Model Files

- **`data/`** holds 48×48 grayscale face images in seven emotion folders. The folder layout and image counts (28,709 training images, 7,178 test images) match the public **FER-2013** facial expression dataset. The classes are unbalanced: there are only 436 training images for *disgusted* but 7,215 for *happy*. `train.py` makes up for this with class weighting.
- **`weights/emotion_cnn.pt`** is the trained model loaded by `api.py` at startup. **`weights/labels.json`** stores the class order. If it exists, it overrides the defaults in `classifier.py`.
- **`backend/Q_table_10000_0.999.pickle`** is the saved state of the reinforcement learning agent. It's named after `NUM_EPISODES` and `EPSILON_DECAY`. If it's missing, the agent starts from scratch with an empty table.
