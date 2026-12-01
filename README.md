# Interview Coach

**Practice job interviews with live feedback on how you look and sound.**

Interview Coach is a full-stack web app that watches and listens while you answer practice interview questions. It uses your webcam and microphone to track your **eye contact**, **facial expression (nervousness)**, **speaking pace**, **filler words**, and **long silences**. While you talk, it shows live statistics and a running transcript. When it notices a problem, it pops up a short coaching tip, such as *"You're talking a bit fast."* At the end of a session, you get an overall score, a breakdown by category, and tips for next time.

> **Who this is for:** Northeastern students preparing for co-op interviews, and any job seeker who wants a low-pressure way to rehearse. You don't need machine learning experience to *use* the tool. The [Technical Documentation](#technical-documentation) and [Modifying and Extending](#modifying-and-extending-the-project) sections are for developers who want to understand or build on the code.

<!-- TODO: hero screenshot of an interview in progress -->
![Interview Coach during a practice session](docs/images/interview-in-progress.png)

---

## Table of Contents

1. [Features at a Glance](#features-at-a-glance)
2. [How It Works](#how-it-works)
3. [Getting Started](#getting-started)
   - [Requirements](#requirements)
   - [Installation](#installation)
   - [Adding Your AssemblyAI API Key](#adding-your-assemblyai-api-key)
   - [Running the App](#running-the-app)
4. [Using Interview Coach](#using-interview-coach)
   - [Starting an Interview](#1-starting-an-interview)
   - [The Live Stats Panel](#2-the-live-stats-panel)
   - [Coaching Alerts](#3-coaching-alerts)
   - [The Transcript Panel](#4-the-transcript-panel)
   - [Ending the Interview and Reading Your Score](#5-ending-the-interview-and-reading-your-score)
5. [Technical Documentation](#technical-documentation)
   - [Project Structure](#project-structure)
   - [Backend API](#backend-api)
   - [The Four Analysis Components](#the-four-analysis-components)
   - [Configuration Reference](#configuration-reference)
   - [Data and Model Files](#data-and-model-files)
6. [Modifying and Extending the Project](#modifying-and-extending-the-project)
7. [Troubleshooting](#troubleshooting)
8. [Known Limitations and Future Improvements](#known-limitations-and-future-improvements)
9. [Credits](#credits)

---

## Features at a Glance

| Feature | What it does | Powered by |
|---|---|---|
| **Live video feed** | Shows your webcam so you can see what an interviewer would see. | OpenCV, Flask MJPEG stream |
| **Nervousness detection** | Reads your facial expression and estimates how nervous you appear. | Custom convolutional neural network (CNN) trained on facial-expression images |
| **Eye contact tracking** | Checks whether you're looking at the camera or away from it. | MediaPipe Face Mesh + a Hidden Markov Model (HMM) for smoothing |
| **Speech pace** | Measures your speaking rate in words per minute (WPM). | AssemblyAI speech-to-text |
| **Filler word detection** | Counts words like "um," "uh," "like," and "you know." | OpenAI Whisper (local, "tiny" model) |
| **Live transcript** | Shows what you've said, updated every few seconds. | AssemblyAI |
| **Coaching alerts** | Interrupts with a short tip when a problem lasts too long. | Q-learning reinforcement learning (RL) agent |
| **Final score report** | Gives an overall score, a letter grade, a category breakdown, and personalized tips. | React frontend |

---

## How It Works

Interview Coach has two parts that run at the same time:

- A **Python backend** (Flask, port `6767`). It opens your camera and microphone, runs the analysis models, and serves the results.
- A **React frontend** (port `3000`). This is the web page you interact with. It asks the backend for new data several times per second.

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

1. You click **start interview**. The frontend sends `POST /start`. The backend finds a working camera, loads the saved reinforcement learning table, and starts two background threads: one for video analysis and one for speech.
2. **Video thread:** up to 20 times per second, the backend takes the newest camera frame and:
   - finds your face and runs the emotion classifier, which produces a *nervousness score*;
   - runs the eye tracker, which produces an *eye contact score*;
   - reads the newest speech numbers (WPM, filler rate, silence length);
   - asks the reinforcement learning agent whether it should show a coaching alert now.
3. **Speech thread:** the backend records your microphone in **3-second chunks**. It sends each chunk to AssemblyAI, a cloud service, for an accurate transcript. At the same time, it runs Whisper on your computer to catch filler words, which AssemblyAI tends to clean out of transcripts. Both results are combined and saved to `backend/models/speech/transcript.txt`.
4. The frontend checks `/stats`, `/interruption`, and `/transcript` on a timer and updates the screen.
5. You click **end & get score**. The frontend sends `POST /stop`. The backend releases the camera, stops the microphone, and saves what the reinforcement learning agent learned during the session. The frontend then shows your results.

---

## Getting Started

### Requirements

| Requirement | Notes |
|---|---|
| **Python 3.11** | MediaPipe does **not** support Python 3.12 or newer. Use 3.11 exactly. |
| **Node.js** (v16 or newer) and npm | Used to run the React frontend. |
| **Conda** (optional, recommended) | Makes it easy to create a separate Python 3.11 environment. |
| **A webcam and a microphone** | Built-in laptop hardware works. |
| **An AssemblyAI API key** | Free to create at [assemblyai.com](https://www.assemblyai.com/). Used for speech-to-text. |
| **Internet connection** | Needed for AssemblyAI. The first run also downloads the Whisper model (about 75 MB). |

### Installation

**1. Clone the repository**

```bash
git clone https://github.com/jess-hollander/Interview-Coach.git
cd Interview-Coach
```

**2. Create and activate a Python 3.11 environment**

With conda:

```bash
conda create -n interview_coach python=3.11 -y
conda activate interview_coach
```

Or with `venv` (make sure `python --version` shows 3.11 first):

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

**3. Install the Python dependencies**

```bash
python -m pip install -r requirements.txt
```

This installs PyTorch, OpenCV, MediaPipe, Whisper, Flask, and the other backend libraries. It can take several minutes.

**4. Install the frontend dependencies**

```bash
cd frontend
npm install
cd ..
```

### Adding Your AssemblyAI API Key

The speech features need an AssemblyAI API key. Without one, the camera features still work, but you will get no transcript, speech pace, or filler word data.

1. Sign in at [assemblyai.com](https://www.assemblyai.com/) and copy your API key from the dashboard.
2. In the **project root folder** (the same folder as this README), copy the example file:

   ```bash
   cp .env.example .env
   ```

3. Open `.env` and replace `your_key` with your real key:

   ```
   ASSEMBLYAI_API_KEY=abc123yourrealkey
   ```

> ⚠️ `.env` is already listed in `.gitignore`. Never commit your API key.

### Running the App

You need **two terminal windows** open at the same time.

**Terminal 1: start the backend**

```bash
conda activate interview_coach
cd backend
python api.py
```

> Run `api.py` from inside the `backend/` folder. The reinforcement learning table (`Q_table_10000_0.999.pickle`) is loaded from and saved to whatever folder you start the backend in.

When the server is ready, you'll see Flask report that it is running on `http://0.0.0.0:6767`.

**Terminal 2: start the frontend**

```bash
cd frontend
npm start
```

Your browser should open automatically. If it doesn't, go to **http://localhost:3000**.

**Optional: check that the backend is healthy**

Open **http://localhost:6767/health** in your browser. You should see something like:

```json
{
  "status": "ok",
  "camera_available": true,
  "camera_index": 0,
  "eye_tracker_available": true,
  "model_loaded": true,
  "is_running": false
}
```

If any value is `false`, see [Troubleshooting](#troubleshooting).

---

## Using Interview Coach

Interview Coach doesn't ask you questions itself. Have a list of practice questions ready (for example, from your co-op advisor, a friend, or Glassdoor) and answer them out loud as if you were in a video interview.

**Before you start:**
- Sit facing the camera with your face well lit and centered in the frame.
- Close other apps that might be using your camera (Zoom, Teams, FaceTime).
- Use a quiet room so the microphone picks up only your voice.

### 1. Starting an Interview

<!-- TODO: screenshot of the home screen before starting -->
![Home screen before starting](docs/images/home-screen.png)

1. Click **start interview**.
2. Your browser or operating system may ask for camera and microphone permission. Allow both.
3. Your webcam feed appears on the left, and a timer starts counting up.
4. **Give it a few seconds.** The models need a short warm-up:
   - The eye tracker spends its first 15 frames learning your normal head position, so keep your head still and look at the camera.
   - The coaching system waits 100 analyzed frames (at least 5 seconds) before it starts giving tips.
   - The first transcript line appears after about 3 to 5 seconds of speaking.

### 2. The Live Stats Panel

<!-- TODO: screenshot of the live stats panel -->
![Live stats panel](docs/images/live-stats.png)

The panel on the right updates twice per second. Each number is color-coded: **green** means good, **yellow** means okay, and **red** means it needs attention.

| Stat | What it means | 🟢 Green | 🟡 Yellow | 🔴 Red |
|---|---|---|---|---|
| **emotion** | The facial expression the model sees right now (angry, disgusted, fearful, happy, neutral, sad, or surprised). | (not colored) | | |
| **eye contact** | How likely it is that you're looking at the camera, as a percentage. | above 70% | 51–70% | 50% or below |
| **speech rate** | Your speaking pace in words per minute. | 101–159 WPM | anything else | (not used) |
| **nervousness** | How nervous your expression looks. Negative expressions (fearful, sad, angry) raise this score. | below 30% | 30–59% | 60% or above |
| **filler words** | The percentage of your words that are fillers like "um" or "like." | below 5% | 5–9% | 10% or above |

> **Tip:** After more than 4 seconds of silence, the speech rate switches from your live pace to your average pace for the whole session. This is expected.

### 3. Coaching Alerts

<!-- TODO: screenshot of a coaching alert overlaid on the video -->
![Coaching alert over the video feed](docs/images/coaching-alert.png)

When a problem lasts for a while, a message appears on top of your video feed. Only one alert shows at a time, and it disappears on its own once you've fixed the problem.

| Alert message | Shows up when… |
|---|---|
| *"The camera cannot see your face! Ensure you're centered."* | No face is detected. |
| *"You seem nervous. Try relaxing and taking a breath."* | Nervousness score is 25% or higher. |
| *"Your eyes don't seem centered. Try looking at the camera."* | Eye contact score is below 50%. |
| *"You're talking a bit fast. Try slowing down a bit."* | Speech rate is 220 WPM or higher. |
| *"You're talking a bit slow. Try speeding up a bit."* | Speech rate is between 1 and 60 WPM. |
| *"Try to reduce filler words like 'um' and 'like'."* | 20% or more of your words are fillers. |
| *"Try to keep your answer moving. Long silences can feel uncomfortable."* | You've been silent for 5 seconds or longer. |

If several problems happen at once, the alert for the first one in the table above takes priority.

**Why don't I get an alert every time something is wrong?** This is on purpose. A problem has to last for **5 analyzed frames in a row** before it counts. After an alert, there's a **30-frame cooldown** before the next one can appear. Finally, a reinforcement learning agent decides whether interrupting right now is worth it, and it learns from earlier sessions which interruptions actually helped. This keeps the coach from distracting you with constant pop-ups. See [Q-learning agent](#4-coaching-alerts-q-learning-agent) for details.

### 4. The Transcript Panel

<!-- TODO: screenshot of the transcript panel with a few lines -->
![Transcript panel](docs/images/transcript.png)

Below the stats panel, the transcript shows the last 15 lines of what you've said. It scrolls automatically as new lines arrive. Your speech is processed in 3-second chunks and sent to AssemblyAI, so lines appear a few seconds after you say them.

The full transcript for the session is saved to `backend/models/speech/transcript.txt`. **Each new session overwrites this file**, so copy it somewhere else if you want to keep it.

### 5. Ending the Interview and Reading Your Score

<!-- TODO: screenshot of the final score page -->
![Final score page](docs/images/final-score.png)

Click **end & get score** when you're done. The camera and microphone turn off and the results page appears.

**The overall score** is the average of four category scores, shown as a number from 0 to 100 and a letter grade (A = 90+, B = 80+, C = 70+, D = 60+, F = below 60).

| Category | How it's calculated |
|---|---|
| **eye contact** | Your eye contact percentage. |
| **speech pace** | 90 if your speech rate was between 100 and 160 WPM, otherwise 60. |
| **composure** | 100 minus your nervousness percentage. |
| **clarity** | 100 minus (filler word percentage × 5), with a minimum of 0. |

**Tips** appear under the breakdown based on your results. For example, you'll see "try to look at the camera more" if your eye contact was under 70%.

> ⚠️ **Important:** the final score uses the **last stats reading** before you clicked stop, **not an average over the whole interview**. For a fairer score, end the session while you're still speaking normally and looking at the camera. See [Known Limitations](#known-limitations-and-future-improvements).

Click **try again!** to return to the main screen and start a new session.

---

## Technical Documentation

This section explains how the code is organized and how each part works. It's meant for developers who want to understand, debug, or extend Interview Coach.

### Project Structure

```
Interview-Coach/
├── .env.example                  # Template for your AssemblyAI API key
├── requirements.txt              # Python dependencies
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

### Backend API

All endpoints are served by `backend/api.py` on `http://localhost:6767`. CORS is enabled so the React app can call them.

| Method | Endpoint | Purpose | Response |
|---|---|---|---|
| `POST` | `/start` | Opens the camera, resets session state, loads the Q-table, and starts the processing and speech threads. | `{"status": "started", "camera_index": 0, "eye_tracker": true, "model_loaded": true}`. Returns **500** with an `error` message if no camera is found. |
| `POST` | `/stop` | Releases the camera, saves the Q-table, and stops the speech thread. | `{"status": "stopped"}` |
| `GET` | `/video` | Live MJPEG video stream (used directly as an `<img src>`). | `multipart/x-mixed-replace` stream. Returns **400** if not running. |
| `GET` | `/stats` | The newest analysis values. | `{"emotion", "confidence", "eyeContact", "wpm", "nervousness", "fillerWords", "silence"}` |
| `GET` | `/interruption` | The current coaching alert, if any. | `{"active": bool, "type": "eye_contact" \| …, "message": str}` |
| `GET` | `/transcript` | The last 15 transcribed lines from `transcript.txt`. | `{"lines": [str, …]}` |
| `GET` | `/health` | Diagnostics: whether the camera, model, and eye tracker are available. | See [Running the App](#running-the-app). |

**Threading model:** Flask runs with `threaded=True`. During a session, three loops run side by side:
- `gen_frames()` reads the camera and streams JPEGs. It also stores the newest frame in `last_frame`, protected by `fr_lock`.
- `processing_loop()` copies `last_frame` every 50 ms and passes it to `process_frame()`.
- `detection.run()` (speech) captures microphone audio and runs the transcription worker.

### The Four Analysis Components

#### 1. Nervousness: Emotion CNN

**Files:** `backend/models/emotion/classifier.py`, `backend/api.py` (`process_frame`, `compute_nervous_score`)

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

#### 2. Eye Contact: MediaPipe + Hidden Markov Model

**File:** `backend/models/eye_tracking/tracker.py`

1. **MediaPipe Face Mesh** (with `refine_landmarks=True`) finds 478 face landmarks, including the irises.
2. **Horizontal gaze:** the tracker measures where each iris sits between the corners of its eye (0 = left edge, 0.5 = centered, 1 = right edge) and averages both eyes.
3. **Vertical gaze (head pitch):** it compares the distance from forehead to nose with the distance from nose to chin. The first **15 frames** set your personal baseline.
4. Small deviations (under 0.08) are ignored. The gaze score is 60% horizontal and 40% vertical. It is then combined with a head-centering score (how close your nose is to the middle of the frame): 70% gaze, 30% head position.
5. This raw score becomes a `HIGH` / `MEDIUM` / `LOW` observation, which is fed into a two-state **Hidden Markov Model** (`FOCUSED` / `DISTRACTED`). The HMM smooths out quick blinks and glances, so the score doesn't jump around.
6. The probability of `FOCUSED` is averaged over the last 15 frames. That average becomes the **eye contact score** you see.

#### 3. Speech: AssemblyAI + Whisper Hybrid

**File:** `backend/models/speech/detection.py`

AssemblyAI produces accurate transcripts but **removes filler words**. Whisper keeps filler words, especially when prompted with them, but is less accurate overall. Interview Coach uses both:

1. `sounddevice` records 16 kHz mono audio into a queue.
2. Every **3 seconds** of audio becomes a chunk, which is processed by two threads at the same time:
   - **AssemblyAI** (`speech_model: "best"`): the chunk is uploaded as a WAV file, and the backend checks repeatedly until the transcript is ready.
   - **Whisper `tiny`** (runs locally): transcribes the same chunk with an `initial_prompt` full of fillers ("Umm… like, hmm…") so that it keeps them. `extract_fillers_from_whisper()` then picks out words from the `FILLER_WORDS` list. If more than 10 fillers are found in one chunk, the result is treated as a hallucination and thrown out.
3. **Metrics:**
   - **WPM** for a chunk = (words in AssemblyAI text ÷ 3 s) × 60. `get_speech_state()` limits this to between 0 and 260 and takes the **median of the last 20 readings** to remove spikes.
   - **Filler rate** = total fillers ÷ total words for the whole session.
   - **Silence** = seconds since the last chunk that contained speech. After more than 4 seconds of silence, `get_speech_state()` reports your average WPM for the session instead of the live value.
4. Each chunk's AssemblyAI text is added to `transcript.txt` as a line beginning with `AssemblyAI:`. The `/transcript` endpoint reads these lines.

#### 4. Coaching Alerts: Q-Learning Agent

**Files:** `backend/models/rl/q_learning.py`, `backend/api.py` (`process_frame`)

Deciding *when* to interrupt is framed as a reinforcement learning problem with two actions: **0 = stay quiet**, **1 = interrupt**.

- **State:** the five measurements `[nervousness, eye_contact, wpm, filler_rate, silence]` are each sorted into a small number of bins (3, 3, 4, 4, and 3 bins). `hash_state()` combines the bins into a single number, giving **432 possible states**.
- **Reward:** `compute_reward()` turns each state into a weighted *confidence score*: 30% nervousness (reversed), 30% eye contact, 15% speech pace (best at 150 WPM), 15% filler rate, and 10% silence. The reward is the **change in confidence** from the previous state to the current one, with adjustments:
  - Interrupting costs **−0.1**, so the agent doesn't nag.
  - Interrupting when confidence was very low (below 0.4) earns a bonus.
  - Staying quiet earns a small bonus when the user was doing well.
- **Policy:** epsilon-greedy. Epsilon starts at 0.3, is multiplied by 0.999 each step, and never goes below 0.05.
- **Learning:** standard Q-learning update with γ = 0.95 and a learning rate of `1 / (1 + visit count)` for each state-action pair.
- **Persistence:** the Q-table and visit counts are loaded from `Q_table_10000_0.999.pickle` at `/start` and saved at `/stop`. **The agent keeps learning from every session you run.** This is why the pickle file shows up as modified in `git status`.

**How an alert is actually shown:** the agent's choice is only one of the checks. For an alert to appear, all of these must be true:
1. At least 100 frames have been processed (warm-up is over).
2. The issue has been active for at least 5 frames in a row (`trigger_frames`).
3. No other alert is currently showing.
4. At least 30 frames have passed since the last alert.
5. The agent picks action 1 (interrupt).

An alert clears once its issue has been fine for 5 frames in a row (`clear_frames`).

### Configuration Reference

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
| `FILLER_WORDS` | set of 25 words | `backend/models/speech/detection.py` | Words counted as fillers |
| `GAMMA`, `EPSILON_*`, `INTERRUPT_COST` | `0.95`, `0.3`/`0.999`/`0.05`, `0.1` | `backend/models/rl/q_learning.py` | Reinforcement learning settings |
| Final score formulas | | `frontend/src/components/FinalScore.js` | How the results page calculates scores |
| Stat colors | | `frontend/src/components/Stats.js` | Green/yellow/red cutoffs in the live panel |

### Data and Model Files

- **`data/`** holds 48×48 grayscale face images in seven emotion folders. The folder layout and image counts (28,709 training images, 7,178 test images) match the public **FER-2013** facial expression dataset. The classes are unbalanced: there are only 436 training images for *disgusted* but 7,215 for *happy*. `train.py` makes up for this with class weighting.
- **`weights/emotion_cnn.pt`** is the trained model loaded by `api.py` at startup. **`weights/labels.json`** stores the class order. If it exists, it overrides the defaults in `classifier.py`.
- **`backend/Q_table_10000_0.999.pickle`** is the saved state of the reinforcement learning agent. It's named after `NUM_EPISODES` and `EPSILON_DECAY`. If it's missing, the agent starts from scratch with an empty table.

---

## Modifying and Extending the Project

### Change when an alert appears

Edit the threshold constants at the top of `backend/api.py` (see [Configuration Reference](#configuration-reference)). For example, to make the "too fast" warning appear sooner:

```python
fast_talk_thresh = 190.0   # was 220.0
```

Restart the backend for the change to take effect.

### Change an alert's wording

Edit the `message` strings in `initialize_issues_dict()` in `backend/api.py`.

### Add a new coaching alert

For example, an alert for *"You've been looking down for a long time."*

1. **Calculate the measurement** in `process_frame()` in `backend/api.py` (or in a new module under `backend/models/`).
2. **Register the issue** by adding an entry to `initialize_issues_dict()`:
   ```python
   "looking_down": {
       "bad_frames": 0, "good_frames": 0, "is_active": False,
       "message": "Try to keep your head up and look at the camera."
   },
   ```
3. **Update the issue's counter** every frame, next to the existing calls:
   ```python
   update_consecutive_issue_counters(problems["looking_down"], pitch_dev > 0.2)
   ```
   Also add `"looking_down"` to the list of keys that are reset when no face is visible.
4. **Set its priority** by adding `"looking_down"` to `issue_order` at the position you want.
5. *(Optional)* If the reinforcement learning agent should consider the new measurement, add it to the state array in `process_frame()`, add bins for it in `hash_state()`, and give it a weight in `compute_reward()`. **Changing the state layout makes the existing Q-table invalid.** Delete or rename `Q_table_10000_0.999.pickle` so the agent starts fresh.

### Add a new stat to the live panel

1. Add the new key to the `stats` dictionary in `backend/api.py` and set it in `process_frame()`.
2. In `frontend/src/components/Webcam.js`, add the key to the object passed to `onStatsUpdate(...)`. Only the fields listed there reach the rest of the app.
3. In `frontend/src/components/Stats.js`, add a new `<div className="stat-item">` block, using `getColor()` for color coding.
4. If it should affect the final grade, update the formulas in `frontend/src/components/FinalScore.js`.

### Change the scoring on the results page

All of the score math is in the first few lines of `FinalScore()` in `frontend/src/components/FinalScore.js`. The tips are the conditional `<p>` elements under `{/* tips based on how you did */}`.

### Add or remove filler words

Edit the `FILLER_WORDS` set in `backend/models/speech/detection.py`. Only single-word entries are matched, because the detector splits text on spaces. Multi-word phrases like "you know" are in the list but are never actually detected.

### Retrain the emotion model

`train.py` expects an `ImageFolder` layout (one subfolder per class), which `data/train/` already uses. Because it imports `classifier.py` directly, run it from its own folder:

```bash
cd backend/models/emotion
python train.py --data ../../../data/train --save ../../../weights/emotion_cnn.pt --epochs 20
```

Useful flags: `--epochs` (default 20), `--batch-size` (128), `--max-lr` (3e-3), `--val-split` (0.2), `--label-smoothing` (0.1). The script saves the model with the best validation loss and writes `labels.json` next to it.

> ⚠️ If you change the layers in `ConvNet`, retrain before running the app. `api.py` will fail to load the old `emotion_cnn.pt` weights into the new architecture.

### Reset the reinforcement learning agent

Delete (or rename) `backend/Q_table_10000_0.999.pickle`. A fresh, empty table is created the next time you click **start interview** and is saved when you click **end & get score**.

---

## Troubleshooting

| Problem | Likely cause | Fix |
|---|---|---|
| Alert: **"failed to start - is backend running?"** | The frontend can't reach `localhost:6767`. | Make sure Terminal 1 is running `python api.py` with no errors. |
| `/start` returns **"No camera found"** | Another app is using the camera, or permission was denied. | Close Zoom, Teams, or FaceTime. On macOS, allow Terminal or your IDE under **System Settings → Privacy & Security → Camera**. The backend tries camera indexes 0, 1, and 2. |
| **MediaPipe import error** or `eye_tracker_available: false` | Wrong Python version. | Check `python --version`. It must be **3.11**. Recreate your environment if needed. |
| `model_loaded: false` in `/health` | `weights/emotion_cnn.pt` is missing or doesn't match `ConvNet`. | Make sure the file exists. If you changed `classifier.py`, retrain the model. |
| **Transcript stays empty** / WPM stays at 0 | Missing or invalid API key, no microphone permission, or no internet connection. | Check that `.env` is in the project root and contains `ASSEMBLYAI_API_KEY=...`. Look in Terminal 1 for `✗ AssemblyAI upload error` messages. Allow microphone access for your terminal. |
| `RuntimeError: ASSEMBLYAI_API_KEY is missing` | `.env` wasn't found. | Create `.env` in the project **root** (not inside `backend/`). |
| **Very slow first start** | Whisper is downloading its model (about 75 MB). | Wait for `✓ Whisper loaded (tiny model)` in Terminal 1. Later starts are faster. |
| **Eye contact is always low** | Bad lighting, or you moved during calibration. | Face a light source and keep still for the first few seconds. Restart the session to recalibrate. |
| **Q-table not found** message in Terminal 1 | The backend was started from a folder other than `backend/`. | Stop it, `cd backend`, and run `python api.py` again. |

---

## Known Limitations and Future Improvements

**Current limitations**

- **The final score is a snapshot.** `FinalScore.js` uses whatever the stats were at the moment you clicked stop, not averages over the session. One bad moment at the end can drag down your grade.
- **No interview questions.** The app doesn't ask questions or evaluate *what* you say, only *how* you say it.
- **Emotion is not the same as nervousness.** The CNN recognizes general facial expressions. Treating "sad" or "angry" as nervousness is only a rough stand-in, and a neutral face still adds up to 30% to the score.
- **Possible preprocessing mismatch.** `train.py` normalizes images to the range [−1, 1] (`Normalize((0.5,), (0.5,))`), but `api.py` gives the model images scaled to [0, 1]. This difference likely lowers emotion accuracy during live use.
- **Lighting and camera dependence.** Both the Haar cascade face detector and MediaPipe work poorly in dim light or at sharp angles. Glasses can also affect iris tracking.
- **Transcript delay and cost.** Audio is processed in 3-second chunks, each uploaded to AssemblyAI separately. This adds a few seconds of delay and uses API credits.
- **Multi-word fillers aren't detected.** Phrases like "you know" and "kind of" are in the list, but the detector only matches single words.
- **The RL agent changes over time.** Because the Q-table updates after every session, the app's coaching behavior changes the more it is used. Different users on the same machine share one table.
- **Hard-coded settings.** The backend URL and all thresholds are constants in the code, not settings you can change in the app.
- **Errors are hidden.** Most exceptions in the processing loop are silently ignored, so a failing component shows up only as stats that stop updating.
- **Single user, single machine.** The backend keeps one global session, so it isn't built to serve several users.
- **Leftover code.** `scripts/`, `speech/assemblyai.py`, and `components/InterruptionAlert.js` are no longer used.

**Ideas for future improvements**

- Average the stats across the whole session (or chart them over time) for a fairer final report.
- Add a question bank with timed answers, so the app can run a full mock interview.
- Fix the image normalization mismatch and retrain or fine-tune the emotion model on interview-style footage.
- Detect multi-word filler phrases by matching against the full transcript text.
- Move thresholds and the backend URL into a config file or environment variables.
- Save session history so users can track their improvement over several practice runs.
- Switch to AssemblyAI's real-time streaming API (first attempted in `assemblyai.py`) to reduce transcript delay.
- Remove or archive the leftover legacy code.

---

## Credits

Interview Coach was built as the final project for **CS 4100: Artificial Intelligence** at Northeastern University by:

- Jessica Hollander
- Rohan Biju
- Anna Higgins
- Julien Motaharian

**Third-party tools and resources**

- [AssemblyAI](https://www.assemblyai.com/): cloud speech-to-text
- [OpenAI Whisper](https://github.com/openai/whisper): local speech recognition used for filler detection
- [MediaPipe Face Mesh](https://developers.google.com/mediapipe): face and iris landmarks
- [OpenCV](https://opencv.org/): camera capture and Haar cascade face detection
- [PyTorch](https://pytorch.org/): emotion CNN
- [Flask](https://flask.palletsprojects.com/) and [React](https://react.dev/): backend server and frontend UI
- FER-2013 facial expression dataset (Goodfellow et al., 2013, *"Challenges in Representation Learning: A Report on Three Machine Learning Contests"*): training data for the emotion model
