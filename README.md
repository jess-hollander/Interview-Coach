# Interview Coach

**Practice job interviews with live feedback on how you look and sound.**

Interview Coach is an app you run on your own computer to rehearse for job interviews. While you answer practice questions out loud, it uses your webcam and microphone to check your **eye contact**, **facial expression (how nervous you look)**, **speaking pace**, **filler words** like "um" and "like," and **long silences**. It shows your results live, gives you short coaching tips when something needs fixing, and finishes with a score and suggestions for next time.

> **Note:** Interview Coach does **not** ask you interview questions or judge *what* you say. It gives feedback on *how* you come across. Bring your own list of practice questions (see [Using Interview Coach](#using-interview-coach)).

**Who this is for:** Northeastern students preparing for co-op interviews, and any job seeker who wants a low-pressure way to rehearse. You don't need any machine learning knowledge to use the tool. Developers who want to understand or build on the code can skip to [For Developers](#for-developers).

![Interview Coach during a practice session](docs/images/mid%20mock%20interview.png)

---

## Table of Contents

1. [Why Use Interview Coach?](#why-use-interview-coach)
2. [Features at a Glance](#features-at-a-glance)
3. [How It Works](#how-it-works)
4. [Getting Started](#getting-started)
   - [Requirements](#requirements)
   - [Installation](#installation)
   - [Adding Your AssemblyAI API Key](#adding-your-assemblyai-api-key)
   - [Running the App](#running-the-app)
5. [Using Interview Coach](#using-interview-coach)
   - [Starting an Interview](#1-starting-an-interview)
   - [The Live Stats Panel](#2-the-live-stats-panel)
   - [Coaching Alerts](#3-coaching-alerts)
   - [The Transcript Panel](#4-the-transcript-panel)
   - [Ending the Interview and Reading Your Score](#5-ending-the-interview-and-reading-your-score)
6. [Troubleshooting](#troubleshooting)
7. [Known Limitations and Future Improvements](#known-limitations-and-future-improvements)
8. [For Developers](#for-developers)
9. [Credits](#credits)
10. [Acknowledgments](#acknowledgments)

---

## Why Use Interview Coach?

The usual ways to practice for an interview each have a drawback. Practicing in front of a mirror or recording yourself only helps if you can spot your own habits, and you don't find out about them until afterward. A mock interview with a friend or a career advisor gives better feedback, but it has to be scheduled, and most people only get a few. Interview Coach fills the gap between these: you can practice whenever you want, as many times as you want, and get **specific feedback while you're still talking**, so you can correct a habit in the moment instead of rewatching a recording. It's also free and open source, and your **video is analyzed on your own computer** and never uploaded. Only short audio clips are sent to AssemblyAI to create the transcript.

---

## Features at a Glance

Interview Coach watches and listens to you during a practice session and turns what it notices into feedback. Here's what each feature does:

| Feature | What it does | How it's done |
|---|---|---|
| **Live video feed** | Shows your webcam so you can see what an interviewer would see. | Your camera feed, shown in the browser |
| **Nervousness detection** | Reads your facial expression and estimates how nervous you look. | An image-recognition model trained on thousands of photos of facial expressions |
| **Eye contact tracking** | Checks whether you're looking at the camera or away from it. | Tracks the position of your eyes and head, then smooths out quick glances |
| **Speech pace** | Measures how fast you talk, in words per minute (WPM). | Counts the words in your transcript over time |
| **Filler word detection** | Counts words like "um," "uh," and "like." | A second speech-recognition tool that keeps filler words in its transcript |
| **Live transcript** | Shows what you've said, updated every few seconds. | AssemblyAI, an online speech-to-text service |
| **Coaching alerts** | Pops up a short tip when a problem lasts too long. | A model that learns over time when a tip actually helps |
| **Final score report** | Gives an overall score, a letter grade, a breakdown by category, and tips. | Calculated from your stats at the end of the session |

---

## How It Works

Interview Coach is made of two programs that run at the same time on your computer:

- The **backend** is a Python program that does the analysis. It turns on your camera and microphone and runs the models that measure your eye contact, expression, and speech.
- The **frontend** is the web page you see and click on. It shows your video, stats, and transcript, and updates them several times per second with the newest results from the backend.

That's why you'll open two terminal windows when you run the app: one for each program.

**Key terms used in this guide:**

| Term | What it means |
|---|---|
| **API key** | A private password-like code that lets a program use an online service. Interview Coach needs one for AssemblyAI so it can turn your speech into text. |
| **CNN (convolutional neural network)** | A type of machine learning model that is good at recognizing patterns in images. Interview Coach uses one to recognize facial expressions. |
| **HMM (Hidden Markov Model)** | A statistical model that makes a steady guess from noisy information. Interview Coach uses one so that a single blink or glance away doesn't count as losing eye contact. |
| **Reinforcement learning** | A kind of machine learning that learns by trial and error. Interview Coach uses it to learn *when* a coaching tip is helpful and when it would just be distracting. |
| **WPM** | Words per minute, a measure of how fast you speak. A comfortable interview pace is roughly 100–160 WPM. |
| **Terminal** | The text window where you type commands (Terminal on macOS, PowerShell or Command Prompt on Windows). |

For a detailed explanation of the architecture and each model, see the [Technical Documentation](docs/TECHNICAL.md).

---

## Getting Started

### Requirements

Install these before you set up Interview Coach. If you already have a tool, check that its version matches.

| Requirement | What it is and why you need it | Where to get it |
|---|---|---|
| **Git** | A tool for downloading (cloning) code from GitHub. | [git-scm.com/downloads](https://git-scm.com/downloads) |
| **Python 3.11** | The programming language the backend is written in. You need **version 3.11 exactly**, because one of the libraries Interview Coach uses (MediaPipe, for eye tracking) doesn't work on 3.12 or newer. | [python.org/downloads](https://www.python.org/downloads/): scroll to the "Looking for a specific release?" list and choose a 3.11.x version. You can skip this if you use Conda (below), which installs Python 3.11 for you. |
| **Node.js** (version 16 or newer) | Runs the frontend web page on your computer. Installing Node.js also installs **npm**, which downloads the frontend's libraries. | [nodejs.org](https://nodejs.org/): download the **LTS** (long-term support) version. |
| **Conda** *(optional, recommended)* | A tool that creates separate "environments" so each project can have its own Python version and libraries. This keeps Interview Coach's Python 3.11 setup from interfering with other Python projects. **Miniconda** is the smaller, recommended version. | [Miniconda installation guide](https://docs.conda.io/en/latest/miniconda.html) |
| **A webcam and a microphone** | Used to watch and listen to you during practice. Built-in laptop hardware works. | |
| **An AssemblyAI API key** | Lets the app use AssemblyAI's speech-to-text service. Creating an account is free. | [assemblyai.com](https://www.assemblyai.com/) (setup steps are [below](#adding-your-assemblyai-api-key)) |
| **Internet connection** | Needed to send audio to AssemblyAI. The first run also downloads a speech model (about 75 MB). | |

To check what's already installed, run these in a terminal:

```bash
git --version
python --version   # should say 3.11.x (or use conda, below)
node --version     # should say v16 or higher
```

### Installation

**1. Download (clone) the code**

```bash
git clone https://github.com/jess-hollander/Interview-Coach.git
cd Interview-Coach
```

**2. Create and activate a Python 3.11 environment**

With Conda:

```bash
conda create -n interview_coach python=3.11 -y
conda activate interview_coach
```

Or with Python's built-in `venv` (make sure `python --version` shows 3.11 first):

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

**3. Install the Python libraries**

```bash
python -m pip install -r requirements.txt
```

This installs everything the backend needs. It can take several minutes.

**4. Install the frontend libraries**

```bash
cd frontend
npm install
cd ..
```

### Adding Your AssemblyAI API Key

The speech features need an AssemblyAI API key. Without one, the camera features still work, but you won't get a transcript, speech pace, or filler word data.

1. Create a free account at [assemblyai.com](https://www.assemblyai.com/), sign in, and copy your API key from the dashboard.
2. In the **project's main folder** (the same folder as this README), copy the example file:

   ```bash
   cp .env.example .env
   ```

   On Windows Command Prompt, use `copy .env.example .env` instead.

3. Open `.env` in a text editor and replace `your_key` with your real key:

   ```
   ASSEMBLYAI_API_KEY=abc123yourrealkey
   ```

> ⚠️ Treat your API key like a password. The `.env` file is already set to be ignored by Git, so it won't be uploaded if you push your code. Don't paste your key anywhere else in the project.

### Running the App

You need **two terminal windows** open at the same time.

**Terminal 1: start the backend**

```bash
conda activate interview_coach
cd backend
python api.py
```

> Make sure you run `api.py` from inside the `backend/` folder. The app saves what its coaching model has learned to a file in whatever folder you start it from.

When the backend is ready, you'll see a message that it is running on `http://0.0.0.0:6767`. Leave this window open.

**Terminal 2: start the frontend**

```bash
cd frontend
npm start
```

Your browser should open automatically. If it doesn't, go to **http://localhost:3000**.

**Optional: check that the backend is working**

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

`camera_available`, `eye_tracker_available`, and `model_loaded` should all be `true`. If any of them is `false`, see [Troubleshooting](#troubleshooting).

> **`"is_running": false` is normal.** It only means you haven't started an interview yet. It changes to `true` while an interview is in progress.

---

## Using Interview Coach

Interview Coach doesn't ask you questions itself. Have a list of practice questions ready (for example, from your co-op advisor, a friend, or Glassdoor) and answer them out loud as if you were in a video interview.

**Before you start:**
- Sit facing the camera with your face well lit and centered in the frame.
- Close other apps that might be using your camera (Zoom, Teams, FaceTime).
- Use a quiet room so the microphone picks up only your voice.

### 1. Starting an Interview

![Home screen before starting](docs/images/interview%20coach%20start%20screen.png)

1. Click **start interview**.
2. Your browser or operating system may ask for camera and microphone permission. Allow both.
3. Your webcam feed appears on the left, and a timer starts counting up.
4. **Give it a few seconds.** The app needs a short warm-up:
   - The eye tracker spends its first moments learning your normal head position, so keep your head still and look at the camera.
   - Coaching tips won't appear for at least the first 5 seconds.
   - The first transcript line appears after about 3 to 5 seconds of speaking.

### 2. The Live Stats Panel

![Live stats panel](docs/images/live%20stats.png)

The panel on the right updates twice per second. Each number is color-coded: **green** means good, **yellow** means okay, and **red** means it needs attention.

| Stat | What it means | 🟢 Green | 🟡 Yellow | 🔴 Red |
|---|---|---|---|---|
| **emotion** | The facial expression the app sees right now (angry, disgusted, fearful, happy, neutral, sad, or surprised). | (not colored) | | |
| **eye contact** | How likely it is that you're looking at the camera, as a percentage. | above 70% | 51–70% | 50% or below |
| **speech rate** | Your speaking pace in words per minute. | 101–159 WPM | anything else | (not used) |
| **nervousness** | How nervous your expression looks. Negative expressions (fearful, sad, angry) raise this score. | below 30% | 30–59% | 60% or above |
| **filler words** | The percentage of your words that are fillers like "um" or "like." | below 5% | 5–9% | 10% or above |

> **Tip:** After more than 4 seconds of silence, the speech rate switches from your live pace to your average pace for the whole session. This is expected.

### 3. Coaching Alerts

![Coaching alert over the video feed](docs/images/coaching%20message.png)

When a problem lasts for a while, a message appears on top of your video feed. Only one alert shows at a time, and it disappears on its own once you've fixed the problem.

| Alert message | Shows up when… |
|---|---|
| *"The camera cannot see your face! Ensure you're centered."* | No face is detected. |
| *"You seem nervous. Try relaxing and taking a breath."* | Nervousness is 25% or higher. The stat can still be green at 25–29%; see [Known Limitations](#known-limitations-and-future-improvements). |
| *"Your eyes don't seem centered. Try looking at the camera."* | Eye contact is below 50% (the stat is red). |
| *"You're talking a bit fast. Try slowing down a bit."* | Speech rate is 220 WPM or higher. |
| *"You're talking a bit slow. Try speeding up a bit."* | Speech rate is between 1 and 60 WPM. |
| *"Try to reduce filler words like 'um' and 'like'."* | 20% or more of your words are fillers. |
| *"Try to keep your answer moving. Long silences can feel uncomfortable."* | You've been silent for 5 seconds or longer. |

If several problems happen at once, the alert for the first one in the table above takes priority.

**Why don't I get an alert every time a stat changes color?** This is on purpose. A problem has to last for a moment before it counts, and after an alert there's a short cooldown before the next one. The app also learns over time which tips actually help you improve and skips ones that would only be distracting. This keeps the coach from interrupting you with constant pop-ups. Developers can read the details in [Coaching Alerts: Q-Learning Agent](docs/TECHNICAL.md#4-coaching-alerts-q-learning-agent).

### 4. The Transcript Panel

![Transcript panel](docs/images/live%20transcript.png)

Below the stats panel, the transcript shows the last 15 lines of what you've said. It scrolls automatically as new lines arrive. Your speech is processed in 3-second pieces, so each line appears a few seconds after you say it.

The full transcript for the session is saved to `backend/models/speech/transcript.txt`. **Each new session overwrites this file**, so copy it somewhere else if you want to keep it.

### 5. Ending the Interview and Reading Your Score

![Final score page](docs/images/final%20score.png)

Click **end & get score** when you're done. The camera and microphone turn off and the results page appears.

**The overall score** is the average of four category scores, shown as a number from 0 to 100 and a letter grade (A = 90+, B = 80+, C = 70+, D = 60+, F = below 60).

| Category | How it's calculated |
|---|---|
| **eye contact** | Your eye contact percentage. |
| **speech pace** | 90 if your speech rate was between 100 and 160 WPM, otherwise 60. |
| **composure** | 100 minus your nervousness percentage. |
| **clarity** | 100 minus (filler word percentage × 5), with a minimum of 0. |

**Tips** appear under the breakdown based on your results. For example, you'll see "try to look at the camera more" if your eye contact was under 70%.

> ⚠️ **Important:** the final score uses your stats from the **moment you clicked stop**, **not an average over the whole interview**. For a fairer score, end the session while you're still speaking normally and looking at the camera. See [Known Limitations](#known-limitations-and-future-improvements).

Click **try again!** to return to the main screen and start a new session.

---

## Troubleshooting

| Problem | Likely cause | Fix |
|---|---|---|
| Pop-up: **"failed to start - is backend running?"** | The web page can't reach the backend. | Make sure Terminal 1 is running `python api.py` with no errors. |
| **"No camera found"** | Another app is using the camera, or permission was denied. | Close Zoom, Teams, or FaceTime. On macOS, allow Terminal or your code editor under **System Settings → Privacy & Security → Camera**. On Windows, check **Settings → Privacy & security → Camera**. |
| **MediaPipe error** or `eye_tracker_available: false` | Wrong Python version. | Run `python --version`. It must be **3.11**. Recreate your environment if needed. |
| `model_loaded: false` in the health check | The emotion model file `weights/emotion_cnn.pt` is missing or doesn't match the code. | Make sure the file exists. If you changed the model code, retrain it (see [Extending](docs/EXTENDING.md#retrain-the-emotion-model)). |
| **Transcript stays empty** / speech rate stays at 0 | Missing or invalid API key, no microphone permission, or no internet connection. | Check that `.env` is in the project's main folder and contains `ASSEMBLYAI_API_KEY=...`. Look in Terminal 1 for `✗ AssemblyAI upload error` messages. Allow microphone access for your terminal. |
| `RuntimeError: ASSEMBLYAI_API_KEY is missing` | The `.env` file wasn't found. | Create `.env` in the project's **main folder**, not inside `backend/`. |
| **Very slow first start** | The app is downloading its speech model (about 75 MB). | Wait for `✓ Whisper loaded (tiny model)` in Terminal 1. Later starts are faster. |
| **Eye contact is always low** | Bad lighting, or you moved during the first few seconds. | Face a light source and keep still at the start. Restart the session to recalibrate. |
| **"Q_table… not found"** message in Terminal 1 | The backend was started from a folder other than `backend/`. | Stop it with `Ctrl+C`, run `cd backend`, and run `python api.py` again. |

---

## Known Limitations and Future Improvements

**Current limitations**

- **No interview questions.** The app doesn't ask questions or evaluate *what* you say, only *how* you say it.
- **The final score is a snapshot.** It uses your stats at the moment you clicked stop, not averages over the session. One bad moment at the end can drag down your grade.
- **Expression is not the same as nervousness.** The model recognizes general facial expressions. Treating "sad" or "angry" as nervousness is only a rough stand-in, and a neutral face still adds up to 30% to the score.
- **Nervousness colors and alerts don't line up.** The nervousness alert appears at 25%, but the live stat doesn't turn yellow until 30%. So between 25% and 29%, you can see a nervousness alert while the stat is still green.
- **Possible preprocessing mismatch.** The emotion model was trained on images scaled to the range [−1, 1], but the app gives it images scaled to [0, 1]. This difference likely lowers its accuracy during live use.
- **Lighting and camera dependence.** Face and eye tracking work poorly in dim light or at sharp angles. Glasses can also affect eye tracking.
- **Transcript delay and cost.** Audio is processed in 3-second pieces, each sent to AssemblyAI separately. This adds a few seconds of delay and uses your AssemblyAI credits.
- **Multi-word fillers aren't detected.** Phrases like "you know" and "kind of" are in the filler list, but the current code only matches single words. [Extending: Detect multi-word filler phrases](docs/EXTENDING.md#detect-multi-word-filler-phrases) shows how to fix this.
- **The coaching model changes over time.** It keeps learning after every session, so its behavior changes the more it is used. Different users on the same computer share what it has learned.
- **Hard-coded settings.** The backend address and all thresholds are written into the code, not settings you can change in the app.
- **Errors are hidden.** Most errors during analysis are silently ignored, so a failing component only shows up as stats that stop updating.
- **Single user, single machine.** The backend runs one session at a time and isn't built to serve several users.
- **Leftover code.** `scripts/`, `backend/models/speech/assemblyai.py`, and `frontend/src/components/InterruptionAlert.js` are no longer used.

**Ideas for future improvements**

- Average the stats across the whole session (or chart them over time) for a fairer final report.
- Add a question bank with timed answers, so the app can run a full mock interview.
- Fix the image scaling mismatch and retrain or fine-tune the emotion model on interview-style footage.
- Detect multi-word filler phrases.
- Move thresholds and the backend address into a configuration file.
- Save session history so users can track their improvement over several practice runs.
- Switch to AssemblyAI's real-time streaming service (first attempted in `assemblyai.py`) to reduce transcript delay.
- Remove or archive the leftover code.

---

## For Developers

The technical details are in two separate guides:

- **[Technical Documentation](docs/TECHNICAL.md):** the architecture, project structure, backend API endpoints, how each of the four analysis models works, a reference table of every setting, and information about the training data and model files.
- **[Modifying and Extending Interview Coach](docs/EXTENDING.md):** step-by-step instructions for common changes, such as adjusting alert thresholds, adding a new coaching alert or stat, changing the scoring, adding filler words and phrases, retraining the emotion model, and resetting the coaching model.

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
- [OpenCV](https://opencv.org/): camera capture and face detection
- [PyTorch](https://pytorch.org/): emotion recognition model
- [Flask](https://flask.palletsprojects.com/) and [React](https://react.dev/): backend server and frontend web page
- FER-2013 facial expression dataset (Goodfellow et al., 2013, *"Challenges in Representation Learning: A Report on Three Machine Learning Contests"*): training data for the emotion model

---

## Acknowledgments

I would like to thank my ENGW 3302 peers, Dev Patel and Joyce Lee, and my instructor, Professor Alison Stephens, for their feedback during the review period. I would also like to thank my CS 4100 group members, Rohan Biju, Anna Higgins, and Julien Motaharian, for building Interview Coach with me.

I used Anthropic's Claude to help me re-explore and understand my codebase. I also used Claude to help resolve merge conflicts in the project's Git repository while I was updating the README.
