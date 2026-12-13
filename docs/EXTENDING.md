# Modifying and Extending Interview Coach

This guide walks through the most common changes developers make to Interview Coach. Before you start, it helps to read the [Technical Documentation](TECHNICAL.md), which explains how the pieces fit together. To install and run the app, see the main [README](../README.md).

> After any change to a Python file, stop the backend (`Ctrl+C`) and run `python api.py` again. Changes to the React frontend reload in the browser automatically while `npm start` is running.

## Contents

- [Change when an alert appears](#change-when-an-alert-appears)
- [Change an alert's wording](#change-an-alerts-wording)
- [Add a new coaching alert](#add-a-new-coaching-alert)
- [Add a new stat to the live panel](#add-a-new-stat-to-the-live-panel)
- [Change the scoring on the results page](#change-the-scoring-on-the-results-page)
- [Add or remove filler words](#add-or-remove-filler-words)
- [Detect multi-word filler phrases](#detect-multi-word-filler-phrases)
- [Retrain the emotion model](#retrain-the-emotion-model)
- [Reset the reinforcement learning agent](#reset-the-reinforcement-learning-agent)

---

## Change when an alert appears

Edit the threshold constants at the top of `backend/api.py` (see the [Configuration Reference](TECHNICAL.md#configuration-reference)). For example, to make the "too fast" warning appear sooner:

```python
fast_talk_thresh = 190.0   # was 220.0
```

If you change `nerv_thresh` or `eye_thresh`, also update the matching color cutoff in `frontend/src/components/Stats.js`. Otherwise the live panel can stay green while an alert is showing for the same stat.

## Change an alert's wording

Edit the `message` strings in `initialize_issues_dict()` in `backend/api.py`.

## Add a new coaching alert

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

## Add a new stat to the live panel

1. Add the new key to the `stats` dictionary in `backend/api.py` and set it in `process_frame()`.
2. In `frontend/src/components/Webcam.js`, add the key to the object passed to `onStatsUpdate(...)`. Only the fields listed there reach the rest of the app.
3. In `frontend/src/components/Stats.js`, add a new `<div className="stat-item">` block, using `getColor()` for color coding.
4. If it should affect the final grade, update the formulas in `frontend/src/components/FinalScore.js`.

## Change the scoring on the results page

All of the score math is in the first few lines of `FinalScore()` in `frontend/src/components/FinalScore.js`. The tips are the conditional `<p>` elements under `{/* tips based on how you did */}`.

## Add or remove filler words

Filler words are listed in the `FILLER_WORDS` set near the top of `backend/models/speech/detection.py`:

```python
FILLER_WORDS = {
    'um', 'uh', 'hmm', 'mm', 'mhm', 'uh-huh', 'mm-hmm',
    'er', 'ah', 'like', 'you know', 'i mean', 'sort of',
    ...
}
```

To add a **single word**, add it to the set in lowercase, for example `'anyway'`. To stop counting a word, remove it.

Be careful with common words. Words like "so," "like," and "right" are often fillers, but they are also used normally ("I'd like to…"). The detector can't tell the difference, so every extra common word makes the filler score less accurate.

## Detect multi-word filler phrases

**Can multi-word phrases be added?** You can add them to the list, but in the current code they **will never be counted**. The set already contains phrases like `'you know'`, `'i mean'`, `'sort of'`, and `'kind of'`, but `extract_fillers_from_whisper()` splits the transcript into single words and checks each word on its own. A single word can never equal `"you know"`.

**How to make it work:** replace `extract_fillers_from_whisper()` in `backend/models/speech/detection.py` with the version below. It checks for multi-word phrases first, longest first, and then falls back to single words. It keeps the original rules: the same filler is counted at most 3 times in a row, and a chunk with more than 10 fillers is ignored.

```python
def extract_fillers_from_whisper(text):
    words = [w.strip('.,!?;:') for w in text.lower().split()]
    # multi-word fillers, longest first, e.g. [['you', 'know'], ['i', 'mean'], ...]
    phrases = sorted((f.split() for f in FILLER_WORDS if ' ' in f), key=len, reverse=True)

    fillers = []
    prev_filler = None
    consecutive_count = 0
    i = 0
    while i < len(words):
        match = None
        for phrase in phrases:
            if words[i:i + len(phrase)] == phrase:
                match = ' '.join(phrase)
                break
        if match is None and words[i] in FILLER_WORDS:
            match = words[i]

        if match:
            consecutive_count = consecutive_count + 1 if match == prev_filler else 1
            if consecutive_count <= 3:
                fillers.append(match)
            prev_filler = match
            i += len(match.split())
        else:
            prev_filler = None
            consecutive_count = 0
            i += 1

    if len(fillers) > 10:
        return []
    return fillers
```

After this change, you can add new phrases to `FILLER_WORDS` the same way as single words, for example `'you see'` or `'or whatever'`. A few things to keep in mind:

- Each phrase counts as **one** filler. The filler rate is still divided by the total number of words, so phrases affect the score less than their word count suggests.
- Phrases like "kind of" are often used normally ("what kind of role is this?"), so they increase false positives.
- Whisper's `initial_prompt` in `dual_transcribe_worker()` lists example fillers to encourage Whisper to keep them. If you add a phrase Whisper tends to drop, try adding it to that prompt too.

## Retrain the emotion model

`train.py` expects an `ImageFolder` layout (one subfolder per class), which `data/train/` already uses. Because it imports `classifier.py` directly, run it from its own folder:

```bash
cd backend/models/emotion
python train.py --data ../../../data/train --save ../../../weights/emotion_cnn.pt --epochs 20
```

Useful flags: `--epochs` (default 20), `--batch-size` (128), `--max-lr` (3e-3), `--val-split` (0.2), `--label-smoothing` (0.1). The script saves the model with the best validation loss and writes `labels.json` next to it.

> ⚠️ If you change the layers in `ConvNet`, retrain before running the app. `api.py` will fail to load the old `emotion_cnn.pt` weights into the new architecture.

> ⚠️ `train.py` normalizes images to the range [−1, 1], but `api.py` feeds the model images scaled to [0, 1]. If you retrain, consider making these match. See [Known Limitations](../README.md#known-limitations-and-future-improvements).

## Reset the reinforcement learning agent

Delete (or rename) `backend/Q_table_10000_0.999.pickle`. A fresh, empty table is created the next time you click **start interview** and is saved when you click **end & get score**.
