# Reproducibility package

Data and analysis code for the audio description (AD) editing study. The package
holds the study data and the code that derives the edit log and the contribution
scores from it. Generated outputs are not included; the scripts recreate them.

## Study design in brief

Participants edited an AI-generated AD draft for a short video. Each of five
videos has two drafts: one from the GenAD prompt and one from the Baseline prompt.

| Video | Folders | YouTube ID |
|---|---|---|
| Crispy Fritters | `video1` (GenAD), `video2` (Baseline) | `cNj3aOTYdQQ` |
| Potato Ball | `video3` (GenAD), `video4` (Baseline) | `nqXz8hhAYGo` |
| Tangled | `video5` (GenAD), `video6` (Baseline) | `JXnAd8bofTo` |
| Neuroscience | `video7` (GenAD), `video8` (Baseline) | `6qS83wD29PY` |
| Origami | `video9` (GenAD), `video10` (Baseline) | `djPgd1m6IMY` |

Odd-numbered folders are GenAD and even-numbered folders are Baseline.

## Data

| Path | Contents |
|---|---|
| `data/videoN/videoN_ai.json` | The AI draft: one record per clip (text, start time, duration, inline or extended playback). |
| `data/videoN/videoN_ha_K.json` | One participant's final AD after editing that draft. |
| `data/dialogue/` | Timestamped dialogue for the Tangled and Neuroscience videos, used to detect overlap between AD and speech. |
| `human_ad/` | ADs written from scratch, without an AI draft (Fritters and Potato Ball only). |
| `time.csv` | One row per session: participant number, participant ID, the draft the session started from, video, condition and completion time in minutes. The first row under the header describes the columns. Input to the contribution score. |
| `reviewed_labels/` | The final label for every edit, as analysed in the paper: deletion rationale (719), insertion content (118), text revision type (458), playback change (143) and start-time change (174). |
| `grid_results/best_contribution_merged.csv` | One row per session: participant number, participant ID, video, condition, completion time, and the contribution scores. The edit-log script reads it to select the 112 analysed sessions. |

Participant IDs are pseudonymous identifiers assigned by the study platform.

The video files are not redistributed. The steps that inspect video frames
(deletion and timing classification) need them: download each video and save it
as `data/videoN/<YouTube ID>.mp4` in the odd-numbered folder. The even-numbered
folder of each pair uses the same file.

## Setup

```
pip install -r requirements.txt
cp .env.example .env    # then add an OpenAI API key (classification steps only)
```

`ffmpeg` must be on the path for the steps that inspect video frames.

## Edit log

Run from this folder.

```
python extract_edit_actions.py
```

This matches every AI draft clip to the participant's final clips (time overlap
first, then text similarity) and writes one CSV per edit action to
`edit actions/`: `deleted`, `inserted`, `changed_text`, `playback_switch`,
`time_adjustment` and `untouched`. It is deterministic and needs no API key or
video files. Expected counts: 112 sessions, 2,179 matched pairs, 1,663 untouched,
719 deleted, 118 inserted, 458 changed text, 143 playback switches, 174 time
adjustments.

## Classifying the edits

Each script reads a CSV from `edit actions/` and writes a `*_classified.csv`
beside it. All accept `--sample N` to try a few rows first, and cache model
responses in `.cache_*/`.

| Script | Question | Needs |
|---|---|---|
| `classify_deletions.py` | Why was the clip deleted (not true, redundant with a kept clip, redundant with the audio, not useful)? | API key, videos |
| `classify_insertions.py` | What new information does an inserted clip add? | API key |
| `classify_text_revisions.py` | Was the text shortened, expanded, or rewritten (minor or major)? | API key |
| `analyze_playback_timing.py` | Why was the playback type or start time changed? | Playback part: nothing. Timing part: API key, videos |

These steps use a language model, so labels can differ slightly between runs.
The labels reported in the paper were reviewed by hand after classification
and are provided in `reviewed_labels/`. The scripts write to `edit actions/`,
so rerunning them does not overwrite the reviewed labels.

## Contribution score

`grid_search_contribution.py` computes the human contribution score for each
session from the draft and the final AD, and searches the weights of its
components.

```
python grid_search_contribution.py --data_dir ./data --time_csv time.csv
```

Its results for the reported weights are in
`grid_results/best_contribution_merged.csv`.
