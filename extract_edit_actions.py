"""
extract_edit_actions.py

Fresh rebuild (2026-08-07) of the edit-action classification from the raw
session exports, after the v3 output files were deleted.

For every session in the MDCI analysis population (the 112 sessions with a
contribution score in grid_results/best_contribution_merged.csv), each AI
draft clip is matched to the participant's final AD clips with the same
two-pass matcher used everywhere else in the pipeline
(edit_classifier.match_clips: time overlap first, then TF-IDF similarity
>= 0.15). Every clip that was touched in any way is then classified into:

  deleted          - AI clip with no counterpart in the final AD
  inserted         - final-AD clip with no counterpart in the AI draft
  changed_text     - matched pair whose description text differs
  playback_switch  - matched pair whose playback_type differs
                     (direction recorded, e.g. extended->inline)
  time_adjustment  - matched pair whose start_time moved > 0.5 s

The last three are not mutually exclusive: one matched clip can appear in
several files. Untouched clips (verbatim text, same playback type, moved
<= 0.5 s) are excluded.

Outputs one CSV per category in "edit actions/".

Usage: python extract_edit_actions.py
"""

import csv
import glob
import os

from edit_classifier import load_json, match_clips

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data")
MERGED_SCORES = os.path.join(BASE, "grid_results", "best_contribution_merged.csv")
OUT_DIR = os.path.join(BASE, "edit actions")

TIME_SHIFT_THRESHOLD = 0.5  # seconds


def included_sessions():
    with open(MERGED_SCORES, newline="") as f:
        return {
            (r["video_key"].strip(), r["ID"].strip())
            for r in csv.DictReader(f)
            if r["AI_attribution"].strip()
        }


def cond_of(video):
    return "GenAD" if int(video.replace("video", "")) % 2 == 1 else "Baseline"


def clip_cols(c):
    return {
        "start_time": round(c["start_time"], 2),
        "duration": round(c.get("duration") or 0, 2),
        "playback_type": c.get("playback_type", ""),
        "text": c["description_text"].strip(),
    }


def main():
    sessions = included_sessions()
    rows = {k: [] for k in
            ("deleted", "inserted", "changed_text", "playback_switch",
             "time_adjustment", "untouched")}
    n_sessions = n_matched = n_unchanged = 0

    video_folders = sorted(
        glob.glob(os.path.join(DATA_DIR, "video*")),
        key=lambda x: int(os.path.basename(x).replace("video", "")),
    )
    for vd in video_folders:
        video = os.path.basename(vd)
        ai_file = os.path.join(vd, f"{video}_ai.json")
        if not os.path.exists(ai_file):
            continue
        ai_sorted = sorted(load_json(ai_file), key=lambda x: x["start_time"])
        condition = cond_of(video)

        seen = set()
        for hf in sorted(glob.glob(os.path.join(vd, f"{video}_ha_*.json"))):
            hu = load_json(hf)
            if not hu:
                continue
            hu_sorted = sorted(hu, key=lambda x: x["start_time"])
            user_id = hu_sorted[0]["user"]["$oid"]
            if (video, user_id) not in sessions or user_id in seen:
                continue
            seen.add(user_id)
            n_sessions += 1

            matched, deleted, inserted = match_clips(ai_sorted, hu_sorted)
            n_matched += len(matched)
            base = {"video": video, "condition": condition, "user_id": user_id}

            for i in deleted:
                rows["deleted"].append({**base, **clip_cols(ai_sorted[i])})
            for j in inserted:
                rows["inserted"].append({**base, **clip_cols(hu_sorted[j])})

            for i, j in matched:
                a, h = ai_sorted[i], hu_sorted[j]
                ai_t = a["description_text"].strip()
                hu_t = h["description_text"].strip()
                shift = h["start_time"] - a["start_time"]
                pb = a.get("playback_type") != h.get("playback_type")
                ts = abs(shift) > TIME_SHIFT_THRESHOLD
                txt = ai_t != hu_t

                if txt:
                    rows["changed_text"].append({
                        **base,
                        "ai_start_time": round(a["start_time"], 2),
                        "hu_start_time": round(h["start_time"], 2),
                        "ai_text": ai_t,
                        "hu_text": hu_t,
                    })
                if pb:
                    rows["playback_switch"].append({
                        **base,
                        "start_time": round(h["start_time"], 2),
                        "direction": f"{a.get('playback_type')}->{h.get('playback_type')}",
                        "ad_duration": round(h.get("duration") or 0, 2),
                        "text": hu_t,
                    })
                if ts:
                    rows["time_adjustment"].append({
                        **base,
                        "old_start_time": round(a["start_time"], 2),
                        "new_start_time": round(h["start_time"], 2),
                        "shift": round(shift, 2),
                        "text": hu_t,
                    })
                if not (txt or pb or ts):
                    n_unchanged += 1
                    rows["untouched"].append({**base, **clip_cols(h)})

    os.makedirs(OUT_DIR, exist_ok=True)
    for name, rs in rows.items():
        path = os.path.join(OUT_DIR, f"{name}.csv")
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0].keys()))
            w.writeheader()
            w.writerows(rs)
        print(f"{path}: {len(rs)} rows")

    print(f"\n{n_sessions} sessions; {n_matched} matched pairs, "
          f"{n_unchanged} untouched in every dimension.")
    for name, rs in rows.items():
        by_cond = {"GenAD": 0, "Baseline": 0}
        for r in rs:
            by_cond[r["condition"]] += 1
        print(f"  {name}: {len(rs)} (GenAD {by_cond['GenAD']} / Baseline {by_cond['Baseline']})")


if __name__ == "__main__":
    main()
