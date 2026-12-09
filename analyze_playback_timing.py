"""
analyze_playback_timing.py

Playback and timing adjustment analysis per
Playback_Timing_Adjustment_Analysis_Process (2026-08).

Part I — playback changes (edit actions/playback_switch.csv, n=143),
fully deterministic:
  extended->inline : removed_unnecessary_pause if the edited inline
                     interval has no meaningful overlap with dialogue or
                     another retained AD clip, else
                     unsupported_by_playback_constraints
  inline->extended : prevented_overlap if hypothetical inline playback at
                     the edited position would meaningfully overlap
                     dialogue or another retained AD clip, else
                     unsupported_by_playback_constraints

Part II — timing shifts (edit actions/time_adjustment.csv, n=174,
|shift| > 0.5 s), strict decision order:
  1. avoided_dialogue_overlap   (deterministic: old vs new overlap;
     material = reduction >= 0.5 s or to zero from >= MIN_OVERLAP)
  2. accommodated_text_revision (deterministic: text changed AND, for an
     inline clip, the old position fits the old text but NOT the revised
     text while the new position fits it — an actual placement
     constraint, not just rewording)
  3. resynchronized_with_visual_event (VLM: timestamped frames around the
     ORIGINAL vs EDITED position; label only when the verdict is EDITED)
  4. unsupported_timing_change  (residual; UNCERTAIN flags manual review)

Overlap intervals use actual temporal intersections with dialogue lines
(video5/6, video7/8 transcripts; music-only videos have none) and the
participant's other retained AD clips (inline clips occupy
[start, start+duration]; extended clips pause the video and are treated
as zero-width points). Durations are the actual TTS durations from the
session exports.

Outputs:
  edit actions/playback_classified.csv
  edit actions/timing_classified.csv
VLM responses cached in .cache_playback_timing/ (errors NOT cached);
frames shared in .cache_frames/.

Usage:
  python analyze_playback_timing.py --part playback           # no API calls
  python analyze_playback_timing.py --part timing --no-vlm    # steps 1-2 only
  python analyze_playback_timing.py --part timing             # + VLM residual
  python analyze_playback_timing.py                           # everything
"""

import argparse
import asyncio
import csv
import glob
import hashlib
import json
import os

from dotenv import load_dotenv
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm as atqdm

from edit_classifier import load_json, match_clips
from classify_deletions import (DATA_DIR, VIDEO_TOPIC, b64, extract_frame,
                                load_dialogue, video_duration, video_file)

BASE = os.path.dirname(os.path.abspath(__file__))
PB_CSV = os.path.join(BASE, "edit actions", "playback_switch.csv")
TS_CSV = os.path.join(BASE, "edit actions", "time_adjustment.csv")
PB_OUT = os.path.join(BASE, "edit actions", "playback_classified.csv")
TS_OUT = os.path.join(BASE, "edit actions", "timing_classified.csv")
CACHE_DIR = os.path.join(BASE, ".cache_playback_timing")

DEFAULT_MODEL = "gpt-5.6-sol"
PROMPT_VERSION = "pt-v1"
MAX_CONCURRENT = 8
MAX_ATTEMPTS = 3

MEANINGFUL_OVERLAP = 0.25   # seconds of intersection that counts as overlap
MIN_OVERLAP = 0.2           # old overlap that counts as "was overlapping"
MATERIAL_REDUCTION = 0.5    # seconds of overlap reduction that counts
FIT_TOLERANCE = 0.25        # slack when testing whether a duration fits a gap
FRAME_OFFSETS = (-4, -2, 0, 2, 4, 6)   # around each position, seconds

VLM_PROMPT = """You are evaluating whether a human editor changed the timing of an audio-description clip to better synchronize it with the visual event being described. The video is {topic}.

Audio-description text: "{text}"

You are given timestamped frames around the ORIGINAL position ({old_start:.1f}s) and around the EDITED position ({new_start:.1f}s). Audio-overlap and text-duration explanations have already been evaluated and ruled out. Your task is ONLY to judge visual synchronization: which timing position better aligns the description with the visual event it describes?

Return one of: ORIGINAL | EDITED | BOTH | NEITHER | UNCERTAIN
- ORIGINAL: the original timing aligns more clearly with the described event.
- EDITED: the edited timing aligns more clearly with the described event.
- BOTH: both positions reasonably align with the same visual event.
- NEITHER: neither position is well supported by the frames.
- UNCERTAIN: the evidence is insufficient or ambiguous.

Judge the visual event, not wording style. Return JSON:
{{"visual_alignment": "ORIGINAL|EDITED|BOTH|NEITHER|UNCERTAIN", "confidence": 0.0, "visual_evidence": "brief"}}"""

# ------------------------------------------------------------- session data

_sessions = {}


def session_pairs(video, user_id):
    """(matched pairs, final clips) for a session; pairs keyed by rounded
    human start + text for row joining."""
    key = (video, user_id)
    if key in _sessions:
        return _sessions[key]
    ai = sorted(load_json(os.path.join(DATA_DIR, video, f"{video}_ai.json")),
                key=lambda x: x["start_time"])
    for hf in sorted(glob.glob(os.path.join(DATA_DIR, video,
                                            f"{video}_ha_*.json"))):
        hu = load_json(hf)
        if hu and sorted(hu, key=lambda x: x["start_time"])[0][
                "user"]["$oid"] == user_id:
            hus = sorted(hu, key=lambda x: x["start_time"])
            matched, _, _ = match_clips(ai, hus)
            pairs = {}
            for i, j in matched:
                h = hus[j]
                pairs[(round(h["start_time"], 2),
                       h["description_text"].strip())] = (ai[i], h)
            _sessions[key] = (pairs, hus)
            return _sessions[key]
    raise FileNotFoundError(f"no final AD export for {video}/{user_id}")


def blocking_intervals(video, final_clips, exclude_clip):
    """Dialogue lines + other retained AD intervals (video time). Inline
    clips occupy [start, start+dur]; extended clips are zero-width."""
    blocks = [(s, e, "dialogue") for s, e, _ in load_dialogue(video)]
    for c in final_clips:
        if c is exclude_clip:
            continue
        s = c["start_time"]
        dur = c.get("duration") or 0
        if c.get("playback_type") == "inline":
            blocks.append((s, s + dur, "ad"))
        else:
            blocks.append((s, s, "ad"))
    return sorted(blocks)


def overlap_with(blocks, start, end, kind=None):
    total = 0.0
    ids = []
    for s, e, k in blocks:
        if kind and k != kind:
            continue
        ov = min(e, end) - max(s, start)
        if ov > 0:
            total += ov
            ids.append(f"{k}[{s:.1f}-{e:.1f}]")
    return total, ids


def gap_after(blocks, start, video_len):
    """Seconds from `start` until the next blocking interval begins."""
    nxt = min((s for s, e, _ in blocks if s > start), default=video_len)
    return nxt - start

# ------------------------------------------------------------- Part I

PB_FIELDS = ["row_id", "video", "condition", "user_id",
             "original_playback", "edited_playback", "original_start",
             "edited_start", "original_duration", "edited_ad_duration",
             "original_text", "edited_text", "playback_label",
             "dialogue_overlap_seconds", "other_ad_overlap_seconds",
             "available_gap_seconds", "overlapping_intervals",
             "reasoning_summary", "needs_manual_review"]


def analyze_playback():
    csv.field_size_limit(10_000_000)
    with open(PB_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    out = []
    for idx, r in enumerate(rows):
        pairs, finals = session_pairs(r["video"], r["user_id"])
        a, h = pairs[(round(float(r["start_time"]), 2), r["text"].strip())]
        old_pb, new_pb = r["direction"].split("->")
        start = h["start_time"]
        dur = h.get("duration") or 0
        end = start + dur
        blocks = blocking_intervals(r["video"], finals, h)
        dlg_ov, ids1 = overlap_with(blocks, start, end, "dialogue")
        ad_ov, ids2 = overlap_with(blocks, start, end, "ad")
        gap = gap_after(blocks, start, video_duration(video_file(r["video"])))
        overlapping = dlg_ov > MEANINGFUL_OVERLAP or ad_ov > MEANINGFUL_OVERLAP
        if new_pb == "inline":
            label = ("unsupported_by_playback_constraints" if overlapping
                     else "removed_unnecessary_pause")
            why = (f"inline interval [{start:.1f}-{end:.1f}] overlaps "
                   f"dialogue {dlg_ov:.2f}s / AD {ad_ov:.2f}s"
                   if overlapping else
                   f"the edited description fits inline ({dur:.1f}s into a "
                   f"{gap:.1f}s gap) without overlapping dialogue or "
                   f"another retained clip")
        else:
            label = ("prevented_overlap" if overlapping
                     else "unsupported_by_playback_constraints")
            why = (f"inline playback at [{start:.1f}-{end:.1f}] would "
                   f"overlap dialogue {dlg_ov:.2f}s / AD {ad_ov:.2f}s"
                   if overlapping else
                   f"inline playback would already fit ({dur:.1f}s into a "
                   f"{gap:.1f}s gap); the change is not explained by "
                   f"playback constraints")
        near = abs(max(dlg_ov, ad_ov) - MEANINGFUL_OVERLAP) < 0.1
        out.append({
            "row_id": f"pb_{idx+1:03d}", "video": r["video"],
            "condition": r["condition"], "user_id": r["user_id"],
            "original_playback": old_pb, "edited_playback": new_pb,
            "original_start": round(a["start_time"], 2),
            "edited_start": round(start, 2),
            "original_duration": round(a.get("duration") or 0, 2),
            "edited_ad_duration": round(dur, 2),
            "original_text": a["description_text"].strip(),
            "edited_text": h["description_text"].strip(),
            "playback_label": label,
            "dialogue_overlap_seconds": round(dlg_ov, 2),
            "other_ad_overlap_seconds": round(ad_ov, 2),
            "available_gap_seconds": round(gap, 2),
            "overlapping_intervals": " ".join(ids1 + ids2),
            "reasoning_summary": why,
            "needs_manual_review": int(near),
        })
    with open(PB_OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PB_FIELDS)
        w.writeheader()
        w.writerows(out)
    print(f"Wrote {PB_OUT} ({len(out)} rows)")
    for cond in ("GenAD", "Baseline"):
        sub = [o for o in out if o["condition"] == cond]
        if not sub:
            continue
        print(f"{cond} (n={len(sub)}):")
        for lab in ("removed_unnecessary_pause", "prevented_overlap",
                    "unsupported_by_playback_constraints"):
            n = sum(o["playback_label"] == lab for o in sub)
            print(f"  {lab:36s} {n:3d} ({n/len(sub):5.1%})")
    print(f"needs_manual_review (near-threshold): "
          f"{sum(o['needs_manual_review'] for o in out)}")
    return out

# ------------------------------------------------------------- Part II

TS_FIELDS = ["row_id", "video", "condition", "user_id", "original_start",
             "edited_start", "shift_seconds", "original_duration",
             "edited_ad_duration", "playback_type", "original_text",
             "edited_text", "timing_label",
             "old_dialogue_overlap_seconds", "new_dialogue_overlap_seconds",
             "old_available_gap_seconds", "new_available_gap_seconds",
             "text_changed", "visual_alignment", "vlm_confidence",
             "visual_evidence", "reasoning_summary", "needs_manual_review"]


def timing_deterministic():
    csv.field_size_limit(10_000_000)
    with open(TS_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    out = []
    for idx, r in enumerate(rows):
        pairs, finals = session_pairs(r["video"], r["user_id"])
        a, h = pairs[(round(float(r["new_start_time"]), 2), r["text"].strip())]
        old_s, new_s = a["start_time"], h["start_time"]
        old_d = a.get("duration") or 0
        new_d = h.get("duration") or 0
        blocks = blocking_intervals(r["video"], finals, h)
        vlen = video_duration(video_file(r["video"]))
        old_dlg, _ = overlap_with(blocks, old_s, old_s + new_d, "dialogue")
        new_dlg, _ = overlap_with(blocks, new_s, new_s + new_d, "dialogue")
        old_gap = gap_after(blocks, old_s, vlen)
        new_gap = gap_after(blocks, new_s, vlen)
        txt_changed = (a["description_text"].strip()
                       != h["description_text"].strip())
        row = {
            "row_id": f"ts_{idx+1:03d}", "video": r["video"],
            "condition": r["condition"], "user_id": r["user_id"],
            "original_start": round(old_s, 2), "edited_start": round(new_s, 2),
            "shift_seconds": round(new_s - old_s, 2),
            "original_duration": round(old_d, 2),
            "edited_ad_duration": round(new_d, 2),
            "playback_type": h.get("playback_type", ""),
            "original_text": a["description_text"].strip(),
            "edited_text": h["description_text"].strip(),
            "old_dialogue_overlap_seconds": round(old_dlg, 2),
            "new_dialogue_overlap_seconds": round(new_dlg, 2),
            "old_available_gap_seconds": round(old_gap, 2),
            "new_available_gap_seconds": round(new_gap, 2),
            "text_changed": int(txt_changed),
            "visual_alignment": "", "vlm_confidence": "",
            "visual_evidence": "", "needs_manual_review": 0,
        }
        reduction = old_dlg - new_dlg
        if reduction >= MATERIAL_REDUCTION or (
                new_dlg == 0 and old_dlg >= MIN_OVERLAP):
            row["timing_label"] = "avoided_dialogue_overlap"
            row["reasoning_summary"] = (
                f"dialogue overlap {old_dlg:.2f}s at the original position "
                f"-> {new_dlg:.2f}s at the edited position")
        elif (txt_changed and h.get("playback_type") == "inline"
              and old_gap + FIT_TOLERANCE >= old_d
              and old_gap + FIT_TOLERANCE < new_d
              and new_gap + FIT_TOLERANCE >= new_d):
            row["timing_label"] = "accommodated_text_revision"
            row["reasoning_summary"] = (
                f"the old position fit the original {old_d:.1f}s text but "
                f"not the revised {new_d:.1f}s text (gap {old_gap:.1f}s); "
                f"the new position fits (gap {new_gap:.1f}s)")
        else:
            row["timing_label"] = ""       # residual -> VLM
            row["reasoning_summary"] = ""
        out.append(row)
    return out


async def vlm_residual(rows, model):
    os.makedirs(CACHE_DIR, exist_ok=True)
    load_dotenv()
    client = AsyncOpenAI()
    sem = asyncio.Semaphore(MAX_CONCURRENT)

    async def adjudicate(row):
        key = hashlib.sha256("::".join(
            [model, PROMPT_VERSION, row["video"], row["user_id"],
             str(row["original_start"]), str(row["edited_start"]),
             row["edited_text"]]).encode()).hexdigest()
        cpath = os.path.join(CACHE_DIR, key + ".json")
        if os.path.exists(cpath):
            with open(cpath) as f:
                cached = json.load(f)
            if "error" not in cached:
                return row, cached
        content = [{"type": "text", "text": VLM_PROMPT.format(
            topic=VIDEO_TOPIC[row["video"]], text=row["edited_text"],
            old_start=row["original_start"], new_start=row["edited_start"])}]
        for tag, base in (("ORIGINAL", row["original_start"]),
                          ("EDITED", row["edited_start"])):
            for off in FRAME_OFFSETS:
                t = base + off
                fp = await asyncio.to_thread(extract_frame, row["video"], t)
                if fp:
                    content.append({"type": "text",
                                    "text": f"{tag} position, frame t={max(t,0):.1f}s"})
                    content.append({"type": "image_url", "image_url": {
                        "url": f"data:image/jpeg;base64,{b64(fp)}"}})
        last_err = None
        for attempt in range(MAX_ATTEMPTS):
            try:
                async with sem:
                    resp = await client.chat.completions.create(
                        model=model,
                        messages=[{"role": "user", "content": content}],
                        max_completion_tokens=2000,
                        response_format={"type": "json_object"},
                    )
                p = json.loads(resp.choices[0].message.content.strip())
                va = str(p.get("visual_alignment", "")).upper().strip()
                if va not in ("ORIGINAL", "EDITED", "BOTH", "NEITHER",
                              "UNCERTAIN"):
                    raise ValueError(f"bad visual_alignment {va!r}")
                conf = p.get("confidence")
                if not isinstance(conf, (int, float)) or not 0 <= conf <= 1:
                    raise ValueError(f"bad confidence {conf!r}")
                res = {"visual_alignment": va,
                       "vlm_confidence": round(float(conf), 2),
                       "visual_evidence": str(p.get("visual_evidence",
                                                    "")).strip()}
                with open(cpath, "w") as f:
                    json.dump(res, f)
                return row, res
            except Exception as e:  # noqa: BLE001 - record and retry
                last_err = e
                await asyncio.sleep(2 * (attempt + 1))
        return row, {"error": f"{type(last_err).__name__}: {last_err}"}

    results = []
    for coro in atqdm.as_completed([adjudicate(r) for r in rows]):
        results.append(await coro)
    for row, res in results:
        if "error" in res:
            row["timing_label"] = "unsupported_timing_change"
            row["reasoning_summary"] = f"VLM error: {res['error']}"
            row["needs_manual_review"] = 1
            continue
        row.update(res)
        if res["visual_alignment"] == "EDITED":
            row["timing_label"] = "resynchronized_with_visual_event"
            row["reasoning_summary"] = (
                "audio and duration constraints do not explain the shift; "
                "the edited position aligns more closely with the described "
                "visual event")
        else:
            row["timing_label"] = "unsupported_timing_change"
            row["reasoning_summary"] = (
                f"not explained by dialogue, text revision, or improved "
                f"visual alignment (VLM verdict: {res['visual_alignment']})")
            if res["visual_alignment"] == "UNCERTAIN":
                row["needs_manual_review"] = 1


def print_timing_summary(rows):
    for cond in ("GenAD", "Baseline"):
        sub = [r for r in rows if r["condition"] == cond]
        if not sub:
            continue
        print(f"{cond} (n={len(sub)}):")
        for lab in ("avoided_dialogue_overlap", "accommodated_text_revision",
                    "resynchronized_with_visual_event",
                    "unsupported_timing_change", ""):
            n = sum(r["timing_label"] == lab for r in sub)
            if n:
                print(f"  {lab or '(pending VLM)':34s} {n:3d} "
                      f"({n/len(sub):5.1%})")
    nmr = sum(r["needs_manual_review"] for r in rows)
    print(f"needs_manual_review: {nmr}")


async def main_async(args):
    if args.part in ("playback", "all"):
        print("=== Part I: playback adjustment (deterministic) ===")
        analyze_playback()
    if args.part in ("timing", "all"):
        print("\n=== Part II: timing adjustment ===")
        rows = timing_deterministic()
        residual = [r for r in rows if not r["timing_label"]]
        print(f"deterministic: {len(rows)-len(residual)} labeled, "
              f"{len(residual)} residual for VLM")
        if args.sample:
            residual = residual[: args.sample]
        if not args.no_vlm and residual:
            await vlm_residual(residual, args.model)
        with open(TS_OUT, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=TS_FIELDS)
            w.writeheader()
            w.writerows(rows)
        print(f"Wrote {TS_OUT} ({len(rows)} rows)")
        print_timing_summary(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=("playback", "timing", "all"),
                   default="all")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--sample", type=int, default=0,
                   help="limit VLM adjudication to N residual rows")
    p.add_argument("--no-vlm", action="store_true",
                   help="deterministic steps only; residual left pending")
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
