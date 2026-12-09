"""
classify_deletions.py

Why did the human editor delete each AI-generated AD clip? Implements
Deletion_Classification_Implementation_Spec (2026-08): four-category
decision tree judged from multimodal evidence, NOT text alone.

  not_true                 - contradicted by / unsupported in the video
  redundant_with_kept_clip - conveyed by a retained AD clip (semantic)
  redundant_with_audio     - conveyed by the soundtrack
  not_useful               - true and unique, but low-value (last resort)

Evidence per deleted clip (all 719 rows of edit actions/deleted.csv):
  - >=10 frames sampled before the clip span, frames during, >=10 after
    (512px, ffmpeg; cached/shared in .cache_frames —
    even-numbered videos use their odd pair's mp4, same footage)
  - timestamped dialogue transcript around the span (video5/6, video7/8)
    or the video's audio profile (music-only / narration videos)
  - retained-AD window from the participant's FINAL track: overlapping
    clips + 5 nearest before/after, with instruction to use the nearest 3
    by default and set expanded_window when the outer clips were needed

Output: edit actions/deleted_classified.csv (spec CSV schema + originals).
LLM responses cached in .cache_deletion_classification/ (errors NOT
cached). gpt-5.6-sol; decision-tree consistency is enforced on the JSON
(e.g. not_true requires visual_supported=false) with retries.

Usage:
  python classify_deletions.py --dry-run      # prompts + frame plan only
  python classify_deletions.py --sample 3
  python classify_deletions.py
"""

import argparse
import asyncio
import base64
import csv
import glob
import hashlib
import json
import os
import subprocess

from dotenv import load_dotenv
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm as atqdm

from edit_classifier import load_json

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data")
IN_CSV = os.path.join(BASE, "edit actions", "deleted.csv")
OUT_CSV = os.path.join(BASE, "edit actions", "deleted_classified.csv")
CACHE_DIR = os.path.join(BASE, ".cache_deletion_classification")
FRAMES_DIR = os.path.join(BASE, ".cache_frames")

DEFAULT_MODEL = "gpt-5.6-sol"
PROMPT_VERSION = "del-v1"
MAX_CONCURRENT = 8
MAX_ATTEMPTS = 3

N_BEFORE = 10
N_AFTER = 10
CTX_WINDOW = 12.0   # seconds sampled on each side of the clip span
TRANSCRIPT_PAD = 20.0

LABELS = ("not_true", "redundant_with_kept_clip", "redundant_with_audio",
          "not_useful")

VIDEO_TOPIC = {
    "video1": "a cabbage-fritter cooking tutorial",
    "video2": "a cabbage-fritter cooking tutorial",
    "video3": "a potato-ball cooking tutorial",
    "video4": "a potato-ball cooking tutorial",
    "video5": "a scene from the animated film Tangled",
    "video6": "a scene from the animated film Tangled",
    "video7": "a whiteboard neuroscience explainer",
    "video8": "a whiteboard neuroscience explainer",
    "video9": "an origami fish folding tutorial",
    "video10": "an origami fish folding tutorial",
}
AUDIO_PROFILE = {
    "video1": "background music only; no spoken narration (recipe steps and quantities appear as on-screen text)",
    "video2": "background music only; no spoken narration (recipe steps and quantities appear as on-screen text)",
    "video3": "background music only; no spoken narration (recipe steps and quantities appear as on-screen text)",
    "video4": "background music only; no spoken narration (recipe steps and quantities appear as on-screen text)",
    "video5": "character dialogue and sound effects (screams, thuds, music); no narrator",
    "video6": "character dialogue and sound effects (screams, thuds, music); no narrator",
    "video7": "continuous spoken narration that explains the content being drawn",
    "video8": "continuous spoken narration that explains the content being drawn",
    "video9": "background music only; no spoken narration",
    "video10": "background music only; no spoken narration",
}
DIALOGUE_FILE = {
    "video5": "video5_6_dialogue_with_text.json",
    "video6": "video5_6_dialogue_with_text.json",
    "video7": "video7_8_dialogue_with_text.json",
    "video8": "video7_8_dialogue_with_text.json",
}

PROMPT = """You are classifying why a human editor deleted an AI-generated audio-description clip from {topic}.

DELETED AD CLIP (span {span}): "{deleted_text}"

The video's overall soundtrack: {audio_profile}.

TRANSCRIPT around the deletion (timestamped; empty means no speech in this window):
{transcript}

RETAINED AD CONTEXT — the editor's final description track near the deletion (verbatim, with timestamps; OVERLAP = clip overlaps the deleted span; -n/+n = n-th nearest kept clip before/after):
{kept_context}

You are also given video frames sampled BEFORE the deleted span, DURING it, and AFTER it (each labeled with its timestamp). Visual events may not align exactly with the AD timing — use the before/after frames, not just the during frames.

Your task: assign ONE primary deletion reason.

CATEGORIES

not_true — The deleted description contains information that is factually incorrect or unsupported by the video (wrong person/object, an action that does not occur, incorrect attribute/state/expression/spatial relation, or mistimed enough that the visual evidence does not support it). Judge ONLY from the frames; do not infer inaccuracy from the text alone.

redundant_with_kept_clip — Another AD clip retained in the edited version already conveys the same substantive information. Judge semantic equivalence, not wording overlap. Compare primarily against the OVERLAP clips and the 3 nearest kept clips on each side; consult the -4/-5/+4/+5 clips only if the event extends beyond the default window (and then set expanded_window=true).

redundant_with_audio — The soundtrack (dialogue, narration, sound effects, other audible information) already sufficiently conveys the information. Only choose this if the transcript/audio profile above could actually communicate it.

not_useful — Visually supported, not redundant with kept AD or audio, but contributes little to understanding the action, characters, setting, or narrative — an editor could reasonably drop it given limited description time. Use ONLY after ruling out the other three; not a catch-all.

DECISION ORDER
1. Is the deleted description visually supported (frames before/during/after)? If not -> not_true.
2. If supported: does a retained AD clip already convey it? If yes -> redundant_with_kept_clip.
3. If not: does the audio already convey it? If yes -> redundant_with_audio.
4. Otherwise, if it is low-value in context -> not_useful.

Set needs_manual_review=true when: the deleted text is fragmentary or unclear; visual evidence is ambiguous or the relevant action falls outside the frame window; transcript alignment is uncertain; multiple reasons are similarly plausible; or usefulness requires broad narrative context.

RETURN STRICT JSON:
{{
"primary_label": "not_true|redundant_with_kept_clip|redundant_with_audio|not_useful",
"alternative_label": "",
"confidence": 0.0,
"visual_supported": true,
"redundant_with_kept_clip": false,
"redundant_with_audio": false,
"useful_if_unique": true,
"expanded_window": false,
"visual_evidence": "what the frames show, one sentence",
"kept_clip_evidence": "the retained clip(s) considered and why they do/don't cover it, one sentence",
"audio_evidence": "what the audio conveys here, one sentence",
"reasoning_summary": "brief",
"needs_manual_review": false
}}"""

# ---------------------------------------------------------------- video utils

_video_files, _video_durs = {}, {}


def video_file(video):
    if video not in _video_files:
        n = int(video.replace("video", ""))
        pair = f"video{n - 1 if n % 2 == 0 else n}"
        hits = (glob.glob(os.path.join(DATA_DIR, video, "*.mp4"))
                or glob.glob(os.path.join(DATA_DIR, pair, "*.mp4")))
        _video_files[video] = hits[0] if hits else None
    return _video_files[video]


def video_duration(path):
    if path not in _video_durs:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", path], capture_output=True, text=True)
        _video_durs[path] = float(out.stdout.strip())
    return _video_durs[path]


def extract_frame(video, t):
    path = video_file(video)
    if not path:
        return None
    t = max(0.0, min(float(t), video_duration(path) - 0.5))
    out = os.path.join(FRAMES_DIR, f"{video}_{t:.2f}.jpg")
    if not os.path.exists(out):
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.2f}", "-i", path,
             "-frames:v", "1", "-vf", "scale=512:-2", "-q:v", "6", out],
            check=False)
    return out if os.path.exists(out) else None


def frame_plan(start, end, vid_len):
    """(timestamp, phase) list: >=10 before, 3-5 during, >=10 after."""
    plan = []
    lo = max(0.0, start - CTX_WINDOW)
    if start > 0.5:
        step = (start - lo) / N_BEFORE
        plan += [(lo + i * step, "BEFORE") for i in range(N_BEFORE)]
    dur = max(end - start, 0.0)
    n_during = 5 if dur > 8 else 3
    if dur < 0.2:
        plan += [(start, "DURING")]
    else:
        plan += [(start + dur * i / (n_during - 1), "DURING")
                 for i in range(n_during)]
    hi = min(vid_len, end + CTX_WINDOW)
    if hi > end + 0.5:
        step = (hi - end) / N_AFTER
        plan += [(end + (i + 1) * step, "AFTER") for i in range(N_AFTER)]
    seen, out = set(), []
    for t, ph in plan:
        key = round(t, 2)
        if key not in seen:
            seen.add(key)
            out.append((t, ph))
    return out

# ---------------------------------------------------------------- contexts


def load_dialogue(video):
    f = DIALOGUE_FILE.get(video)
    if not f:
        return []
    return [(d["dialog_start_time"], d["dialog_end_time"],
             d["dialog_text"].strip())
            for d in load_json(os.path.join(DATA_DIR, "dialogue", f))]


def transcript_block(dlg, start, end):
    lines = [f"[{s:.1f}-{e:.1f}] {t}" for s, e, t in dlg
             if e >= start - TRANSCRIPT_PAD and s <= end + TRANSCRIPT_PAD]
    return "\n".join(lines) if lines else "(no speech in this window)"


def kept_context_block(final_clips, start, end):
    """Overlapping kept clips + 5 nearest before/after, rank-labeled."""
    entries = []
    for c in final_clips:
        cs = c["start_time"]
        ce = c.get("end_time", cs + (c.get("duration") or 0))
        txt = c["description_text"].strip()
        if min(ce, end) - max(cs, start) > 0:
            entries.append((cs, "OVERLAP", ce, txt))
    before = sorted((c for c in final_clips
                     if c["start_time"] < start), key=lambda c: -c["start_time"])
    after = sorted((c for c in final_clips
                    if c["start_time"] >= start), key=lambda c: c["start_time"])
    for rank, c in enumerate(before[:5], 1):
        cs = c["start_time"]
        ce = c.get("end_time", cs + (c.get("duration") or 0))
        entries.append((cs, f"-{rank}", ce, c["description_text"].strip()))
    for rank, c in enumerate(after[:5], 1):
        cs = c["start_time"]
        ce = c.get("end_time", cs + (c.get("duration") or 0))
        entries.append((cs, f"+{rank}", ce, c["description_text"].strip()))
    dedup, seen = [], set()
    for cs, tag, ce, txt in sorted(entries, key=lambda x: x[0]):
        key = (round(cs, 2), txt)
        if key in seen:
            continue
        seen.add(key)
        dedup.append(f"({tag}) [{cs:.1f}-{ce:.1f}] {txt}")
    return "\n".join(dedup) if dedup else "(the editor kept no clips near this deletion)"

# ---------------------------------------------------------------- validation


def validate(payload):
    out = {}
    lab = str(payload.get("primary_label", "")).strip()
    if lab not in LABELS:
        raise ValueError(f"bad primary_label {lab!r}")
    out["deletion_label"] = lab
    alt = str(payload.get("alternative_label", "") or "").strip()
    if alt and alt not in LABELS:
        raise ValueError(f"bad alternative_label {alt!r}")
    out["alternative_label"] = alt
    conf = payload.get("confidence")
    if not isinstance(conf, (int, float)) or not 0 <= conf <= 1:
        raise ValueError(f"bad confidence {conf!r}")
    out["confidence"] = round(float(conf), 2)
    for f in ("visual_supported", "redundant_with_kept_clip",
              "redundant_with_audio", "useful_if_unique", "expanded_window",
              "needs_manual_review"):
        v = payload.get(f)
        if v not in (True, False, 0, 1):
            raise ValueError(f"{f}={v!r} not boolean")
        out[f] = int(bool(v))
    for f in ("visual_evidence", "kept_clip_evidence", "audio_evidence",
              "reasoning_summary"):
        out[f] = str(payload.get(f, "")).strip()
    # decision-tree consistency
    if lab == "not_true" and out["visual_supported"]:
        raise ValueError("not_true requires visual_supported=false")
    if lab != "not_true" and not out["visual_supported"]:
        raise ValueError("visual_supported=false requires not_true")
    if lab == "redundant_with_kept_clip" and not out["redundant_with_kept_clip"]:
        raise ValueError("label/flag mismatch: redundant_with_kept_clip")
    if lab == "redundant_with_audio" and not out["redundant_with_audio"]:
        raise ValueError("label/flag mismatch: redundant_with_audio")
    if lab == "not_useful" and (out["redundant_with_kept_clip"]
                                or out["redundant_with_audio"]):
        raise ValueError("not_useful requires both redundancy flags false")
    return out

# ---------------------------------------------------------------- classify


def b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


async def classify_one(client, sem, model, row_id, row, prompt, frames):
    key = hashlib.sha256("::".join(
        [model, PROMPT_VERSION, row["video"], row["user_id"],
         row["start_time"], row["text"]]).encode()).hexdigest()
    cpath = os.path.join(CACHE_DIR, key + ".json")
    if os.path.exists(cpath):
        with open(cpath) as f:
            cached = json.load(f)
        if "error" not in cached:
            return cached

    content = [{"type": "text", "text": prompt}]
    for t, phase, fpath in frames:
        content.append({"type": "text", "text": f"frame t={t:.2f}s ({phase})"})
        content.append({"type": "image_url", "image_url": {
            "url": f"data:image/jpeg;base64,{b64(fpath)}"}})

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
            out = validate(json.loads(resp.choices[0].message.content.strip()))
            with open(cpath, "w") as f:
                json.dump(out, f)
            return out
        except Exception as e:  # noqa: BLE001 - record and retry
            last_err = e
            await asyncio.sleep(2 * (attempt + 1))
    return {"error": f"{type(last_err).__name__}: {last_err}"}

# ---------------------------------------------------------------- recheck

RECHECK_PROMPT_VERSION = "del-v2-recheck"

RECHECK_PROMPT = """A novice audio describer, editing an AI-drafted audio description (AD) track for {topic}, DELETED the clip below. Earlier analysis established that the description is visually TRUE (supported by the frames) and NOT redundant with the retained AD or the soundtrack. The remaining question is whether the deletion has a content rationale at all.

DELETED AD CLIP (span {span}): "{deleted_text}"

The video's overall soundtrack: {audio_profile}.

TRANSCRIPT around the deletion:
{transcript}

RETAINED AD CONTEXT (the editor's final track near the deletion):
{kept_context}

You are also given timestamped frames from before, during, and after the clip span.

Decide between exactly TWO verdicts:

not_useful - the information genuinely contributes little to understanding the action, characters, setting, or narrative (incidental or low-priority detail); an editor could reasonably drop it given limited description time.

deleted_without_rationale - the information is true, unique, AND useful (a sighted viewer gets meaningful content from it that a blind viewer now misses); the deletion is not explained by content quality. Such deletions typically reflect style preference, effort saving, or accident rather than a content judgment.

Weigh what a blind viewer LOSES: if the deleted clip carried a visible event, identity, or state that nothing else in the final track or audio conveys, and that content matters to following the video, choose deleted_without_rationale.

RETURN STRICT JSON:
{{"verdict": "not_useful|deleted_without_rationale", "what_is_lost": "one sentence: what a blind viewer misses", "reasoning": "brief", "confidence": "high|medium|low"}}"""


async def recheck_async(args):
    """Re-adjudicate final not_useful rows: genuinely low-value vs deleted
    without a content rationale. Updates deleted_classified_reviewed.csv in
    place (backup kept); all other labels untouched."""
    csv.field_size_limit(10_000_000)
    reviewed_csv = os.path.join(BASE, "edit actions",
                                "deleted_classified_reviewed.csv")
    with open(reviewed_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    backup = reviewed_csv.replace(".csv", "_pre_recheck_backup.csv")
    if not os.path.exists(backup):
        with open(backup, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"Backup written: {backup}")

    targets = [r for r in rows if r["deletion_label"] == "not_useful"]
    print(f"{len(targets)} not_useful rows to recheck")
    if args.sample:
        targets = targets[: args.sample]

    finals = {}
    for r in targets:
        sess = (r["video"], r["user_id"])
        if sess in finals:
            continue
        for hf in sorted(glob.glob(os.path.join(
                DATA_DIR, r["video"], f"{r['video']}_ha_*.json"))):
            hu = load_json(hf)
            if hu and sorted(hu, key=lambda x: x["start_time"])[0][
                    "user"]["$oid"] == r["user_id"]:
                finals[sess] = sorted(hu, key=lambda x: x["start_time"])
                break
    dialogues = {v: load_dialogue(v) for v in {r["video"] for r in targets}}

    os.makedirs(CACHE_DIR, exist_ok=True)
    load_dotenv()
    client = AsyncOpenAI()
    sem = asyncio.Semaphore(MAX_CONCURRENT)

    async def task(r):
        s = float(r["start_time"])
        e = s + float(r["duration"] or 0)
        key = hashlib.sha256("::".join(
            [args.model, RECHECK_PROMPT_VERSION, r["video"], r["user_id"],
             r["start_time"], r["text"]]).encode()).hexdigest()
        cpath = os.path.join(CACHE_DIR, key + ".json")
        if os.path.exists(cpath):
            with open(cpath) as f:
                cached = json.load(f)
            if "error" not in cached:
                return r, cached
        prompt = RECHECK_PROMPT.format(
            topic=VIDEO_TOPIC[r["video"]], span=f"{s:.1f}-{e:.1f}s",
            deleted_text=r["text"], audio_profile=AUDIO_PROFILE[r["video"]],
            transcript=transcript_block(dialogues[r["video"]], s, e),
            kept_context=kept_context_block(
                finals[(r["video"], r["user_id"])], s, e))
        content = [{"type": "text", "text": prompt}]
        vlen = video_duration(video_file(r["video"]))
        for t, phase in frame_plan(s, e, vlen):
            fp = await asyncio.to_thread(extract_frame, r["video"], t)
            if fp:
                content.append({"type": "text",
                                "text": f"frame t={t:.2f}s ({phase})"})
                content.append({"type": "image_url", "image_url": {
                    "url": f"data:image/jpeg;base64,{b64(fp)}"}})
        last_err = None
        for attempt in range(MAX_ATTEMPTS):
            try:
                async with sem:
                    resp = await client.chat.completions.create(
                        model=args.model,
                        messages=[{"role": "user", "content": content}],
                        max_completion_tokens=2000,
                        response_format={"type": "json_object"},
                    )
                p = json.loads(resp.choices[0].message.content.strip())
                v = str(p.get("verdict", "")).strip()
                if v not in ("not_useful", "deleted_without_rationale"):
                    raise ValueError(f"bad verdict {v!r}")
                conf = str(p.get("confidence", "")).lower().strip()
                if conf not in ("high", "medium", "low"):
                    raise ValueError(f"bad confidence {conf!r}")
                res = {"verdict": v,
                       "what_is_lost": str(p.get("what_is_lost", "")).strip(),
                       "reasoning": str(p.get("reasoning", "")).strip(),
                       "confidence": conf}
                with open(cpath, "w") as f:
                    json.dump(res, f)
                return r, res
            except Exception as e:  # noqa: BLE001 - record and retry
                last_err = e
                await asyncio.sleep(2 * (attempt + 1))
        return r, {"error": f"{type(last_err).__name__}: {last_err}"}

    results = []
    for coro in atqdm.as_completed([task(r) for r in targets]):
        results.append(await coro)

    # identical clips (same video+start+text) take the first row's verdict
    verdicts = {}
    for r, res in sorted(results,
                         key=lambda x: int(x[0]["row_id"].split("_")[1])):
        k = (r["video"], r["start_time"], r["text"].strip())
        if "error" not in res and k not in verdicts:
            verdicts[k] = res
    n_changed = n_err = 0
    for r, res in results:
        if "error" in res:
            r["recheck_verdict"] = "ERROR"
            r["recheck_note"] = res["error"]
            n_err += 1
            continue
        res = verdicts[(r["video"], r["start_time"], r["text"].strip())]
        r["recheck_verdict"] = res["verdict"]
        r["recheck_note"] = (f"lost: {res['what_is_lost']} | "
                             f"{res['reasoning']} ({res['confidence']})")
        if res["verdict"] == "deleted_without_rationale":
            r["deletion_label"] = "deleted_without_rationale"
            r["label_source"] = "recheck"
            n_changed += 1
    for r in rows:
        r.setdefault("recheck_verdict", "")
        r.setdefault("recheck_note", "")
    fields = list(rows[0].keys())
    with open(reviewed_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {reviewed_csv}: {n_changed} rows -> "
          f"deleted_without_rationale, "
          f"{len(results)-n_changed-n_err} confirmed not_useful, "
          f"{n_err} errors")

# ---------------------------------------------------------------- main


async def main_async(args):
    csv.field_size_limit(10_000_000)
    with open(IN_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    if args.sample:
        rows = rows[: args.sample]

    # participants' final tracks
    finals = {}
    for r in rows:
        sess = (r["video"], r["user_id"])
        if sess in finals:
            continue
        for hf in sorted(glob.glob(os.path.join(
                DATA_DIR, r["video"], f"{r['video']}_ha_*.json"))):
            hu = load_json(hf)
            if hu and sorted(hu, key=lambda x: x["start_time"])[0][
                    "user"]["$oid"] == r["user_id"]:
                finals[sess] = sorted(hu, key=lambda x: x["start_time"])
                break
    dialogues = {v: load_dialogue(v) for v in {r["video"] for r in rows}}

    jobs = []
    for idx, r in enumerate(rows):
        s = float(r["start_time"])
        e = s + float(r["duration"] or 0)
        vlen = video_duration(video_file(r["video"]))
        plan = frame_plan(s, e, vlen)
        prompt = PROMPT.format(
            topic=VIDEO_TOPIC[r["video"]],
            span=f"{s:.1f}-{e:.1f}s",
            deleted_text=r["text"],
            audio_profile=AUDIO_PROFILE[r["video"]],
            transcript=transcript_block(dialogues[r["video"]], s, e),
            kept_context=kept_context_block(
                finals[(r["video"], r["user_id"])], s, e),
        )
        jobs.append((f"del_{idx+1:03d}", r, prompt, plan))

    if args.dry_run:
        for row_id, r, prompt, plan in jobs[:2]:
            print(f"\n===== {row_id} ({r['video']} {r['user_id']}) =====")
            print(prompt)
            print("FRAME PLAN:", " ".join(f"{ph[0]}{t:.1f}" for t, ph in plan))
        n_frames = sum(len(p) for _, _, _, p in jobs)
        print(f"\nDry run: {len(jobs)} deletions, {n_frames} frames total.")
        return

    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(FRAMES_DIR, exist_ok=True)
    load_dotenv()
    client = AsyncOpenAI()
    sem = asyncio.Semaphore(MAX_CONCURRENT)

    async def task(job):
        row_id, r, prompt, plan = job
        frames = []
        for t, phase in plan:
            fpath = await asyncio.to_thread(extract_frame, r["video"], t)
            if fpath:
                frames.append((t, phase, fpath))
        res = await classify_one(client, sem, args.model, row_id, r,
                                 prompt, frames)
        return row_id, r, res

    results = []
    for coro in atqdm.as_completed([task(j) for j in jobs]):
        results.append(await coro)
    results.sort(key=lambda x: x[0])

    out_rows, n_err = [], 0
    empty = {k: "" for k in
             ("deletion_label", "alternative_label", "confidence",
              "visual_supported", "redundant_with_kept_clip",
              "redundant_with_audio", "useful_if_unique", "expanded_window",
              "visual_evidence", "kept_clip_evidence", "audio_evidence",
              "reasoning_summary", "needs_manual_review")}
    for row_id, r, res in results:
        s = float(r["start_time"])
        row = {"row_id": row_id, **r,
               "end_time": round(s + float(r["duration"] or 0), 2)}
        if "error" in res:
            row.update(empty, error=res["error"])
            n_err += 1
        else:
            row.update(res, error="")
        row.update(model=args.model, prompt_version=PROMPT_VERSION)
        out_rows.append(row)

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"\nWrote {OUT_CSV} ({len(out_rows)} rows, {n_err} errors)")

    ok = [r for r in out_rows if not r["error"]]
    for cond in ("GenAD", "Baseline"):
        sub = [r for r in ok if r["condition"] == cond]
        if not sub:
            continue
        print(f"\n{cond} (n={len(sub)}):")
        for lab in LABELS:
            n = sum(r["deletion_label"] == lab for r in sub)
            print(f"  {lab:26s} {n:4d}  ({n/len(sub):5.1%})")
    nmr = sum(r["needs_manual_review"] == 1 for r in ok)
    low = sum(r["confidence"] != "" and float(r["confidence"]) < 0.7 for r in ok)
    exp = sum(r["expanded_window"] == 1 for r in ok)
    print(f"\nneeds_manual_review: {nmr}; confidence<0.7: {low}; "
          f"expanded_window used: {exp}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--sample", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--recheck", action="store_true",
                   help="re-adjudicate final not_useful rows: not_useful vs "
                        "deleted_without_rationale (updates reviewed CSV)")
    args = p.parse_args()
    asyncio.run(recheck_async(args) if args.recheck else main_async(args))


if __name__ == "__main__":
    main()
