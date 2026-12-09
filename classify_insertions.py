"""
classify_insertions.py

Multi-label semantic-novelty classification of human INSERTED clips against
the AI draft, per Insertion_Classification_Implementation_Spec.md (2026-08).

For each row of "edit actions/inserted.csv" (118 insertions, n=112 MDCI
population), the LLM receives the human insertion plus the FULL AI draft
track for that video (with timestamps, insertion time marked) and labels
only the information that is semantically NOVEL relative to the AI text:

  scene_setting | people_identity | objects_attributes |
  actions_expressions | onscreen_text_data          (0/1 each, multi-label)

plus novel/already-present evidence units, needs_video_review, reasoning,
and confidence. Novelty is judged against meaning, not wording; factual
correctness is explicitly out of scope.

Deterministic parts (joins, context assembly) are plain Python; the LLM is
used only for the semantic comparison. Responses are cached in
.cache_insertion_classification/ keyed on model + prompt version + row
identity (errors are NOT cached). gpt-5.6-sol rejects temperature, so the
request relies on json_object mode + schema validation with retries.

Outputs:
  edit actions/inserted_classified.csv  - input columns + insertion_id,
      ai_context, 5 label columns, evidence, flags, reasoning, confidence,
      model, prompt_version, error
  console summary: per-condition category counts + multi-label combos

Context framings (--context):
  full  (default) - AI_CONTEXT is the complete pre-edit AI draft track, per
      the spec: novelty relative to what the AI gave the editor, so content
      the editor deleted and rewrote still counts as already present.
  kept  - AI_CONTEXT contains only the AI clips this participant RETAINED
      (the matched set from edit_classifier.match_clips): novelty relative
      to the final track, so delete-and-rewrite substitutions count as
      novel. Output goes to inserted_classified_keptctx.csv with prompt
      version ins-v1-keptctx (separate cache entries).

Usage:
  python classify_insertions.py --dry-run        # print prompts, no calls
  python classify_insertions.py --sample 5       # first 5 rows only
  python classify_insertions.py                  # full run
  python classify_insertions.py --context kept   # kept-clips-only framing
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

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data")
IN_CSV = os.path.join(BASE, "edit actions", "inserted.csv")
OUT_CSV = os.path.join(BASE, "edit actions", "inserted_classified.csv")
CACHE_DIR = os.path.join(BASE, ".cache_insertion_classification")

DEFAULT_MODEL = "gpt-5.6-sol"
PROMPT_VERSION = "ins-v1"
MAX_CONCURRENT = 8
MAX_ATTEMPTS = 3

LABELS = ["scene_setting", "people_identity", "objects_attributes",
          "actions_expressions", "onscreen_text_data"]
LIST_FIELDS = ["novel_information", "already_present_information"]

CONTEXT_DESC = {
    "full": "the complete AI draft description track for this video",
    "kept": ("the AI draft clips that the editor RETAINED in the final "
             "description track (clips the editor deleted are excluded)"),
}

PROMPT = """You are classifying what visual information a human editor added to an AI-generated audio description.

INPUTS:
- HUMAN_INSERTION (placed at {ins_span} in the video): {hu_text}
- AI_CONTEXT ({context_desc}, one clip per line as [start-end] text; the line nearest the insertion is marked with >>):
{ai_context}

TASK:
Identify only the information in HUMAN_INSERTION that was NOT already conveyed semantically by AI_CONTEXT. Different wording does not count as new information if the meaning is equivalent. Information established earlier in AI_CONTEXT should also be treated as already known. Prioritize AI clips temporally near the insertion, but an entity or fact established anywhere earlier in the track still counts as already present.

Assign zero or more of these labels:
1. scene_setting - overall location, environment, time of day, or major setting/time transitions. Do not use for incidental spatial phrases (e.g. "in the bowl") unless they meaningfully establish the setting.
2. people_identity - newly introduced or identified people, names, roles, presence/entrance/exit, or distinguishing human identity information.
3. objects_attributes - newly introduced non-human entities (objects, animals, food, visual elements) or their appearance, condition, color, shape, size, composition, or other visual properties.
4. actions_expressions - new actions, events, movements, gestures, body language, facial expressions, reactions, or visually depicted processes.
5. onscreen_text_data - new readable text, labels, signs, captions, numbers, charts, diagrams, or visually presented data.

RULES:
- Multi-label classification is allowed.
- Do not assign a label merely because the human sentence contains a person/object/action; the corresponding information must be novel relative to AI_CONTEXT.
- If AI_CONTEXT conveys the same proposition using different words, mark it as already present.
- Attributes can be novel even when their entity is not (AI said "dough", human adds "pale yellow" -> objects_attributes for the new property).
- If text is too ambiguous to determine the information type (fragmentary, referentially unclear, or action-vs-state undecidable), set needs_video_review=true rather than guessing.
- Do not assess whether the human insertion is visually correct; this task only compares the information content of the two texts.

RETURN STRICT JSON:
{{
"scene_setting": 0,
"people_identity": 0,
"objects_attributes": 0,
"actions_expressions": 0,
"onscreen_text_data": 0,
"novel_information": [],
"already_present_information": [],
"needs_video_review": false,
"reasoning": "brief explanation",
"confidence": "high|medium|low"
}}"""


def build_ai_context(ai_clips, ins_start):
    """Full AI track, one clip per line, nearest-to-insertion line marked."""
    nearest = min(range(len(ai_clips)),
                  key=lambda k: abs(ai_clips[k]["start_time"] - ins_start))
    lines = []
    for k, c in enumerate(ai_clips):
        s = c["start_time"]
        e = c.get("end_time", s + (c.get("duration") or 0))
        mark = ">> " if k == nearest else "   "
        lines.append(f"{mark}[{s:.1f}-{e:.1f}] {c['description_text'].strip()}")
    return "\n".join(lines)


def validate(payload):
    """Normalize the model's JSON to the output schema; raise on violations."""
    out = {}
    for lab in LABELS:
        v = payload[lab]
        if v not in (0, 1, True, False):
            raise ValueError(f"{lab}={v!r} not 0/1")
        out[lab] = int(v)
    for f in LIST_FIELDS:
        v = payload.get(f, [])
        if isinstance(v, str):
            v = [v] if v else []
        if not isinstance(v, list):
            raise ValueError(f"{f} not a list")
        out[f] = "; ".join(str(x).strip() for x in v)
    nvr = payload.get("needs_video_review", False)
    if nvr not in (0, 1, True, False):
        raise ValueError(f"needs_video_review={nvr!r}")
    out["needs_video_review"] = int(bool(nvr))
    conf = str(payload.get("confidence", "")).lower().strip()
    if conf not in ("high", "medium", "low"):
        raise ValueError(f"confidence={conf!r}")
    out["confidence"] = conf
    out["reasoning"] = str(payload.get("reasoning", "")).strip()
    if any(out[l] for l in LABELS) and not out["novel_information"]:
        raise ValueError("labels set but novel_information empty")
    return out


EVIDENCE_PROMPT_VERSION = "ev-v1"

EVIDENCE_PROMPT = """A human insertion into an AI audio-description track was previously judged against the AI clips below: some of its information was found to be ALREADY PRESENT in the AI clips. Your job is to ground each already-present unit in the EXACT AI clip that conveys it.

HUMAN_INSERTION: {hu_text}

AI_CLIPS (one per line, verbatim):
{clips}

ALREADY_PRESENT_UNITS (from the earlier judgment):
{units}

For EACH unit, return the single AI clip line that best conveys that information, COPIED CHARACTER-FOR-CHARACTER from AI_CLIPS above (including the [start-end] prefix). Do not paraphrase, shorten, or merge clip lines. If two clips convey a unit, pick the strongest one.

RETURN STRICT JSON:
{{"evidence": [{{"info": "<unit copied exactly from ALREADY_PRESENT_UNITS>", "ai_clip": "<one line copied exactly from AI_CLIPS>"}}]}}"""


def _norm(s):
    return " ".join(s.split())


def validate_evidence(payload, units, clip_lines):
    ev = payload.get("evidence")
    if not isinstance(ev, list):
        raise ValueError("evidence not a list")
    allowed = {_norm(c): c for c in clip_lines}
    unit_set = {_norm(u): u for u in units}
    out = {}
    for item in ev:
        info = _norm(str(item.get("info", "")))
        clip = _norm(str(item.get("ai_clip", "")).removeprefix(">> ").strip())
        if info not in unit_set:
            raise ValueError(f"unknown unit {info[:60]!r}")
        hit = allowed.get(clip) or next(
            (orig for n, orig in allowed.items() if clip and clip in n), None)
        if hit is None:
            raise ValueError(f"quote not found verbatim in clips: {clip[:60]!r}")
        out[unit_set[info]] = hit
    missing = [u for u in units if u not in out]
    if missing:
        raise ValueError(f"units without evidence: {missing[:2]}")
    return out


async def evidence_one(client, sem, model, row):
    units = [u.strip() for u in row["already_present_information"].split(";")
             if u.strip()]
    if not units:
        return {"evidence": ""}
    clip_lines = [ln.removeprefix(">> ").removeprefix("   ")
                  for ln in row["ai_context"].split("\n")]
    # rejoin multi-line clip texts: a continuation line has no [start-end] prefix
    merged = []
    for ln in clip_lines:
        if merged and not ln.lstrip().startswith("["):
            merged[-1] += " " + ln.strip()
        else:
            merged.append(ln)
    key = hashlib.sha256("::".join(
        [model, EVIDENCE_PROMPT_VERSION, row["insertion_id"], row["video"],
         row["user_id"], row["already_present_information"]]).encode()).hexdigest()
    cpath = os.path.join(CACHE_DIR, key + ".json")
    if os.path.exists(cpath):
        with open(cpath) as f:
            cached = json.load(f)
        if "error" not in cached:
            return cached

    prompt = EVIDENCE_PROMPT.format(
        hu_text=row["text"], clips="\n".join(merged),
        units="\n".join(f"- {u}" for u in units))
    last_err = None
    for attempt in range(MAX_ATTEMPTS):
        try:
            async with sem:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    max_completion_tokens=2000,
                    response_format={"type": "json_object"},
                )
            mapping = validate_evidence(
                json.loads(resp.choices[0].message.content.strip()),
                units, merged)
            out = {"evidence": " || ".join(f'{u} => {mapping[u]}' for u in units)}
            with open(cpath, "w") as f:
                json.dump(out, f)
            return out
        except Exception as e:  # noqa: BLE001 - record and retry
            last_err = e
            await asyncio.sleep(2 * (attempt + 1))
    return {"error": f"{type(last_err).__name__}: {last_err}"}


async def evidence_main(args):
    """Annotate the reviewed canonical CSV with verbatim AI-clip evidence for
    every already-present unit. Labels and all existing columns are untouched;
    adds/overwrites only the ai_evidence_quotes column."""
    csv.field_size_limit(10_000_000)
    with open(OUT_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    backup = OUT_CSV.replace(".csv", "_pre_evidence_backup.csv")
    if not os.path.exists(backup):
        with open(backup, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"Backup written: {backup}")
    if args.sample:
        todo = rows[: args.sample]
    else:
        todo = rows

    os.makedirs(CACHE_DIR, exist_ok=True)
    load_dotenv()
    client = AsyncOpenAI()
    sem = asyncio.Semaphore(MAX_CONCURRENT)

    async def task(r):
        return r["insertion_id"], await evidence_one(client, sem, args.model, r)

    results = {}
    for coro in atqdm.as_completed([task(r) for r in todo]):
        ins_id, res = await coro
        results[ins_id] = res

    n_err = 0
    for r in rows:
        res = results.get(r["insertion_id"])
        if res is None:
            r["ai_evidence_quotes"] = r.get("ai_evidence_quotes", "")
        elif "error" in res:
            r["ai_evidence_quotes"] = f"ERROR: {res['error']}"
            n_err += 1
        else:
            r["ai_evidence_quotes"] = res["evidence"]
    fields = list(rows[0].keys())
    if "ai_evidence_quotes" not in fields:
        fields.append("ai_evidence_quotes")
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    done = sum(1 for r in rows if r.get("ai_evidence_quotes")
               and not r["ai_evidence_quotes"].startswith("ERROR"))
    print(f"Wrote {OUT_CSV}: evidence for {done} rows, {n_err} errors "
          f"(labels untouched)")


SUBTYPE_PROMPT_VERSION = "sub-v1"

SUBTYPE_PROMPT = """A human editor, revising an AI-generated audio description track, INSERTED the clip below. Earlier analysis found that every piece of information in it was already present in the ORIGINAL AI draft. Your job is to determine where that information lives in the editor's FINAL track: did they duplicate it, or did they MOVE it (trim it out of another clip and re-insert it as its own clip)?

INSERTED_CLIP (at {ins_span}): {hu_text}

INFORMATION_UNITS (all previously judged as originating in the AI draft):
{units}

FINAL_TRACK (the editor's final description track, verbatim, one clip per line as [start-end] text; the inserted clip itself is EXCLUDED):
{final_track}

For EACH unit, decide whether the FINAL_TRACK above (i.e., the rest of the final description, without the inserted clip) still conveys that information semantically.
- If yes: still_conveyed=true, and copy the single line that best conveys it CHARACTER-FOR-CHARACTER into final_clip.
- If no (the information now exists only in the inserted clip): still_conveyed=false, final_clip="".

RETURN STRICT JSON:
{{"units": [{{"info": "<unit copied exactly>", "still_conveyed": true, "final_clip": "<verbatim line or empty>"}}]}}"""


def validate_subtype(payload, units, track_lines):
    items = payload.get("units")
    if not isinstance(items, list):
        raise ValueError("units not a list")
    allowed = {_norm(t): t for t in track_lines}
    unit_set = {_norm(u): u for u in units}
    out = {}
    for it in items:
        info = _norm(str(it.get("info", "")))
        if info not in unit_set:
            raise ValueError(f"unknown unit {info[:60]!r}")
        sc = it.get("still_conveyed")
        if sc not in (True, False):
            raise ValueError("still_conveyed not boolean")
        clip = _norm(str(it.get("final_clip", "")))
        if sc:
            hit = allowed.get(clip) or next(
                (orig for n, orig in allowed.items() if clip and clip in n), None)
            if hit is None:
                raise ValueError(f"final_clip not verbatim: {clip[:60]!r}")
            out[unit_set[info]] = (True, hit)
        else:
            out[unit_set[info]] = (False, "")
    missing = [u for u in units if u not in out]
    if missing:
        raise ValueError(f"units missing: {missing[:2]}")
    return out


async def subtype_one(client, sem, model, row, final_lines):
    units = [u.strip() for u in row["already_present_information"].split(";")
             if u.strip()]
    if not units:
        return {"error": "none-novel row without already-present units"}
    key = hashlib.sha256("::".join(
        [model, SUBTYPE_PROMPT_VERSION, row["insertion_id"], row["video"],
         row["user_id"], row["already_present_information"]]).encode()).hexdigest()
    cpath = os.path.join(CACHE_DIR, key + ".json")
    if os.path.exists(cpath):
        with open(cpath) as f:
            cached = json.load(f)
        if "error" not in cached:
            return cached

    s = float(row["start_time"])
    e = s + float(row["duration"] or 0)
    prompt = SUBTYPE_PROMPT.format(
        ins_span=f"{s:.1f}-{e:.1f}s", hu_text=row["text"],
        units="\n".join(f"- {u}" for u in units),
        final_track="\n".join(final_lines))
    last_err = None
    for attempt in range(MAX_ATTEMPTS):
        try:
            async with sem:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    max_completion_tokens=2000,
                    response_format={"type": "json_object"},
                )
            mapping = validate_subtype(
                json.loads(resp.choices[0].message.content.strip()),
                units, final_lines)
            moved = [u for u, (sc, _) in mapping.items() if not sc]
            out = {
                "subtype": "split_relocation" if moved else "redundant",
                "detail": " || ".join(
                    f"{u} => {'ONLY IN INSERTION' if not sc else clip}"
                    for u, (sc, clip) in mapping.items()),
            }
            with open(cpath, "w") as f:
                json.dump(out, f)
            return out
        except Exception as e:  # noqa: BLE001 - record and retry
            last_err = e
            await asyncio.sleep(2 * (attempt + 1))
    return {"error": f"{type(last_err).__name__}: {last_err}"}


async def subtype_main(args):
    """Sub-classify the none-novel insertions: split_relocation (info trimmed
    out of a kept clip and re-inserted) vs redundant (final track still
    conveys everything without the insertion). Labels untouched."""
    csv.field_size_limit(10_000_000)
    with open(OUT_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    backup = OUT_CSV.replace(".csv", "_pre_subtype_backup.csv")
    if not os.path.exists(backup):
        with open(backup, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"Backup written: {backup}")

    targets = [r for r in rows
               if all(r[l] == "0" for l in LABELS)]
    print(f"{len(targets)} none-novel insertions to sub-classify")

    # final track per session: the participant's final AD clips, verbatim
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

    def final_lines_excluding(r):
        s = float(r["start_time"])
        lines, excluded = [], False
        for c in finals[(r["video"], r["user_id"])]:
            cs = c["start_time"]
            ce = c.get("end_time", cs + (c.get("duration") or 0))
            if (not excluded and abs(cs - s) < 0.05
                    and c["description_text"].strip() == r["text"]):
                excluded = True
                continue
            lines.append(f"[{cs:.1f}-{ce:.1f}] {c['description_text'].strip()}")
        if not excluded:
            raise RuntimeError(f"insertion not found in final track: "
                               f"{r['insertion_id']}")
        return lines

    os.makedirs(CACHE_DIR, exist_ok=True)
    load_dotenv()
    client = AsyncOpenAI()
    sem = asyncio.Semaphore(MAX_CONCURRENT)

    async def task(r):
        return r["insertion_id"], await subtype_one(
            client, sem, args.model, r, final_lines_excluding(r))

    results = {}
    for coro in atqdm.as_completed([task(r) for r in targets]):
        ins_id, res = await coro
        results[ins_id] = res

    n_err = 0
    for r in rows:
        res = results.get(r["insertion_id"])
        if res is None:
            r["none_novel_subtype"] = r.get("none_novel_subtype", "")
            r["subtype_evidence"] = r.get("subtype_evidence", "")
        elif "error" in res:
            r["none_novel_subtype"] = "ERROR"
            r["subtype_evidence"] = res["error"]
            n_err += 1
        else:
            r["none_novel_subtype"] = res["subtype"]
            r["subtype_evidence"] = res["detail"]
    fields = list(rows[0].keys())
    for col in ("none_novel_subtype", "subtype_evidence"):
        if col not in fields:
            fields.append(col)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    from collections import Counter
    counts = Counter(r["none_novel_subtype"] for r in rows
                     if r["none_novel_subtype"])
    print(f"Wrote {OUT_CSV}; {n_err} errors; subtype counts: {dict(counts)}")


def kept_ai_clips(video, user_id, ai_sorted):
    """AI clips this participant retained (matched set, session recomputed)."""
    for hf in sorted(glob.glob(os.path.join(DATA_DIR, video, f"{video}_ha_*.json"))):
        hu = load_json(hf)
        if hu and sorted(hu, key=lambda x: x["start_time"])[0]["user"]["$oid"] == user_id:
            hu_sorted = sorted(hu, key=lambda x: x["start_time"])
            matched, _, _ = match_clips(ai_sorted, hu_sorted)
            return [ai_sorted[i] for i in sorted(i for i, _ in matched)]
    raise FileNotFoundError(f"no final AD export for {video}/{user_id}")


async def classify_one(client, sem, model, prompt_version, row, prompt):
    key = hashlib.sha256("::".join(
        [model, prompt_version, row["video"], row["user_id"],
         row["start_time"], row["text"]]).encode()).hexdigest()
    cpath = os.path.join(CACHE_DIR, key + ".json")
    if os.path.exists(cpath):
        with open(cpath) as f:
            cached = json.load(f)
        if "error" not in cached:
            return cached

    last_err = None
    for attempt in range(MAX_ATTEMPTS):
        try:
            async with sem:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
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


async def main_async(args):
    prompt_version = PROMPT_VERSION + ("-keptctx" if args.context == "kept" else "")
    out_csv = OUT_CSV if args.context == "full" else OUT_CSV.replace(
        ".csv", "_keptctx.csv")

    with open(IN_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    if args.sample:
        rows = rows[: args.sample]

    ai_tracks = {}
    for r in rows:
        v = r["video"]
        if v not in ai_tracks:
            ai_tracks[v] = sorted(
                load_json(os.path.join(DATA_DIR, v, f"{v}_ai.json")),
                key=lambda x: x["start_time"])
    if args.context == "kept":
        kept = {}
        for r in rows:
            sess = (r["video"], r["user_id"])
            if sess not in kept:
                kept[sess] = kept_ai_clips(*sess, ai_tracks[r["video"]])

    jobs = []
    for idx, r in enumerate(rows):
        s = float(r["start_time"])
        e = s + float(r["duration"] or 0)
        clips = (ai_tracks[r["video"]] if args.context == "full"
                 else kept[(r["video"], r["user_id"])])
        ctx = build_ai_context(clips, s)
        prompt = PROMPT.format(ins_span=f"{s:.1f}-{e:.1f}s",
                               hu_text=r["text"], ai_context=ctx,
                               context_desc=CONTEXT_DESC[args.context])
        jobs.append((f"ins_{idx+1:03d}", r, ctx, prompt))

    if args.dry_run:
        for ins_id, r, _, prompt in jobs[:3]:
            print(f"\n===== {ins_id} ({r['video']} {r['user_id']}) =====")
            print(prompt)
        print(f"\nDry run: {len(jobs)} rows, no API calls made.")
        return

    os.makedirs(CACHE_DIR, exist_ok=True)
    load_dotenv()
    client = AsyncOpenAI()
    sem = asyncio.Semaphore(MAX_CONCURRENT)

    async def task(job):
        ins_id, r, ctx, prompt = job
        res = await classify_one(client, sem, args.model, prompt_version, r, prompt)
        return ins_id, r, ctx, res

    results = []
    for coro in atqdm.as_completed([task(j) for j in jobs]):
        results.append(await coro)
    results.sort(key=lambda x: x[0])

    out_rows = []
    for ins_id, r, ctx, res in results:
        row = {"insertion_id": ins_id, **r,
               "end_time": round(float(r["start_time"]) + float(r["duration"] or 0), 2),
               "ai_context": ctx}
        if "error" in res:
            row.update({lab: "" for lab in LABELS},
                       novel_information="", already_present_information="",
                       needs_video_review="", reasoning="", confidence="",
                       error=res["error"])
        else:
            row.update(res, error="")
        row.update(model=args.model, prompt_version=prompt_version)
        out_rows.append(row)

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"\nWrote {out_csv} ({len(out_rows)} rows)")

    ok = [r for r in out_rows if not r["error"]]
    errs = len(out_rows) - len(ok)
    print(f"\n=== Summary ({len(ok)} classified, {errs} errors) ===")
    for cond in ("GenAD", "Baseline"):
        sub = [r for r in ok if r["condition"] == cond]
        if not sub:
            continue
        print(f"\n{cond} (n={len(sub)}):")
        for lab in LABELS:
            n = sum(r[lab] for r in sub)
            print(f"  {lab:22s} {n:4d}  ({n/len(sub):5.1%})")
        combos = {}
        for r in sub:
            combo = "+".join(l for l in LABELS if r[l]) or "(none novel)"
            combos[combo] = combos.get(combo, 0) + 1
        print("  multi-label combinations:")
        for combo, n in sorted(combos.items(), key=lambda x: -x[1]):
            print(f"    {n:4d}  {combo}")
    nvr = sum(r["needs_video_review"] == 1 for r in ok)
    low = sum(r["confidence"] == "low" for r in ok)
    med = sum(r["confidence"] == "medium" for r in ok)
    print(f"\nneeds_video_review: {nvr};  confidence low: {low}, medium: {med} "
          f"(review these manually)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--sample", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--context", choices=("full", "kept"), default="full")
    p.add_argument("--evidence", action="store_true",
                   help="annotate the reviewed CSV with verbatim AI-clip "
                        "quotes for already-present units (labels untouched)")
    p.add_argument("--subtype", action="store_true",
                   help="sub-classify none-novel insertions: "
                        "split_relocation vs redundant (labels untouched)")
    args = p.parse_args()
    if args.subtype:
        asyncio.run(subtype_main(args))
    elif args.evidence:
        asyncio.run(evidence_main(args))
    else:
        asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
