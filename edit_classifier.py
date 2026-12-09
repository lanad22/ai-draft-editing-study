"""
edit_classifier.py

Layered analysis on top of contribution_score.py: classifies every edit
(matched-pair revision, insertion, deletion) using Claude, producing the
behavioral analysis R2/R3 asked for.

For each AI/human pair, this reuses match_clips() from contribution_score.py
to get matched/deleted/inserted, then classifies each one against a fixed
taxonomy:

  Matched pairs  -> edit type (no_change/cosmetic/stylistic/compression/
                    expansion/correction/restructure/substitution)
                    + AI-draft quality 1-5
  Inserted clips -> content category (text_on_screen/character_action/
                    setting_scene/facial_expression/appearance/transition/
                    sound_source/other)
  Deleted clips  -> reason (redundant/incorrect/low_value/mistimed/
                    replaced/other)

Outputs:
  - edit_classifications.csv: per-clip classifications
  - Console summary by condition (high-prompt = GenAD; low-prompt = Baseline)
  - Over-reliance proxy: how often low-quality AI clips were kept ~as-is

Calls are cached on disk by prompt hash, so re-runs are free.

Usage:
  pip install openai tqdm python-dotenv
  # put OPENAI_API_KEY=sk-... in a .env file in the working directory
  python edit_classifier.py --data_dir ./data
  python edit_classifier.py --data_dir ./data --sample 3    # test run
  python edit_classifier.py --data_dir ./data --model gpt-4.1-nano   # cheapest

Cost: classifying ~2000 clips on gpt-4.1-mini ~= $0.50-1.50 total.
      gpt-4.1-nano is ~4x cheaper; gpt-4.1 ~5x more expensive.
"""

import argparse
import asyncio
import csv
import glob
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

from openai import AsyncOpenAI
from dotenv import load_dotenv
from tqdm.asyncio import tqdm as atqdm

load_dotenv()  # picks up OPENAI_API_KEY from .env in cwd (or any parent dir)


# ============================================================
# CLIP MATCHING (self-contained; mirrors the two-pass algorithm
# from contribution_score.py so this script doesn't depend on
# whichever version of that file is in scope)
# ============================================================

TEXT_SIM_THRESHOLD = 0.15


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def _time_overlap(ai, hu):
    ai_s = ai["start_time"]
    ai_e = ai.get("end_time", ai_s + ai.get("duration", 0))
    hu_s = hu["start_time"]
    hu_e = hu.get("end_time", hu_s + hu.get("duration", 0))
    return max(0, min(ai_e, hu_e) - max(ai_s, hu_s))


def _tfidf_sim(a, b):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    if not a.strip() or not b.strip():
        return 0.0
    vect = TfidfVectorizer().fit([a, b])
    tfidf = vect.transform([a, b])
    return float(cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0])


def match_clips(ai_data, hu_data):
    """Two-pass matching. Returns (matched, deleted, inserted) as index lists."""
    ai_used, hu_used = set(), set()
    matched = []

    # Pass 1: time overlap
    pairs = []
    for i, ai in enumerate(ai_data):
        for j, hu in enumerate(hu_data):
            ov = _time_overlap(ai, hu)
            if ov > 0:
                tsim = _tfidf_sim(
                    ai["description_text"].strip(),
                    hu["description_text"].strip(),
                )
                pairs.append((ov, tsim, i, j))
    pairs.sort(key=lambda x: (-x[0], -x[1]))

    for ov, tsim, i, j in pairs:
        if i in ai_used or j in hu_used:
            continue
        if (ai_data[i]["description_text"].strip() == hu_data[j]["description_text"].strip()
                or tsim >= TEXT_SIM_THRESHOLD):
            matched.append((i, j))
            ai_used.add(i)
            hu_used.add(j)

    # Pass 2: text similarity on leftovers
    rem_ai = [(i, ai_data[i]) for i in range(len(ai_data)) if i not in ai_used]
    rem_hu = [(j, hu_data[j]) for j in range(len(hu_data)) if j not in hu_used]
    tp = []
    for i, ai in rem_ai:
        for j, hu in rem_hu:
            tsim = _tfidf_sim(
                ai["description_text"].strip(),
                hu["description_text"].strip(),
            )
            if tsim >= TEXT_SIM_THRESHOLD:
                tp.append((tsim, i, j))
    tp.sort(key=lambda x: -x[0])
    for tsim, i, j in tp:
        if i in ai_used or j in hu_used:
            continue
        matched.append((i, j))
        ai_used.add(i)
        hu_used.add(j)

    deleted = [i for i in range(len(ai_data)) if i not in ai_used]
    inserted = [j for j in range(len(hu_data)) if j not in hu_used]
    return matched, deleted, inserted

# ============================================================
# CONFIG
# ============================================================

DEFAULT_MODEL = "gpt-4.1-mini"
MAX_CONCURRENT = 8
CACHE_DIR = Path(".cache_edit_classifier")
CACHE_DIR.mkdir(exist_ok=True)

EDIT_TYPES = [
    "no_change", "cosmetic", "stylistic", "compression",
    "expansion", "correction", "restructure", "substitution",
]
INSERTION_CATEGORIES = [
    "text_on_screen", "character_action", "setting_scene",
    "facial_expression", "appearance", "transition",
    "sound_source", "other",
]
DELETION_REASONS = [
    "redundant", "incorrect", "low_value",
    "mistimed", "replaced", "other",
]

# ============================================================
# PROMPTS
# ============================================================

EDIT_PROMPT = """You are analyzing an edit a novice describer made to an AI-drafted audio description (AD). Classify what kind of edit it is and rate the AI draft.

AI DRAFT: "{ai_text}"
HUMAN EDIT: "{hu_text}"

Pick ONE edit type:
- no_change: identical, or whitespace/case only
- cosmetic: punctuation, capitalization, typos only
- stylistic: rewording that doesn't change meaning
- compression: removed redundancy/wordiness, same meaning
- expansion: added new visual detail to existing content
- correction: fixed a factual error or apparent hallucination
- restructure: significantly reorganized while keeping core content
- substitution: substantively different content (different scene focus)

Rate the AI draft 1-5 (text-only judgment; you cannot see the video):
1 = clearly poor (incoherent, contradicts itself, or violates AD guidelines like being interpretive rather than descriptive)
2 = weak (vague, redundant, or stylistically problematic)
3 = adequate (correct, plain, could be sharper)
4 = good (clear, specific, follows AD conventions)
5 = excellent (fluent, well-paced, precise)

Return JSON only, no prose:
{{"edit_type": "...", "ai_quality": N, "note": "one short sentence"}}"""

INSERTION_PROMPT = """A novice describer added this audio description clip that wasn't in the AI draft. Classify what kind of visual content they added (i.e., what the AI missed).

HUMAN-INSERTED CLIP: "{hu_text}"

Pick ONE category:
- text_on_screen: on-screen text, signs, captions
- character_action: what someone is doing
- setting_scene: location, environment, background
- facial_expression: emotional cues, expressions
- appearance: physical description of people/objects
- transition: scene change, cut, fade
- sound_source: identifying what's making a sound
- other: doesn't fit above

Return JSON only:
{{"category": "..."}}"""

DELETION_PROMPT = """A novice describer deleted this AI-drafted audio description clip. Based on the text alone, infer the most likely reason.

DELETED AI CLIP: "{ai_text}"

NEARBY KEPT HUMAN CLIPS (for context):
{context}

Pick ONE reason:
- redundant: duplicates content of nearby clips
- incorrect: contains likely factual error or hallucination
- low_value: describes something not visually important
- mistimed: brief/awkward enough that timing was likely the issue
- replaced: substantively replaced by a different human-inserted clip
- other: another reason

Return JSON only:
{{"reason": "...", "note": "one short sentence"}}"""

# ============================================================
# CACHED LLM CALL
# ============================================================

def _cache_path(prompt: str, model: str) -> Path:
    h = hashlib.sha256((model + "::" + prompt).encode()).hexdigest()
    return CACHE_DIR / f"{h}.json"


async def classify(client, prompt: str, semaphore, model: str) -> dict:
    cache = _cache_path(prompt, model)
    if cache.exists():
        return json.loads(cache.read_text())

    async with semaphore:
        try:
            resp = await client.chat.completions.create(
                model=model,
                max_tokens=300,
                response_format={"type": "json_object"},
                messages=[{"role": "user", "content": prompt}],
            )
            text = resp.choices[0].message.content.strip()
            result = json.loads(text)
        except Exception as e:
            result = {"error": str(e)}

    cache.write_text(json.dumps(result))
    return result


# ============================================================
# PER-PAIR PROCESSING
# ============================================================

def _row(video, condition, user_id, kind, *, ai_text="", hu_text="",
         edit_type="", ai_quality="", category="", reason="", note=""):
    return {
        "video": video, "condition": condition, "user_id": user_id, "kind": kind,
        "edit_type": edit_type, "ai_quality": ai_quality,
        "category": category, "reason": reason,
        "ai_text": ai_text, "hu_text": hu_text, "note": note,
    }


async def process_pair(client, sem, model, video, condition, user_id,
                       ai_sorted, hu_sorted, matched, deleted, inserted):
    rows = []

    # Matched pairs
    for i, j in matched:
        ai_t = ai_sorted[i]["description_text"].strip()
        hu_t = hu_sorted[j]["description_text"].strip()
        if ai_t == hu_t:
            rows.append(_row(video, condition, user_id, "matched",
                             ai_text=ai_t, hu_text=hu_t,
                             edit_type="no_change"))
            continue
        r = await classify(client, EDIT_PROMPT.format(ai_text=ai_t, hu_text=hu_t),
                           sem, model)
        rows.append(_row(video, condition, user_id, "matched",
                         ai_text=ai_t, hu_text=hu_t,
                         edit_type=r.get("edit_type", "error"),
                         ai_quality=r.get("ai_quality", ""),
                         note=r.get("note", r.get("error", ""))))

    # Insertions (what humans added that AI missed)
    for j in inserted:
        hu_t = hu_sorted[j]["description_text"].strip()
        r = await classify(client, INSERTION_PROMPT.format(hu_text=hu_t),
                           sem, model)
        rows.append(_row(video, condition, user_id, "inserted",
                         hu_text=hu_t,
                         category=r.get("category", "error"),
                         note=r.get("error", "")))

    # Deletions (what humans removed and probably why)
    for i in deleted:
        ai_t = ai_sorted[i]["description_text"].strip()
        # context: a few nearby kept human clips
        ctx_clips = []
        for ii, jj in matched:
            if abs(ii - i) <= 2:
                ctx_clips.append(hu_sorted[jj]["description_text"].strip())
        context = "\n".join(f"- {c}" for c in ctx_clips[:4]) or "(none)"
        r = await classify(client,
                           DELETION_PROMPT.format(ai_text=ai_t, context=context),
                           sem, model)
        rows.append(_row(video, condition, user_id, "deleted",
                         ai_text=ai_t,
                         reason=r.get("reason", "error"),
                         note=r.get("note", r.get("error", ""))))

    return rows


# ============================================================
# MAIN
# ============================================================

async def main_async(args):
    client = AsyncOpenAI()
    sem = asyncio.Semaphore(MAX_CONCURRENT)

    video_folders = sorted(
        glob.glob(os.path.join(args.data_dir, "video*")),
        key=lambda x: int(os.path.basename(x).replace("video", "")),
    )

    tasks = []
    seen = set()
    for video_dir in video_folders:
        video_name = os.path.basename(video_dir)
        vid_num = int(video_name.replace("video", ""))
        condition = "high" if vid_num % 2 == 1 else "low"

        ai_file = os.path.join(video_dir, f"{video_name}_ai.json")
        if not os.path.exists(ai_file):
            continue
        ai_data = load_json(ai_file)
        ai_sorted = sorted(ai_data, key=lambda x: x["start_time"])

        for ha_file in sorted(glob.glob(
                os.path.join(video_dir, f"{video_name}_ha_*.json"))):
            hu_data = load_json(ha_file)
            if not hu_data:
                continue
            hu_sorted = sorted(hu_data, key=lambda x: x["start_time"])
            user_id = hu_data[0]["user"]["$oid"]

            key = (user_id, video_name)
            if key in seen:
                continue
            seen.add(key)

            matched, deleted, inserted = match_clips(ai_sorted, hu_sorted)
            tasks.append(process_pair(
                client, sem, args.model, video_name, condition, user_id,
                ai_sorted, hu_sorted, matched, deleted, inserted,
            ))

    if args.sample:
        tasks = tasks[: args.sample]
        print(f"Sample mode: processing {len(tasks)} pairs only.")

    print(f"Processing {len(tasks)} (user x video) pairs against {args.model}...")
    all_rows = []
    for coro in atqdm.as_completed(tasks):
        rows = await coro
        all_rows.extend(rows)

    # Write CSV
    if all_rows:
        fieldnames = list(all_rows[0].keys())
        with open(args.output, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(all_rows)
        print(f"\nWrote {len(all_rows)} rows to {args.output}")
        print_summary(all_rows)
    else:
        print("No rows produced.")


def print_summary(rows):
    by_cond = defaultdict(lambda: {
        "matched": Counter(), "inserted": Counter(),
        "deleted": Counter(), "ai_quality": [],
    })
    for r in rows:
        c = r["condition"]
        if r["kind"] == "matched":
            by_cond[c]["matched"][r["edit_type"]] += 1
            try:
                by_cond[c]["ai_quality"].append(int(r["ai_quality"]))
            except (ValueError, TypeError):
                pass
        elif r["kind"] == "inserted":
            by_cond[c]["inserted"][r["category"]] += 1
        elif r["kind"] == "deleted":
            by_cond[c]["deleted"][r["reason"]] += 1

    for cond in ("high", "low"):
        d = by_cond[cond]
        label = "GenAD (high-prompt)" if cond == "high" else "Baseline (low-prompt)"
        print(f"\n{'='*64}\nCondition: {label}\n{'='*64}")

        total = sum(d["matched"].values()) or 1
        print("\nEdit-type distribution (matched pairs):")
        for et in EDIT_TYPES:
            n = d["matched"].get(et, 0)
            print(f"  {et:<14} {n:>5} ({n/total:.1%})")

        if d["ai_quality"]:
            mean_q = sum(d["ai_quality"]) / len(d["ai_quality"])
            print(f"\nMean AI-draft quality (1-5, text-only): {mean_q:.2f}  "
                  f"(n={len(d['ai_quality'])})")

        total_i = sum(d["inserted"].values()) or 1
        print("\nInsertion categories (what humans added that AI missed):")
        for cat in INSERTION_CATEGORIES:
            n = d["inserted"].get(cat, 0)
            print(f"  {cat:<18} {n:>5} ({n/total_i:.1%})")

        total_d = sum(d["deleted"].values()) or 1
        print("\nDeletion reasons:")
        for rs in DELETION_REASONS:
            n = d["deleted"].get(rs, 0)
            print(f"  {rs:<14} {n:>5} ({n/total_d:.1%})")

    # ===== Over-reliance proxy =====
    print(f"\n{'='*64}\nOVER-RELIANCE SIGNAL\n{'='*64}")
    print("(Of matched AI clips that the model judged low-quality (1-2),\n"
          " what proportion were kept with only light/no edits?)")
    for cond in ("high", "low"):
        low_q = [r for r in rows
                 if r["condition"] == cond
                 and r["kind"] == "matched"
                 and str(r["ai_quality"]) in ("1", "2")]
        if not low_q:
            print(f"\n{cond}: no low-quality AI clips identified.")
            continue
        n = len(low_q)
        substantive = {"correction", "substitution", "restructure", "expansion"}
        revised = sum(1 for r in low_q if r["edit_type"] in substantive)
        kept = n - revised
        print(f"\n{cond}: {n} low-quality AI clips matched to a human edit")
        print(f"  meaningfully revised:    {revised} ({revised/n:.1%})")
        print(f"  kept with minor edits:   {kept} ({kept/n:.1%})  "
              f"<- over-reliance proxy")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--output", default="edit_classifications.csv")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--sample", type=int, default=0,
                   help="If >0, only process N pairs (for testing).")
    args = p.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()