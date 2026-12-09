"""
classify_text_revisions.py

Text revision classification for the 458 matched clips whose description
text changed (edit actions/changed_text.csv). Compares the original AI
text and the participant's final text and assigns ONE category:

  minor_rewrite - wording changed without substantially changing the
                  information conveyed
  expanded      - revision retained the original content while adding
                  information
  shortened     - information was removed while preserving the core
                  description
  major_rewrite - revision substantially changed the information conveyed

LLM: gpt-5.6-sol (JSON mode, no temperature), prompt version rev-v1.
Responses cached in .cache_text_revision/ (errors NOT cached); label /
evidence consistency is validated with retries (expanded must list added
information, shortened must list removed information, minor_rewrite must
list neither).

Output: edit actions/changed_text_classified.csv — original columns +
row_id, revision, information_added, information_removed, reasoning,
confidence, model, prompt_version, error.

Usage:
  python classify_text_revisions.py --dry-run   # prompts only, no calls
  python classify_text_revisions.py --sample 5
  python classify_text_revisions.py             # full run (458 calls)
"""

import argparse
import asyncio
import csv
import hashlib
import json
import os

from dotenv import load_dotenv
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm as atqdm

BASE = os.path.dirname(os.path.abspath(__file__))
IN_CSV = os.path.join(BASE, "edit actions", "changed_text.csv")
OUT_CSV = os.path.join(BASE, "edit actions", "changed_text_classified.csv")
CACHE_DIR = os.path.join(BASE, ".cache_text_revision")

DEFAULT_MODEL = "gpt-5.6-sol"
PROMPT_VERSION = "rev-v1"
MAX_CONCURRENT = 8
MAX_ATTEMPTS = 3

LABELS = ("minor_rewrite", "expanded", "shortened", "major_rewrite")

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

PROMPT = """A novice audio describer revised an AI-drafted audio description clip for {topic}. Compare the information conveyed by the two versions and classify the revision.

ORIGINAL (AI draft): "{ai_text}"

REVISED (final): "{hu_text}"

Categories (pick exactly ONE):

minor_rewrite - the wording changed without substantially changing the information conveyed (paraphrase, grammar fixes, word choice, reordering with the same content).

expanded - the revision retained the original content while ADDING information (new actions, entities, attributes, or details not in the original).

shortened - information was REMOVED while preserving the core description (the revised text still conveys the original's main content, just less of it).

major_rewrite - the revision substantially changed the information conveyed (content replaced, corrected, or altered so the two versions describe meaningfully different information; also use this when substantial information was both added and removed).

Judge information content, not wording: a full rephrasing that conveys the same facts is minor_rewrite, not major_rewrite. Length change alone does not decide the label - what matters is whether information was added, removed, or replaced.

RETURN STRICT JSON:
{{
"revision": "minor_rewrite|expanded|shortened|major_rewrite",
"information_added": [],
"information_removed": [],
"reasoning": "one sentence",
"confidence": "high|medium|low"
}}

information_added / information_removed are short lists of the concrete information units added or removed (empty when nothing was added/removed). For minor_rewrite both must be empty. For expanded, information_added must be non-empty and information_removed empty. For shortened, information_removed must be non-empty and information_added empty. For major_rewrite, list what changed on both sides."""


def validate(payload):
    out = {}
    lab = str(payload.get("revision", "")).strip()
    if lab not in LABELS:
        raise ValueError(f"bad revision {lab!r}")
    out["revision"] = lab
    for f in ("information_added", "information_removed"):
        v = payload.get(f, [])
        if isinstance(v, str):
            v = [v] if v.strip() else []
        if not isinstance(v, list):
            raise ValueError(f"{f} not a list")
        out[f] = "; ".join(str(x).strip() for x in v if str(x).strip())
    conf = str(payload.get("confidence", "")).lower().strip()
    if conf not in ("high", "medium", "low"):
        raise ValueError(f"bad confidence {conf!r}")
    out["confidence"] = conf
    out["reasoning"] = str(payload.get("reasoning", "")).strip()
    added, removed = out["information_added"], out["information_removed"]
    if lab == "minor_rewrite" and (added or removed):
        raise ValueError("minor_rewrite must have empty added/removed")
    if lab == "expanded" and (not added or removed):
        raise ValueError("expanded requires added info and nothing removed")
    if lab == "shortened" and (not removed or added):
        raise ValueError("shortened requires removed info and nothing added")
    if lab == "major_rewrite" and not (added or removed):
        raise ValueError("major_rewrite requires added or removed info")
    return out


async def classify_one(client, sem, model, row, prompt):
    key = hashlib.sha256("::".join(
        [model, PROMPT_VERSION, row["video"], row["user_id"],
         row["ai_start_time"], row["ai_text"], row["hu_text"]]
    ).encode()).hexdigest()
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
    csv.field_size_limit(10_000_000)
    with open(IN_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    if args.sample:
        rows = rows[: args.sample]

    jobs = []
    for idx, r in enumerate(rows):
        prompt = PROMPT.format(topic=VIDEO_TOPIC[r["video"]],
                               ai_text=r["ai_text"].strip(),
                               hu_text=r["hu_text"].strip())
        jobs.append((f"rev_{idx+1:03d}", r, prompt))

    if args.dry_run:
        for row_id, r, prompt in jobs[:2]:
            print(f"\n===== {row_id} ({r['video']} {r['user_id']}) =====")
            print(prompt)
        print(f"\nDry run: {len(jobs)} revisions, no API calls made.")
        return

    os.makedirs(CACHE_DIR, exist_ok=True)
    load_dotenv()
    client = AsyncOpenAI()
    sem = asyncio.Semaphore(MAX_CONCURRENT)

    async def task(job):
        row_id, r, prompt = job
        return row_id, r, await classify_one(client, sem, args.model, r, prompt)

    results = []
    for coro in atqdm.as_completed([task(j) for j in jobs]):
        results.append(await coro)
    results.sort(key=lambda x: x[0])

    out_rows, n_err = [], 0
    for row_id, r, res in results:
        row = {"row_id": row_id, **r}
        if "error" in res:
            row.update(revision="", information_added="",
                       information_removed="", reasoning="", confidence="",
                       error=res["error"])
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
            n = sum(r["revision"] == lab for r in sub)
            print(f"  {lab:15s} {n:4d}  ({n/len(sub):5.1%})")
    low = sum(r["confidence"] == "low" for r in ok)
    med = sum(r["confidence"] == "medium" for r in ok)
    print(f"\nconfidence low: {low}, medium: {med} (review these first)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--sample", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
