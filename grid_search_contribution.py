"""
Grid Search for Contribution Score Weights (Optimized, v5)

- BGE-M3 for semantic similarity (fallback: TF-IDF)
- LUAR-MUD for stylistic similarity (fallback: hand-crafted features)
- Levenshtein for lexical similarity
- DTW for time similarity
- Constrained search: text/time roughly balanced, all text subs get weight
- Per-condition correlations (low/high/all/ai_only)

Install for best results:
  pip install FlagEmbedding sentence-transformers transformers torch

Usage:
  python grid_search_contribution.py --data_dir ./data --time_csv time.csv

  # Use unconstrained search (original behavior):
  python grid_search_contribution.py --data_dir ./data --time_csv time.csv --unconstrained
"""

import json, os, re, glob, argparse, csv, warnings, itertools, traceback
from collections import defaultdict

import numpy as np
import pandas as pd
import Levenshtein
from scipy import stats
from dtw import dtw as dtw_func

warnings.filterwarnings("ignore")

# ============================================================
# MODEL LOADING (with fallback + detailed error logging)
# ============================================================

BGE_MODEL = None
LUAR_MODEL = None
LUAR_TOKENIZER = None
USE_BGE = False
USE_LUAR = False


def load_models():
    global BGE_MODEL, LUAR_MODEL, LUAR_TOKENIZER, USE_BGE, USE_LUAR

    # Try loading BGE-M3
    try:
        from FlagEmbedding import BGEM3FlagModel
        print("  Loading BGE-M3 model (this may take a minute)...")
        BGE_MODEL = BGEM3FlagModel("BAAI/bge-m3", use_fp16=False)
        USE_BGE = True
        print("  BGE-M3 loaded successfully.")
    except ImportError:
        print("  [FALLBACK] BGE-M3 not available.")
        print("    Install: pip install FlagEmbedding")
        print("    Using TF-IDF cosine similarity instead.")
    except Exception as e:
        print(f"  [FALLBACK] BGE-M3 failed to load:")
        print(f"    {type(e).__name__}: {e}")
        print("    Using TF-IDF cosine similarity instead.")

    # Try loading LUAR-MUD
    try:
        from transformers import AutoModel, AutoTokenizer
        import torch
        print("  Loading LUAR-MUD model...")
        LUAR_TOKENIZER = AutoTokenizer.from_pretrained("rrivera1849/LUAR-MUD", trust_remote_code=True)
        LUAR_MODEL = AutoModel.from_pretrained("rrivera1849/LUAR-MUD", trust_remote_code=True)
        LUAR_MODEL.eval()
        USE_LUAR = True
        print("  LUAR-MUD loaded successfully.")
    except ImportError as e:
        print(f"  [FALLBACK] LUAR-MUD not available.")
        print(f"    Missing: {e}")
        print("    Install: pip install transformers torch")
        print("    Using hand-crafted stylistic features instead.")
    except Exception as e:
        print(f"  [FALLBACK] LUAR-MUD failed to load:")
        print(f"    {type(e).__name__}: {e}")
        traceback.print_exc()
        print("    Using hand-crafted stylistic features instead.")

    print()
    print(f"  ┌─────────────────────────────────────────────┐")
    print(f"  │ Semantic:  {'BGE-M3 embeddings':30s} {'✓' if USE_BGE else '✗ (TF-IDF fallback)'} │")
    print(f"  │ Stylistic: {'LUAR-MUD embeddings':30s} {'✓' if USE_LUAR else '✗ (hand-crafted fallback)'} │")
    print(f"  │ Lexical:   {'Levenshtein':30s} ✓ │")
    print(f"  │ Time:      {'DTW':30s} ✓ │")
    print(f"  └─────────────────────────────────────────────┘")
    print()

    if not USE_LUAR:
        print("  ⚠ WARNING: LUAR-MUD not loaded. Stylistic similarity uses hand-crafted")
        print("    features (avg sentence length, TTR, punctuation density, etc.).")
        print("    This is a weaker proxy. To fix, ensure you can run:")
        print("      python -c \"from transformers import AutoModel; AutoModel.from_pretrained('rrivera1849/LUAR-MUD')\"")
        print()


# ============================================================
# SIMILARITY FUNCTIONS
# ============================================================

def load_json(path):
    with open(path, "r") as f:
        return json.load(f)

def lexical_sim(ai_text, hu_text):
    if ai_text == hu_text:
        return 1.0
    mx = max(len(ai_text), len(hu_text))
    if mx == 0:
        return 1.0
    return 1 - Levenshtein.distance(ai_text, hu_text) / mx

def semantic_sim_bge(ai_text, hu_text):
    embeddings = BGE_MODEL.encode([ai_text, hu_text])["dense_vecs"]
    a, b = embeddings[0], embeddings[1]
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

def semantic_sim_tfidf(ai_text, hu_text):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    if not ai_text.strip() or not hu_text.strip():
        return 0.0
    vect = TfidfVectorizer().fit([ai_text, hu_text])
    tfidf = vect.transform([ai_text, hu_text])
    return float(cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0])

def semantic_sim(ai_text, hu_text):
    if USE_BGE:
        return semantic_sim_bge(ai_text, hu_text)
    return semantic_sim_tfidf(ai_text, hu_text)

def stylistic_sim_luar(ai_text, hu_text):
    import torch
    def get_luar_embedding(text):
        inputs = LUAR_TOKENIZER(
            text, return_tensors="pt", truncation=True,
            max_length=512, padding=True
        )
        for key in inputs:
            inputs[key] = inputs[key].unsqueeze(0)
        with torch.no_grad():
            output = LUAR_MODEL(**inputs)
        return output.detach().numpy().flatten()
    a = get_luar_embedding(ai_text)
    b = get_luar_embedding(hu_text)
    cos = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(cos)

def stylistic_sim_handcrafted(ai_text, hu_text):
    def features(text):
        words = text.lower().split()
        sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
        nw = len(words) if words else 1
        ns = len(sentences) if sentences else 1
        return {
            "avg_sent_len": nw / ns,
            "ttr": len(set(words)) / nw,
            "first_person": sum(1 for w in words if w in ("we","i","our","us","my")) / nw,
            "passive": sum(1 for w in words if w in ("is","are","was","were")) / nw,
            "avg_word_len": sum(len(w) for w in words) / nw,
            "punct_density": sum(1 for c in text if c in '.,;:!?-()') / len(text) if text else 0,
        }
    af = features(ai_text)
    hf = features(hu_text)
    diffs = [abs(af[k] - hf[k]) / max(abs(af[k]), abs(hf[k]), 0.001) for k in af]
    return 1 - sum(diffs) / len(diffs)

def stylistic_sim(ai_text, hu_text):
    if USE_LUAR:
        return stylistic_sim_luar(ai_text, hu_text)
    return stylistic_sim_handcrafted(ai_text, hu_text)

def dtw_time_similarity(ai_clip, hu_clip):
    ai_s = ai_clip["start_time"]
    ai_e = ai_clip.get("end_time", ai_s + ai_clip.get("duration", 0))
    hu_s = hu_clip["start_time"]
    hu_e = hu_clip.get("end_time", hu_s + hu_clip.get("duration", 0))
    N = 10
    ai_ts = np.linspace(ai_s, ai_e, N).reshape(-1, 1)
    hu_ts = np.linspace(hu_s, hu_e, N).reshape(-1, 1)
    alignment = dtw_func(ai_ts, hu_ts)
    norm_dist = alignment.distance / (N * max(abs(ai_e - ai_s), abs(hu_e - hu_s), 1.0))
    return float(max(0.0, 1.0 - norm_dist))

def tfidf_sim_for_matching(a, b):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    if not a.strip() or not b.strip():
        return 0.0
    vect = TfidfVectorizer().fit([a, b])
    tfidf = vect.transform([a, b])
    return float(cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0])

# ============================================================
# CLIP MATCHING
# ============================================================

TEXT_SIM_THRESHOLD = 0.15

def time_overlap(ai, hu):
    ai_s = ai["start_time"]
    ai_e = ai.get("end_time", ai_s + ai.get("duration", 0))
    hu_s = hu["start_time"]
    hu_e = hu.get("end_time", hu_s + hu.get("duration", 0))
    return max(0, min(ai_e, hu_e) - max(ai_s, hu_s))

def match_clips(ai_data, hu_data):
    ai_used, hu_used = set(), set()
    matched = []
    pairs = []
    for i, ai in enumerate(ai_data):
        for j, hu in enumerate(hu_data):
            ov = time_overlap(ai, hu)
            if ov > 0:
                tsim = tfidf_sim_for_matching(
                    ai["description_text"].strip(), hu["description_text"].strip())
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
    rem_ai = [(i, ai_data[i]) for i in range(len(ai_data)) if i not in ai_used]
    rem_hu = [(j, hu_data[j]) for j in range(len(hu_data)) if j not in hu_used]
    tp = []
    for i, ai in rem_ai:
        for j, hu in rem_hu:
            tsim = tfidf_sim_for_matching(
                ai["description_text"].strip(), hu["description_text"].strip())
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
# PRECOMPUTE
# ============================================================

def precompute_record(video_name, ai_data, hu_data, record_num=0, total_records=0):
    ai_sorted = sorted(ai_data, key=lambda x: x["start_time"])
    hu_sorted = sorted(hu_data, key=lambda x: x["start_time"])
    user_id = hu_data[0]["user"]["$oid"] if hu_data else "unknown"

    if not hu_data:
        return {
            "user_id": user_id, "video": video_name,
            "ai_clips": len(ai_data), "human_clips": 0,
            "matched": 0, "deleted": len(ai_data), "inserted": 0,
            "clips": [],
            "deleted_weight": sum(len(c["description_text"].strip().split()) for c in ai_data),
            "inserted_weight": 0,
        }

    matched, deleted, inserted = match_clips(ai_sorted, hu_sorted)
    clips = []
    for i, j in matched:
        ai_clip = ai_sorted[i]
        hu_clip = hu_sorted[j]
        ai_text = ai_clip["description_text"].strip()
        hu_text = hu_clip["description_text"].strip()
        clips.append({
            "word_weight": len(ai_text.split()),
            "s_lexical":   lexical_sim(ai_text, hu_text),
            "s_semantic":  semantic_sim(ai_text, hu_text),
            "s_stylistic": stylistic_sim(ai_text, hu_text),
            "s_time":      dtw_time_similarity(ai_clip, hu_clip),
            "s_playback":  1.0 if ai_clip.get("playback_type") == hu_clip.get("playback_type") else 0.0,
            "s_voice":     0.0 if (hu_clip.get("is_recorded", False) and not ai_clip.get("is_recorded", False)) else 1.0,
        })
    del_weight = sum(len(ai_sorted[i]["description_text"].strip().split()) for i in deleted)
    ins_weight = sum(len(hu_sorted[j]["description_text"].strip().split()) for j in inserted)

    if record_num > 0:
        print(f"    [{record_num}/{total_records}] {video_name} user ...{user_id[-6:]}: "
              f"{len(matched)} matched, {len(deleted)} del, {len(inserted)} ins")

    return {
        "user_id": user_id, "video": video_name,
        "ai_clips": len(ai_data), "human_clips": len(hu_data),
        "matched": len(matched), "deleted": len(deleted), "inserted": len(inserted),
        "clips": clips, "deleted_weight": del_weight, "inserted_weight": ins_weight,
    }

def score_record(rec, w_text, w_time, w_pb, w_voice, w_lex, w_sem, w_sty):
    weighted_retained = 0.0
    total_weight = 0.0
    for c in rec["clips"]:
        text_sim = w_lex * c["s_lexical"] + w_sem * c["s_semantic"] + w_sty * c["s_stylistic"]
        retention = (w_text * text_sim + w_time * c["s_time"]
                     + w_pb * c["s_playback"] + w_voice * c["s_voice"])
        weighted_retained += c["word_weight"] * retention
        total_weight += c["word_weight"]
    total_weight += rec["deleted_weight"] + rec["inserted_weight"]
    return weighted_retained / total_weight if total_weight > 0 else 0.0

# ============================================================
# DATA LOADING
# ============================================================

def load_all_data(data_dir):
    records = []
    video_folders = sorted(
        glob.glob(os.path.join(data_dir, "video*")),
        key=lambda x: int(os.path.basename(x).replace("video", "")),
    )
    for video_dir in video_folders:
        video_name = os.path.basename(video_dir)
        ai_file = os.path.join(video_dir, f"{video_name}_ai.json")
        if not os.path.exists(ai_file):
            continue
        ai_data = load_json(ai_file)
        ha_files = sorted(glob.glob(os.path.join(video_dir, f"{video_name}_ha_*.json")))
        for ha_file in ha_files:
            ha_name = os.path.splitext(os.path.basename(ha_file))[0]
            hu_data = load_json(ha_file)
            records.append((video_name, ai_data, ha_name, hu_data))
    return records

def parse_time_value(val):
    val = str(val).strip()
    if ':' in val:
        parts = val.split(':')
        return float(parts[0]) * 60 + float(parts[1])
    return float(val)

def get_video_label(video_number, ai_condition):
    if pd.isna(video_number) or pd.isna(ai_condition):
        return None
    if ai_condition == 3:
        return f"video{int(2 * video_number - 1)}"
    elif ai_condition == 2:
        return f"video{int(2 * video_number)}"
    return None

def load_time_data(time_csv):
    df = pd.read_csv(time_csv)
    df = df.drop(0).reset_index(drop=True)
    core_cols = ['Participant number', 'ID', 'Prev Audio description',
                 'Video number', 'AI condition', 'time to complete']
    df = df[core_cols].copy()
    df['ID'] = df['ID'].astype(str).str.strip()
    df['Participant number'] = pd.to_numeric(df['Participant number'], errors='coerce')
    df['Video number'] = pd.to_numeric(df['Video number'], errors='coerce')
    df['AI condition'] = pd.to_numeric(df['AI condition'], errors='coerce')

    def safe_parse_time(val):
        try:
            return parse_time_value(val)
        except (ValueError, TypeError):
            return np.nan

    df['time_seconds'] = df['time to complete'].apply(safe_parse_time)
    df['video_key'] = df.apply(
        lambda r: get_video_label(r['Video number'], r['AI condition']), axis=1)

    time_rows = []
    for _, row in df.iterrows():
        prev_ad = str(row['Prev Audio description']).strip()
        ai_cond = int(row['AI condition']) if not pd.isna(row['AI condition']) else None
        time_rows.append({
            "participant": int(row['Participant number']) if not pd.isna(row['Participant number']) else None,
            "user_id": row['ID'],
            "prev_ad": prev_ad,
            "video_number": int(row['Video number']) if not pd.isna(row['Video number']) else None,
            "ai_condition": ai_cond,
            "time_seconds": row['time_seconds'],
            "video_key": row['video_key'],
            "is_no_match": (prev_ad.lower() == 'no match'),
        })
    return time_rows

# ============================================================
# WEIGHT GRID (constrained and unconstrained)
# ============================================================

def generate_constrained_grid():
    """
    Constrained grid where:
      - W_TEXT and W_TIME are roughly balanced (within 0.20 of each other)
      - W_TEXT >= 0.20, W_TIME >= 0.20
      - W_PLAYBACK >= 0.05, W_VOICE >= 0.05 (always contribute)
      - All text sub-weights >= 0.10 (each component contributes)
    """
    retention_combos = []
    step = 0.05
    for w_text in np.arange(0.20, 0.61, step):
        for w_time in np.arange(0.20, 0.61, step):
            if abs(w_text - w_time) > 0.20:
                continue
            for w_pb in np.arange(0.05, 0.26, step):
                w_voice = round(1.0 - w_text - w_time - w_pb, 2)
                if w_voice < 0.05 - 0.001 or w_voice > 0.25 + 0.001:
                    continue
                w_voice = max(0.05, w_voice)
                retention_combos.append((
                    round(w_text, 2), round(w_time, 2),
                    round(w_pb, 2), round(w_voice, 2)
                ))

    # Text sub-weights: each >= 0.10
    text_combos = []
    step2 = 0.10
    for w_lex in np.arange(0.10, 0.81, step2):
        for w_sem in np.arange(0.10, 0.81 - w_lex + 0.10, step2):
            w_sty = round(1.0 - w_lex - w_sem, 2)
            if abs(w_lex - w_sem) > 0.20:
                continue
            if w_sty < 0.05 - 0.001 or w_sty > 0.15 + 0.001:
                continue
            text_combos.append((round(w_lex, 2), round(w_sem, 2), round(w_sty, 2)))

    return retention_combos, text_combos


def generate_unconstrained_grid():
    """Original unconstrained grid."""
    retention_combos = []
    for w_text in np.arange(0, 1.01, 0.10):
        for w_time in np.arange(0, 1.01 - w_text, 0.10):
            for w_pb in np.arange(0, 1.01 - w_text - w_time, 0.10):
                w_voice = round(1.0 - w_text - w_time - w_pb, 2)
                if w_voice < -0.001 or w_voice > 1.001:
                    continue
                retention_combos.append((
                    round(w_text, 2), round(w_time, 2),
                    round(w_pb, 2), round(max(0, w_voice), 2)
                ))
    text_combos = []
    for w_lex in np.arange(0, 1.01, 0.20):
        for w_sem in np.arange(0, 1.01 - w_lex, 0.20):
            w_sty = round(1.0 - w_lex - w_sem, 2)
            if w_sty < -0.001 or w_sty > 1.001:
                continue
            text_combos.append((round(w_lex, 2), round(w_sem, 2), round(max(0, w_sty), 2)))
    return retention_combos, text_combos

# ============================================================
# CORRELATION HELPER
# ============================================================

def safe_corr(ai_attrs, times):
    if len(ai_attrs) < 3 or np.std(ai_attrs) < 1e-10 or np.std(times) < 1e-10:
        return 0.0, 1.0, 0.0, 1.0
    pr, pp = stats.pearsonr(ai_attrs, times)
    sr, sp = stats.spearmanr(ai_attrs, times)
    return pr, pp, sr, sp

# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--time_csv", type=str, default="time.csv")
    parser.add_argument("--output_dir", type=str, default="./grid_results")
    parser.add_argument("--metric", type=str, default="spearman",
                        choices=["pearson", "spearman"])
    parser.add_argument("--direction", type=str, default="negative",
                        choices=["negative", "positive", "absolute"])
    parser.add_argument("--optimize", type=str, default="all",
                        choices=["all", "low", "high"])
    parser.add_argument("--unconstrained", action="store_true",
                        help="Use full unconstrained grid instead of constrained")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # --- Load models ---
    print("Loading embedding models...")
    load_models()

    # --- Load data ---
    print("Loading video data...")
    raw_records = load_all_data(args.data_dir)
    print(f"  {len(raw_records)} video-user pairs from JSON files")

    print("Loading time data...")
    time_rows = load_time_data(args.time_csv)
    # Exclude specific participants
    exclude_participants = {5, 24, 27, 30}
    time_rows = [tr for tr in time_rows if tr["participant"] not in exclude_participants]
    
    cond_counts = defaultdict(int)
    for tr in time_rows:
        cond_counts[tr["ai_condition"]] += 1
    print(f"  {len(time_rows)} total rows: "
          f"{cond_counts[1]} no-AI, {cond_counts[2]} low-prompt, {cond_counts[3]} high-prompt")

    # --- Precompute ---
    print("\nPrecomputing clip matching & similarities...")
    precomputed = []
    seen = set()
    unique_records = []
    for video_name, ai_data, ha_name, hu_data in raw_records:
        user_id = hu_data[0]["user"]["$oid"] if hu_data else "unknown"
        key = (user_id, video_name)
        if key in seen:
            continue
        seen.add(key)
        unique_records.append((video_name, ai_data, ha_name, hu_data))

    total_rec = len(unique_records)
    for idx, (video_name, ai_data, ha_name, hu_data) in enumerate(unique_records, 1):
        rec = precompute_record(video_name, ai_data, hu_data,
                                record_num=idx, total_records=total_rec)
        rec["human_file"] = ha_name
        precomputed.append(rec)

    print(f"\n  {len(precomputed)} unique contribution records precomputed")

    precomp_index = {}
    for idx, rec in enumerate(precomputed):
        precomp_index[(rec["user_id"], rec["video"])] = idx

    # --- Build correlation arrays (AI conditions only, no No Match / no-AI) ---
    entries = []  # (precomp_idx, time_seconds, ai_condition)
    skipped_noai = 0
    unmatched_ai = 0
    for tr in time_rows:
        t = tr["time_seconds"]
        if np.isnan(t):
            continue
        cond = tr["ai_condition"]
        # Skip no-AI / No Match entirely — contribution score doesn't apply
        if cond == 1 or tr["is_no_match"]:
            skipped_noai += 1
            continue
        if tr["video_key"]:
            key = (tr["user_id"], tr["video_key"])
            pidx = precomp_index.get(key)
            if pidx is not None:
                entries.append((pidx, t, cond))
            else:
                unmatched_ai += 1
        else:
            unmatched_ai += 1

    idx_all = list(range(len(entries)))
    idx_low = [i for i, e in enumerate(entries) if e[2] == 2]
    idx_high = [i for i, e in enumerate(entries) if e[2] == 3]

    times_all = np.array([entries[i][1] for i in idx_all])
    times_low = np.array([entries[i][1] for i in idx_low])
    times_high = np.array([entries[i][1] for i in idx_high])

    print(f"\n  Correlation entries: {len(entries)} (AI conditions only)")
    print(f"    low-prompt (cond 2): {len(idx_low)}")
    print(f"    high-prompt (cond 3):{len(idx_high)}")
    print(f"    no-AI excluded:      {skipped_noai}")
    print(f"    unmatched (skipped): {unmatched_ai}")

    optimize_map = {
        "all": (idx_all, times_all),
        "low": (idx_low, times_low),
        "high": (idx_high, times_high),
    }
    opt_indices, opt_times = optimize_map[args.optimize]
    print(f"\n  Optimizing on: {args.optimize} ({len(opt_indices)} entries)")

    # --- Grid ---
    if args.unconstrained:
        retention_combos, text_combos = generate_unconstrained_grid()
        grid_mode = "UNCONSTRAINED"
    else:
        retention_combos, text_combos = generate_constrained_grid()
        grid_mode = "CONSTRAINED (text≈time, all text subs ≥ 0.10)"

    total = len(retention_combos) * len(text_combos)
    print(f"\nGrid mode: {grid_mode}")
    print(f"Grid: {len(retention_combos)} retention x {len(text_combos)} text = {total} combos")
    print("Running grid search...\n")

    grid_results = []
    best_score = -np.inf
    best_row = None

    for count, ((w_text, w_time, w_pb, w_voice), (w_lex, w_sem, w_sty)) in enumerate(
        itertools.product(retention_combos, text_combos)
    ):
        if count % 2000 == 0 and count > 0:
            print(f"  {count}/{total} ({count/total*100:.0f}%)")

        ai_attrs_full = np.empty(len(entries))
        for i, (pidx, t, cond) in enumerate(entries):
            ai_attrs_full[i] = score_record(
                precomputed[pidx], w_text, w_time, w_pb, w_voice,
                w_lex, w_sem, w_sty)

        attrs_opt = ai_attrs_full[opt_indices]
        if np.std(attrs_opt) < 1e-10:
            continue

        pr_all, pp_all, sr_all, sp_all = safe_corr(ai_attrs_full[idx_all], times_all)
        pr_low, pp_low, sr_low, sp_low = safe_corr(ai_attrs_full[idx_low], times_low)
        pr_high, pp_high, sr_high, sp_high = safe_corr(ai_attrs_full[idx_high], times_high)

        pr_opt, pp_opt, sr_opt, sp_opt = safe_corr(attrs_opt, opt_times)
        r_val = sr_opt if args.metric == "spearman" else pr_opt

        if args.direction == "negative":
            score = -r_val
        elif args.direction == "positive":
            score = r_val
        else:
            score = abs(r_val)

        row = {
            "w_text": w_text, "w_time": w_time, "w_playback": w_pb, "w_voice": w_voice,
            "w_lexical": w_lex, "w_semantic": w_sem, "w_stylistic": w_sty,
            # All AI conditions (low + high)
            "pearson_r_all": round(pr_all, 6), "pearson_p_all": round(pp_all, 6),
            "spearman_r_all": round(sr_all, 6), "spearman_p_all": round(sp_all, 6),
            "n_all": len(idx_all),
            # Low prompt only
            "pearson_r_low": round(pr_low, 6), "pearson_p_low": round(pp_low, 6),
            "spearman_r_low": round(sr_low, 6), "spearman_p_low": round(sp_low, 6),
            "n_low": len(idx_low),
            # High prompt only
            "pearson_r_high": round(pr_high, 6), "pearson_p_high": round(pp_high, 6),
            "spearman_r_high": round(sr_high, 6), "spearman_p_high": round(sp_high, 6),
            "n_high": len(idx_high),
            "opt_score": round(score, 6),
        }
        grid_results.append(row)

        if score > best_score:
            best_score = score
            best_row = row

    # --- Sort & save ---
    grid_results.sort(key=lambda x: -x["opt_score"])

    grid_csv = os.path.join(args.output_dir, "grid_search_results.csv")
    with open(grid_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(grid_results[0].keys()))
        w.writeheader()
        w.writerows(grid_results)
    print(f"\nAll {len(grid_results)} grid results saved to: {grid_csv}")

    # --- Best config: full merged output ---
    bc = best_row
    contrib_lookup_scored = {}
    for rec in precomputed:
        ai_attr = score_record(rec, bc["w_text"], bc["w_time"], bc["w_playback"],
                               bc["w_voice"], bc["w_lexical"], bc["w_semantic"],
                               bc["w_stylistic"])
        contrib_lookup_scored[(rec["user_id"], rec["video"])] = {
            "AI_attribution": round(ai_attr, 6),
            "Human_contribution": round(1 - ai_attr, 6),
        }

    merged = []
    for tr in time_rows:
        # Skip no-AI / No Match — not part of the analysis
        if tr["ai_condition"] == 1 or tr["is_no_match"]:
            continue
        row = {
            "Participant number": tr["participant"],
            "ID": tr["user_id"],
            "Prev Audio description": tr["prev_ad"],
            "Video number": tr["video_number"],
            "AI condition": tr["ai_condition"],
            "time to complete": tr["time_seconds"],
            "video_key": tr["video_key"],
        }
        if tr["video_key"]:
            key = (tr["user_id"], tr["video_key"])
            contrib = contrib_lookup_scored.get(key)
            if contrib:
                row["AI_attribution"] = contrib["AI_attribution"]
                row["Human_contribution"] = contrib["Human_contribution"]
            else:
                row["AI_attribution"] = ""
                row["Human_contribution"] = ""
        else:
            row["AI_attribution"] = ""
            row["Human_contribution"] = ""
        merged.append(row)

    merged.sort(key=lambda x: (x.get("Participant number") or 0,
                                x.get("Video number") or 0))

    merged_csv = os.path.join(args.output_dir, "best_contribution_merged.csv")
    fieldnames = ['Participant number', 'ID', 'Prev Audio description',
                  'Video number', 'AI condition', 'time to complete',
                  'AI_attribution', 'Human_contribution', 'video_key']
    with open(merged_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(merged)

    best_contrib = []
    for rec in precomputed:
        key = (rec["user_id"], rec["video"])
        sc = contrib_lookup_scored[key]
        best_contrib.append({
            "video": rec["video"], "user_id": rec["user_id"],
            "human_file": rec.get("human_file", ""),
            "ai_clips": rec["ai_clips"], "human_clips": rec["human_clips"],
            "matched": rec["matched"], "deleted": rec["deleted"],
            "inserted": rec["inserted"],
            "AI_attribution": sc["AI_attribution"],
            "Human_contribution": sc["Human_contribution"],
        })
    contrib_csv = os.path.join(args.output_dir, "best_contribution_scores.csv")
    with open(contrib_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(best_contrib[0].keys()))
        w.writeheader()
        w.writerows(best_contrib)

    # --- Print ---
    m = args.metric
    r_key = f"{m}_r"
    print(f"\n{'='*85}")
    print(f"TOP 10 CONFIGURATIONS (optimize: {args.optimize}, metric: {m}, mode: {grid_mode})")
    print(f"{'='*85}")
    print(f"  {'#':>3}  {'w_txt':>5} {'w_tim':>5} {'w_pb':>4} {'w_vc':>4} | "
          f"{'w_lx':>4} {'w_sm':>4} {'w_st':>4} | "
          f"{'r_all':>7} {'r_low':>7} {'r_high':>7}")
    print(f"  {'-'*72}")
    for rank, g in enumerate(grid_results[:10], 1):
        print(f"  {rank:>3}  {g['w_text']:>5.2f} {g['w_time']:>5.2f} {g['w_playback']:>4.2f} "
              f"{g['w_voice']:>4.2f} | {g['w_lexical']:>4.2f} {g['w_semantic']:>4.2f} "
              f"{g['w_stylistic']:>4.2f} | "
              f"{g[r_key+'_all']:>7.4f} {g[r_key+'_low']:>7.4f} "
              f"{g[r_key+'_high']:>7.4f}")

    print(f"\n{'='*85}")
    print("BEST CONFIGURATION")
    print(f"{'='*85}")
    print(f"  Retention: W_TEXT={bc['w_text']:.2f}  W_TIME={bc['w_time']:.2f}  "
          f"W_PLAYBACK={bc['w_playback']:.2f}  W_VOICE={bc['w_voice']:.2f}")
    print(f"  Text:      W_LEXICAL={bc['w_lexical']:.2f}  W_SEMANTIC={bc['w_semantic']:.2f}  "
          f"W_STYLISTIC={bc['w_stylistic']:.2f}")
    print(f"  Embeddings: semantic={'BGE-M3' if USE_BGE else 'TF-IDF (fallback)'}, "
          f"stylistic={'LUAR-MUD' if USE_LUAR else 'hand-crafted (fallback)'}")
    print()
    for label, suffix in [("Low + High combined", "all"), ("Low-prompt only", "low"),
                           ("High-prompt only", "high")]:
        pr = bc[f'pearson_r_{suffix}']
        pp_val = bc[f'pearson_p_{suffix}']
        sr = bc[f'spearman_r_{suffix}']
        sp_val = bc[f'spearman_p_{suffix}']
        n = bc[f'n_{suffix}']
        sig_p = " *" if pp_val < 0.05 else ""
        sig_s = " *" if sp_val < 0.05 else ""
        print(f"  {label} (n={n}):")
        print(f"    Pearson  r={pr:>7.4f}  p={pp_val:.4f}{sig_p}")
        print(f"    Spearman r={sr:>7.4f}  p={sp_val:.4f}{sig_s}")

    n_filled = sum(1 for m in merged if m["AI_attribution"] != "")
    n_empty = sum(1 for m in merged if m["AI_attribution"] == "")
    print(f"\n  Merged: {len(merged)} rows ({n_filled} with attribution, {n_empty} unmatched)")
    print(f"\nFiles saved to {args.output_dir}/:")
    print(f"  grid_search_results.csv       - all {len(grid_results)} configs ranked")
    print(f"  best_contribution_scores.csv  - contribution scores (best weights)")
    print(f"  best_contribution_merged.csv  - full merge with time ({len(merged)} rows)")


if __name__ == "__main__":
    main()