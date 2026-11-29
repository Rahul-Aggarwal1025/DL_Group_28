# Builds translator_train_math.jsonl: 800 MATH problems from the ORIGINAL MATH train split (ids "train/..."), 160 per
# level, for translator v4 training (Run 014). Source: OpenAI PRM800K math_splits (github.com/openai/prm800k), whose
# train file = MATH minus the MATH-500 test problems. Checks: no overlap with MATH-500 (ids or problem text) or with
# our 100-problem eval subset. Only the problem text is used (the model's own 4-loop output is the training target).
import json, random, collections
from pathlib import Path
P = Path(__file__).resolve().parents[3]
raw = [json.loads(l) for l in open(P / "04_data/raw/train/math_prm800k_train.jsonl", encoding="utf-8")]
test = [json.loads(l) for l in open(P / "04_data/raw/train/math500_prm800k_test.jsonl", encoding="utf-8")]
sub = [json.loads(l) for l in open(P / "04_data/processed/subsets/math500_100.jsonl", encoding="utf-8")]
norm = lambda t: " ".join(t.split()).lower()
bad_ids = {r["unique_id"] for r in test} | {r["id"] for r in sub}
bad_txt = {norm(r["problem"]) for r in test} | {norm(r["question"]) for r in sub}
pool = [r for r in raw if r["unique_id"].startswith("train/") and r["unique_id"] not in bad_ids
        and norm(r["problem"]) not in bad_txt and len(r["problem"]) <= 1200]
rng = random.Random(0); rng.shuffle(pool)
by_lvl = collections.defaultdict(list)
for r in pool: by_lvl[r["level"]].append(r)
sel = [r for lv in sorted(by_lvl) for r in by_lvl[lv][:160]]
rng.shuffle(sel)
out = P / "04_data/processed/translator/translator_train_math.jsonl"
with open(out, "w", encoding="utf-8") as f:
    for r in sel:
        f.write(json.dumps({"id": "math_train/" + r["unique_id"], "bench": "math500", "question": r["problem"],
                            "level": r["level"], "subject": r["subject"]}) + "\n")
print(f"pool {len(pool)} (MATH train split, no MATH-500 overlap) -> wrote {len(sel)} to {out.name}",
      dict(collections.Counter(r["level"] for r in sel)))
