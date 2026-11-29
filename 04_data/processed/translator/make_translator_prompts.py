# Builds 04_data/processed/translator/translator_train_prompts.jsonl (note-translator training prompts, Run 010).
# Sources (04_data/raw/train): GSM8K train split (openai/grade-school-math train.jsonl) and original MBPP (google-research mbpp.jsonl).
# GSM8K: 2000 random train questions (seed 0). MBPP: every task NOT in MbppPlus (378 excluded) -> 596. No test-set overlap.
# Usage: python make_translator_prompts.py 04_data/raw/train <comma-separated MBPP+ task numbers>
import json, random, sys
data = sys.argv[1]
plus = set(int(x) for x in sys.argv[2].split(","))
rng = random.Random(0)
gsm = [json.loads(l) for l in open(f"{data}/gsm8k_train.jsonl")]
idx = list(range(len(gsm))); rng.shuffle(idx)
rows = []
for i in idx[:2000]:
    rows.append({"id": f"gsm8k_train/{i}", "bench": "gsm8k", "question": gsm[i]["question"]})
mbpp = [json.loads(l) for l in open(f"{data}/mbpp_full.jsonl")]
n_ex = 0
for m in mbpp:
    if m["task_id"] in plus: n_ex += 1; continue
    prompt = '"""\n' + m["text"].strip() + "\n" + m["test_list"][0].strip() + '\n"""\n'
    rows.append({"id": f"mbpp_train/{m['task_id']}", "bench": "mbpp", "prompt": prompt})
print(len(rows), "rows;", n_ex, "MBPP+ tasks excluded;", sum(r["bench"]=="mbpp" for r in rows), "mbpp kept", file=sys.stderr)
with open("translator_train_prompts.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
