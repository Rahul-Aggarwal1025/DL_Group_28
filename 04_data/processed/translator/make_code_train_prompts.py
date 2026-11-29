# Run 015: extra CODE training prompts for the translator, from KodCode-V1 (Xu et al. 2025, arXiv 2503.02951; 447K synthetic
# Python questions, authors report negligible overlap with HumanEval/MBPP). Only the QUESTION is used: the training target
# is Ouro's own answer, so KodCode's solutions/tests are discarded (one test line is reused as the MBPP-style example).
# Run on the HPC LOGIN node (needs internet; standard library only):
#     ~/venvs/ouro/bin/python 04_data/processed/translator/make_code_train_prompts.py
# Test mode (no internet):  python make_code_train_prompts.py --rows-file fake_rows.jsonl --out-dir /tmp/x
# Steps: fetch ~30K random rows as JSON from the Hugging Face datasets-server (cached in /tmp/$USER/kodcode_rows.jsonl,
# resumable) -> keep easy/medium function-style tasks -> drop anything near HumanEval+/MBPP/MBPP+/dev/earlier training
# (decontam_blocklist.json: same function name, or any shared 10-word window) -> write two prompt styles:
#   MBPP style      (bench "mbpp")              : '"""\n<task>\n<one assert example>\n"""\n'   (same as our MBPP prompts)
#   HumanEval style (bench "humaneval@instruct"): 'def f(...):\n    """ <docstring> """\n'  (stub, used with the instruct template)
# Outputs: translator_train_code.jsonl (2000 = 1000 + 1000) and translator_onpolicy_code.jsonl (200 = 100 + 100).
# Exit code 1 if fewer than 1500 training prompts survive (then nothing downstream should be submitted).
import json, re, sys, os, time, random, hashlib, collections, urllib.request, urllib.error, argparse
from pathlib import Path
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--rows-file", default=None); ap.add_argument("--out-dir", default=str(HERE))
ap.add_argument("--n-requests", type=int, default=300); ap.add_argument("--n-train", type=int, default=1000)
ap.add_argument("--n-onpolicy", type=int, default=100)
a = ap.parse_args()
ALLOWED = {"Prefill", "Filter", "Leetcode", "Algorithm", "Data_Structure", "Evol"}    # function-style (no stdin/library tasks)
API = "https://datasets-server.huggingface.co/rows?dataset=KodCode%2FKodCode-V1&config=default&split=train"

def get(url, tries=6):
    for t in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "course-project"}), timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            wait = 2 ** t * (5 if "429" in str(e) else 1)
            print(f"  request failed ({e}); retry in {wait}s", flush=True); time.sleep(wait)
    raise SystemExit(f"could not fetch {url}")

def fetch_rows():
    cache = Path(f"/tmp/{os.environ.get('USER', 'me')}/kodcode_rows.jsonl"); cache.parent.mkdir(parents=True, exist_ok=True)
    have = {}
    if cache.exists():
        for l in open(cache, encoding="utf-8"):
            try: d = json.loads(l); have[d["_off"]] = True
            except Exception: pass
    first = get(API + "&offset=0&length=1")
    total = first["num_rows_total"]
    offs = sorted(random.Random(0).sample(range(0, total - 100, 100), a.n_requests))
    todo = [o for o in offs if o not in have]
    print(f"KodCode-V1: {total} rows; fetching {len(todo)} of {len(offs)} blocks of 100 (cache {cache})", flush=True)
    with open(cache, "a", encoding="utf-8") as f:
        for i, o in enumerate(todo):
            d = get(API + f"&offset={o}&length=100")
            for r in d["rows"]:
                row = r["row"]; row["_off"] = o; row["_trunc"] = r.get("truncated_cells", [])
                f.write(json.dumps(row) + "\n")
            if (i + 1) % 25 == 0: print(f"  {i + 1}/{len(todo)} blocks", flush=True)
            time.sleep(0.3)
    rows = [json.loads(l) for l in open(cache, encoding="utf-8") if l.strip()]
    return [r for r in rows if r["_off"] in set(offs)]

rows = [json.loads(l) for l in open(a.rows_file, encoding="utf-8")] if a.rows_file else fetch_rows()
bl = json.load(open(HERE / "decontam_blocklist.json"))
bad_names, bad_ng = set(bl["names"]), set(bl["ngrams"])
words = lambda t: re.findall(r"[a-z0-9]+", t.lower())
def grams(t, n=10):
    w = words(t)
    return {hashlib.md5(" ".join(w[i:i + n]).encode()).hexdigest()[:16] for i in range(len(w) - n + 1)}

def assert_example(test, fname):
    for line in test.splitlines():
        s = line.strip()
        if s.startswith("assert ") and f"{fname}(" in s and len(s) <= 160 and s.count("(") == s.count(")") \
                and s.count("[") == s.count("]") and s.count("{") == s.count("}") and not s.endswith(("\\", ",")):
            return s
    return None

TYPING = ("List[", "Dict[", "Tuple[", "Optional[", "Set[", "Union[", "Any", "Callable[")
def he_stub(decl, doc):
    doc = doc.strip().replace('"""', "'''")
    lines = [l.rstrip() for l in doc.splitlines()]
    while lines and not lines[-1]: lines.pop()
    body = "\n".join(("    " + l) if l else "" for l in lines)
    head = "from typing import List, Dict, Tuple, Optional, Set, Union, Any, Callable\n\n\n" if any(t in decl for t in TYPING) else ""
    return head + decl + '\n    """ ' + body.lstrip() + '\n    """\n'

stats = collections.Counter(); cands = []
seen_q = set()
for r in rows:
    stats["rows"] += 1
    q = (r.get("question") or "").strip(); ti = r.get("test_info") or []
    if r.get("_trunc"): stats["drop_truncated"] += 1; continue
    if r.get("subset") not in ALLOWED: stats["drop_subset"] += 1; continue
    if r.get("gpt_difficulty") not in ("easy", "medium"): stats["drop_hard"] += 1; continue
    if not q or len(q) > 700 or re.search(r"input\(\)|stdin|standard input|print the", q, re.I): stats["drop_question"] += 1; continue
    if len(ti) != 1 or not isinstance(ti[0], dict): stats["drop_not_one_function"] += 1; continue
    decl = (ti[0].get("function_declaration") or "").strip()
    fn = (ti[0].get("function_name") or "").strip()
    if not fn:                                   # fallback: name from the def line
        m = re.match(r"def\s+([A-Za-z_]\w*)\s*\(", decl); fn = m.group(1) if m else ""
    if not fn or not re.fullmatch(r"[A-Za-z_]\w*", fn): stats["drop_no_name"] += 1; continue
    if fn in bad_names: stats["drop_name_in_benchmarks"] += 1; continue
    doc = (ti[0].get("docstring") or "").strip()
    if (grams(q) | grams(doc)) & bad_ng: stats["drop_10gram_overlap"] += 1; continue
    key = " ".join(words(q))
    if key in seen_q: stats["drop_duplicate"] += 1; continue
    seen_q.add(key)
    ex = assert_example(r.get("test") or "", fn)
    he_ok = decl.startswith("def ") and decl.endswith(":") and f"def {fn}(" in decl
    cands.append({"qid": r.get("question_id") or hashlib.md5(q.encode()).hexdigest()[:12], "fn": fn, "q": q, "decl": decl,
                  "doc": doc or q, "ex": ex, "he_ok": he_ok, "subset": r.get("subset"), "diff": r.get("gpt_difficulty")})
    stats["candidates"] += 1

random.Random(0).shuffle(cands)
mb, he = [], []
for c in cands:                          # alternate styles; each needs its own pieces
    if len(mb) <= len(he) and c["ex"] and len(" ".join(c["q"].split())) <= 450:
        mb.append({"id": f"kodcode/{c['qid']}", "bench": "mbpp", "entry_point": c["fn"], "subset": c["subset"], "difficulty": c["diff"],
                   "prompt": '"""\n' + " ".join(c["q"].split()) + "\n" + c["ex"] + '\n"""\n'})
    elif c["he_ok"] and len(c["doc"]) <= 700:
        he.append({"id": f"kodcode/{c['qid']}", "bench": "humaneval@instruct", "entry_point": c["fn"], "subset": c["subset"],
                   "difficulty": c["diff"], "prompt": he_stub(c["decl"], c["doc"])})
n_tr, n_op = a.n_train, a.n_onpolicy
train = mb[:n_tr] + he[:n_tr]; onpol = mb[n_tr:n_tr + n_op] + he[n_tr:n_tr + n_op]
random.Random(1).shuffle(train)
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
for name, rr in [("translator_train_code", train), ("translator_onpolicy_code", onpol)]:
    with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rr: f.write(json.dumps(r) + "\n")
print("filter counts:", dict(stats))
print(f"MBPP-style available {len(mb)}, HumanEval-style available {len(he)} -> train {len(train)} "
      f"({sum(r['bench'] == 'mbpp' for r in train)} MBPP-style), on-policy {len(onpol)}")
print("subsets in train:", dict(collections.Counter(r["subset"] for r in train)))
for r in (mb[:1] + he[:1]):
    print("---- example", r["bench"], r["id"]); print(r["prompt"])
if len(train) < 1500:
    print("!! fewer than 1500 training prompts - STOP (do not submit Run 015)"); sys.exit(1)
print("OK")
