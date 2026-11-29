"""Answer extraction + grading.

Maths: extract_* work everywhere; grade_math uses math_verify when installed (official grading),
otherwise a normalised string match (used only for live 'approx' progress on the laptop).
Code: grade_code needs evalplus (run in an isolated Linux sandbox, not on the laptop).
"""
import re

NUM = r"-?\d[\d,]*\.?\d*"


def _to_num(s):
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def extract_gsm8k(text):
    """Number after the last 'The answer is', else the last number in the text."""
    hits = re.findall(r"answer is[:\s]*\$?\s*(" + NUM + ")", text, flags=re.I)
    if hits:
        return hits[-1].replace(",", "").rstrip(".")
    nums = re.findall(NUM, text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def grade_gsm8k(text, gold):
    pred = extract_gsm8k(text)
    if pred is None:
        return False, None
    p, g = _to_num(pred), _to_num(str(gold))
    return (p is not None and g is not None and abs(p - g) < 1e-6), pred


def extract_boxed(text):
    """Content of the last \\boxed{...} (balanced braces); fallback 'answer is X'."""
    i = text.rfind("\\boxed")
    if i != -1:
        j = text.find("{", i)
        if j != -1:
            depth, k = 0, j
            while k < len(text):
                if text[k] == "{":
                    depth += 1
                elif text[k] == "}":
                    depth -= 1
                    if depth == 0:
                        return text[j + 1:k]
                k += 1
    m = re.findall(r"answer is[:\s]*\$?([^\n$]+?)\$?\s*(?:\.|$)", text, flags=re.I)
    return m[-1].strip() if m else None


def _norm(s):
    s = s.replace(" ", "").replace("\\left", "").replace("\\right", "").replace("\\!", "")
    s = s.replace("dfrac", "frac").replace("tfrac", "frac").replace("^\\circ", "").replace("^{\\circ}", "")
    s = re.sub(r"\\text\{(.*?)\}", r"\1", s)
    return s.strip("$.").lower()


def grade_math(text, gold):
    pred = extract_boxed(text)
    if pred is None:
        return False, None
    try:
        from math_verify import parse, verify
        return bool(verify(parse("$" + gold + "$"), parse("$" + pred + "$"))), pred
    except ImportError:
        return _norm(pred) == _norm(gold), pred


def code_solution(prompt, completion):
    """Program = stub + model completion, with any markdown code-fence lines removed."""
    lines = [l for l in (prompt + completion).split("\n") if not l.strip().startswith("```")]
    return "\n".join(lines)


def grade_code(dataset, samples, parallel=2):
    """samples: list of dicts {id, solution}. Returns {id: {"base": bool, "plus": bool}} (EvalPlus)."""
    from concurrent.futures import ProcessPoolExecutor
    from evalplus.data import get_human_eval_plus, get_human_eval_plus_hash, get_mbpp_plus, get_mbpp_plus_hash
    from evalplus.evaluate import get_groundtruth, check_correctness, MBPP_OUTPUT_NOT_NONE_TASKS
    from evalplus.sanitize import sanitize
    from evalplus.eval import PASS
    if dataset == "humaneval":
        problems = get_human_eval_plus(); gt = get_groundtruth(problems, get_human_eval_plus_hash(), [])
    else:
        problems = get_mbpp_plus(); gt = get_groundtruth(problems, get_mbpp_plus_hash(), MBPP_OUTPUT_NOT_NONE_TASKS)
    out = {}
    with ProcessPoolExecutor(max_workers=parallel) as ex:
        futs = {}
        for i, s in enumerate(samples):
            p = problems[s["id"]]
            code = sanitize(s["solution"], p["entry_point"])
            futs[s["id"]] = ex.submit(check_correctness, dataset, i, p, code, gt[s["id"]])
        for tid, f in futs.items():
            r = f.result()
            base_ok = r["base"][0] == PASS
            plus_ok = base_ok and r["plus"][0] == PASS
            out[tid] = {"base": base_ok, "plus": plus_ok}
    return out
