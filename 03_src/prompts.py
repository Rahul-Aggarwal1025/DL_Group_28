"""Prompt templates and stop strings for the 4 benchmarks (Ouro base model, completion style)."""

GSM8K_SHOT = (
    "Question: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips "
    "to her friends in May. How many clips did Natalia sell altogether in April and May?\n"
    "Answer: Let's think step by step. In April she sold 48 clips. In May she sold half as many, "
    "48 / 2 = 24 clips. Altogether she sold 48 + 24 = 72 clips. The answer is 72.\n\n"
)

MATH_SHOT = (
    "Problem: What is the value of $\\sqrt{36 \\times \\sqrt{16}}$?\n"
    "Solution: First, $\\sqrt{16} = 4$, so the expression is $\\sqrt{36 \\times 4} = \\sqrt{144} = 12$. "
    "The final answer is $\\boxed{12}$.\n\n"
)


# One worked example (not from HumanEval) showing a stub followed by its filled-in body. Used by the "oneshot" styles
# to stop base Ouro from treating the prompt as a list of API stubs (run004: it kept writing more empty stubs).
CODE_SHOT = (
    "def count_vowels(text: str) -> int:\n"
    "    \"\"\" Return the number of vowels (a, e, i, o, u) in the given text, ignoring case.\n"
    "    >>> count_vowels('Hello')\n"
    "    2\n"
    "    >>> count_vowels('xyz')\n"
    "    0\n"
    "    \"\"\"\n"
    "    return sum(1 for ch in text.lower() if ch in 'aeiou')\n\n\n"
)

MATH_STOPS = ["\nQuestion:", "\nProblem:", "\n\n\n"]
# v2 (after run004): no "\ndef"/"\nclass"/"\n#" stops - in indent styles Ouro rewrites the whole function from
# the top ("\ndef f(...)"), which those stops cut to an empty answer (88/124 HumanEval failures).
CODE_STOPS_HE = ["\n```", "\nif __name__", "\nprint(", "\nassert", "\n\n\n\n"]
CODE_STOPS_MBPP = ["\nassert", "\nif __name__", "\nprint(", "\n```", '\n"""', "\n\n\n\n"]

BENCHES = {
    "gsm8k":     dict(file="gsm8k_300.jsonl",         kind="math", max_new=256, stops=MATH_STOPS, dev="../dev/gsm8k_dev_200.jsonl", rest="../rest/gsm8k_rest_1019.jsonl"),
    "math500":   dict(file="math500_100.jsonl",       kind="math", max_new=512, stops=MATH_STOPS, dev="../dev/math_dev_100.jsonl", rest="../rest/math500_rest_400.jsonl"),
    "humaneval": dict(file="humanevalplus_164.jsonl", kind="code", max_new=320, stops=CODE_STOPS_HE, style="raw"),
    "mbpp":      dict(file="mbppplus_150.jsonl",      kind="code", max_new=256, stops=CODE_STOPS_MBPP, dev="../dev/mbppplus_dev_100.jsonl", rest="../rest/mbppplus_rest_128.jsonl"),
}
# Dev sets (Run 015+): a bench name with the suffix "-dev" (e.g. "gsm8k-dev", "mbpp-dev") runs the same benchmark settings on
# the dev file instead of the test subset. HumanEval has no dev set.
# Run 023: suffix "-rest" (e.g. "gsm8k-rest") = the rest of the FULL test benchmark (04_data/processed/rest; full = subset + rest).


# Code prompt styles (HumanEval). Pilot: with the raw prompt Ouro emits ``` / stops / starts a new def.
#   raw              : the function signature + docstring as given
#   indent           : raw + 4 spaces, so the model is already inside the function body
#   codeblock        : wrapped in a ```python markdown block
#   codeblock_indent : both
#   oneshot_indent   : a solved example function first, then raw + 4 spaces            (run005)
#   oneshot_codeblock_indent : the same inside a ```python block                       (run005)
#   instruct         : "Complete the following Python function" + prompt in a code block, then the model writes the
#                      whole function in a new code block                              (run005)
# A version suffix like "_v2" only changes the output file name.
def code_prefix(bench, item, style=None):
    """The code the model's completion continues (used to rebuild the program for grading)."""
    style = style or BENCHES[bench].get("style", "raw")
    if "instruct" in style:
        return item["prompt"]          # completion is a full re-definition of the function; the stub just adds imports
    return item["prompt"] + ("    " if "indent" in style else "")


def build_prompt(bench, item, style=None):
    if bench == "gsm8k":
        return GSM8K_SHOT + f"Question: {item['question']}\nAnswer: Let's think step by step."
    if bench == "math500":
        return MATH_SHOT + f"Problem: {item['question']}\nSolution:"
    if bench in ("humaneval", "mbpp"):
        style = style or BENCHES[bench].get("style", "raw")
        if "instruct" in style:
            return ("Complete the following Python function. Write the full implementation.\n\n"
                    "```python\n" + item["prompt"] + "```\n\nSolution:\n```python\n")
        body = (CODE_SHOT if "oneshot" in style else "") + code_prefix(bench, item, style)
        return ("```python\n" if "codeblock" in style else "") + body
    raise ValueError(bench)


def truncate_at_stops(text, stops):
    cut = len(text)
    for s in stops:
        i = text.find(s)
        if i != -1:
            cut = min(cut, i)
    return text[:cut]
