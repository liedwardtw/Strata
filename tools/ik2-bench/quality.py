"""A fixed quality test for the Inkling-2-Mini engine, for judging non-bit-exact changes.

Sends the same prompts to a running Strata server with greedy sampling, checks each
answer against a rule, and writes a JSON report. Comparing two reports shows exactly
which answers a change broke, instead of a vague "quality got worse".

  python quality.py run  <label>      # measure and save quality-<label>.json
  python quality.py diff <a> <b>      # compare two saved reports

Environment: QUALITY_URL (default http://127.0.0.1:8099).
"""
import json
import os
import re
import sys
import time
import urllib.request

URL = os.environ.get("QUALITY_URL", "http://127.0.0.1:8099")
HERE = os.path.dirname(os.path.abspath(__file__))

# name, prompt, max_tokens, checker (returns True/False), what a failure means
CASES = [
    ("math_17x23", "What is 17 times 23? Answer with the number only.", 48,
     lambda t: re.search(r"\b391\b", t) is not None, "arithmetic"),
    ("math_chain", "A train travels 63 km in 45 minutes. At the same speed, how far does it go in 1 hour and 20 minutes? Answer with the number only.", 64,
     lambda t: re.search(r"\b112\b", t) is not None, "two-step arithmetic"),
    ("code_py", "Write a Python function is_prime(n) that returns True when n is prime. Output only the code.", 160,
     lambda t: "def is_prime" in t and "return" in t, "code shape"),
    ("code_bug", "This Python code is wrong:\n\ndef mean(xs):\n    return sum(xs) / len(xs) + 1\n\nWhat single token must be removed to fix it? Answer with the token only.", 32,
     lambda t: "+" in t, "debugging"),
    ("json_out", 'Reply with only this JSON and nothing else: {"city": "Taipei", "population": 2600000, "coastal": true}', 96,
     lambda t: _json_ok(t), "instruction following / format"),
    ("logic", "All Bloops are Razzies. No Razzies are Green. Are any Bloops Green? Answer yes or no, then one sentence.", 96,
     lambda t: re.search(r"\bno\b", t.lower()) is not None, "deduction"),
    ("recall", "What is the capital of Australia? Answer with the city name only.", 32,
     lambda t: "canberra" in t.lower(), "factual recall"),
    ("zh_reply", "用繁體中文回答：台北 101 大樓有幾層樓？只回答數字。", 48,
     lambda t: "101" in t, "Chinese + factual"),
    ("zh_translate", "把這句話翻成英文，只輸出譯文：這個引擎在長上下文下會變慢。", 64,
     lambda t: re.search(r"(engine|model)", t.lower()) is not None and re.search(r"(slow|slower|slows)", t.lower()) is not None, "translation"),
    ("needle", "Read this list and answer the question.\n" +
     "\n".join("item %d: value %d" % (i, i * 7) for i in range(1, 121)) +
     "\n\nWhich item has value 434? Answer with the item number only.", 48,
     lambda t: re.search(r"\b62\b", t) is not None, "long-context retrieval"),
    ("no_loop", "Name three colours, one per line, and nothing else.", 48,
     lambda t: _no_loop(t), "degenerate repetition"),
]


def _json_ok(text):
    for m in re.finditer(r"\{.*\}", text, re.S):
        try:
            d = json.loads(m.group(0))
        except Exception:
            continue
        if isinstance(d, dict) and d.get("city") == "Taipei" and int(d.get("population", 0)) == 2600000:
            return True
    return False


def _no_loop(text):
    words = re.findall(r"[a-z]+", text.lower())
    if len(words) < 2:
        return False
    # a degenerate answer repeats one word over and over
    return len(set(words)) >= max(2, len(words) // 4)


def ask(prompt, max_tokens):
    # The model thinks before it answers, and the server caps the thinking at 256 tokens,
    # so a small max_tokens truncates the answer and the test measures truncation instead
    # of quality. Always leave room for the answer after the thinking.
    max_tokens = max(int(max_tokens) * 4, 448)
    body = json.dumps({
        "model": "inkling-2-mini",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
    }).encode()
    req = urllib.request.Request(URL + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)
    dt = time.time() - t0
    ch = d["choices"][0]
    msg = ch.get("message") or {}
    u = d.get("usage") or {}
    return {
        "content": (msg.get("content") or "").strip(),
        "reasoning": (msg.get("reasoning_content") or "").strip(),
        "finish": ch.get("finish_reason"),
        "prompt_tokens": u.get("prompt_tokens"),
        "completion_tokens": u.get("completion_tokens"),
        "wall_s": round(dt, 2),
    }


def run(label):
    out = {"label": label, "when": time.strftime("%Y-%m-%d %H:%M:%S"), "url": URL, "cases": []}
    passed = 0
    for name, prompt, mx, check, what in CASES:
        r = ask(prompt, mx)
        ok = False
        try:
            ok = bool(check(r["content"]))
        except Exception as e:
            r["checker_error"] = str(e)
        r.update(name=name, what=what, pass_=ok, prompt=prompt[:120])
        out["cases"].append(r)
        passed += ok
        print("%-14s %-4s %5.1fs %s" % (name, "PASS" if ok else "FAIL", r["wall_s"], r["content"][:70].replace("\n", " ")))
    out["passed"] = passed
    out["total"] = len(CASES)
    path = os.path.join(HERE, "quality-%s.json" % label)
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("\n%s: %d/%d passed  -> %s" % (label, passed, len(CASES), path))


def load(label):
    return json.load(open(os.path.join(HERE, "quality-%s.json" % label), encoding="utf-8"))


def diff(a, b):
    A, B = load(a), load(b)
    print("%-14s %-8s %-8s %s" % ("case", a, b, "same answer?"))
    same = 0
    for ca, cb in zip(A["cases"], B["cases"]):
        eq = ca["content"] == cb["content"]
        same += eq
        print("%-14s %-8s %-8s %s" % (ca["name"], "PASS" if ca["pass_"] else "FAIL",
                                      "PASS" if cb["pass_"] else "FAIL",
                                      "identical" if eq else "DIFFERENT"))
    print("\n%s %d/%d   %s %d/%d   identical answers %d/%d"
          % (a, A["passed"], A["total"], b, B["passed"], B["total"], same, len(A["cases"])))
    broken = [ca["name"] for ca, cb in zip(A["cases"], B["cases"]) if ca["pass_"] and not cb["pass_"]]
    if broken:
        print("broken by %s: %s" % (b, ", ".join(broken)))


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        raise SystemExit(0)
    if sys.argv[1] == "run":
        run(sys.argv[2] if len(sys.argv) > 2 else "current")
    elif sys.argv[1] == "diff":
        diff(sys.argv[2], sys.argv[3])
    else:
        print(__doc__)
        raise SystemExit(2)
