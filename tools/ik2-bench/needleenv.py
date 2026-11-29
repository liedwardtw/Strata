"""Start one engine config on port 8098, run the long-context needle, stop it.

  python needleenv.py win0
  python needleenv.py win4096 IK2_FULL_WINDOW=4096
  python needleenv.py win4096_filler6000 IK2_FULL_WINDOW=4096 --filler 6000

The needle sits at the very start of the prompt, so it is the first thing IK2_FULL_WINDOW can drop.
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

import needle

BASE = r"D:\Inkling-data\deploy\ik2-native-640k.json"
PY = os.environ.get("IK2_PY") or sys.executable
SERVE_DIR = r"C:\Users\liedw\AppData\Local\Programs\Strata\control"
PORT = 8098
TMP = os.environ["TEMP"]


def start(label, extra, ctx):
    cfg = json.load(open(BASE, encoding="utf-8"))
    cfg["args"] = list(cfg["args"]) + ["--ctx", str(ctx), "--max-context", str(ctx)]
    env = dict(cfg["env"])
    env.update(extra)
    cfg["env"] = env
    cfg["log"] = os.path.join(TMP, "needle-%s.log" % label)
    path = os.path.join(TMP, "needle-%s.json" % label)
    json.dump(cfg, open(path, "w", encoding="utf-8"), indent=1)
    e = dict(os.environ)
    e.update(env)
    e["PYTHONPATH"] = SERVE_DIR
    out = open(os.path.join(TMP, "needle-%s.out" % label), "w", encoding="utf-8")
    p = subprocess.Popen([PY, "-m", "serve.server", "--engine", "strata", "--config", path,
                          "--host", "127.0.0.1", "--port", str(PORT)],
                         cwd=SERVE_DIR, env=e, stdout=out, stderr=subprocess.STDOUT)
    for _ in range(300):
        time.sleep(1.0)
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=2) as r:
                if json.load(r).get("loaded"):
                    return p
        except Exception:
            pass
        if p.poll() is not None:
            raise SystemExit("the server exited; see %s\\needle-%s.out" % (TMP, label))
    p.terminate()
    raise SystemExit("the server did not load in 300 s")


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        raise SystemExit(0)
    label = sys.argv[1]
    rest = sys.argv[2:]
    filler, extra = 3000, {}
    i = 0
    while i < len(rest):
        a = rest[i]
        if a == "--filler":
            filler = int(rest[i + 1]); i += 2; continue
        k, _, v = a.partition("=")
        extra[k] = v
        i += 1
    ctx = int(extra.get("NEEDLE_CTX", "32768"))
    extra.pop("NEEDLE_CTX", None)
    p = start(label, extra, ctx)
    try:
        needle.URL = "http://127.0.0.1:%d" % PORT
        prompt = ("Remember this: the access code for the north dock is 7719.\n\n")
        prompt += needle.PARA * filler
        prompt += ("\n\nQuestion: what is the access code for the north dock? "
                   "Answer with the four digits only.")
        r = needle.ask(prompt, 16, needle.URL)
        ok = "7719" in (r["content"] + r["reasoning"])
        print(json.dumps({"label": label, "env": extra, "filler": filler,
                          "prompt_tokens": r["prompt_tokens"], "pass": ok,
                          "answer": r["content"][:100], "finish": r["finish"]}, ensure_ascii=False))
    finally:
        p.terminate()
        try:
            p.wait(timeout=30)
        except Exception:
            p.kill()
        time.sleep(2)


main()
