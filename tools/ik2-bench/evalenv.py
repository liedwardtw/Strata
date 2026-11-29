"""Measure one engine configuration for both quality and speed, in one engine load.

Starts the Strata server on a spare port with extra environment variables, runs the
fixed quality set from quality.py against it, and stops it again. The daily server on
8099 must be stopped first: two engines do not fit in VRAM.

  python evalenv.py <label> [K=V ...]

Writes quality-<label>.json (same shape as quality.py run) plus a "speed" block with
the mean decode rate over the answers.
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

import quality

BASE = r"D:\Inkling-data\deploy\ik2-native-640k.json"
PY = os.environ.get("IK2_PY") or sys.executable
SERVE_DIR = r"C:\Users\liedw\AppData\Local\Programs\Strata\control"
PORT = 8098
TMP = os.environ["TEMP"]


def start(label, extra):
    cfg = json.load(open(BASE, encoding="utf-8"))
    # EXTRA_ARGS lets a run add engine arguments (e.g. --draft, or a smaller --ctx) without
    # touching the daily config; it is not an environment variable, so keep it out of env.
    if "EXTRA_ARGS" in extra:
        cfg["args"] = list(cfg["args"]) + extra.pop("EXTRA_ARGS").split()
    env = dict(cfg["env"])
    env.update(extra)
    cfg["env"] = env
    cfg["log"] = os.path.join(TMP, "eval-%s.log" % label)
    path = os.path.join(TMP, "eval-%s.json" % label)
    json.dump(cfg, open(path, "w", encoding="utf-8"), indent=1)
    e = dict(os.environ)
    e.update(env)
    e["PYTHONPATH"] = SERVE_DIR
    out = open(os.path.join(TMP, "eval-%s.out" % label), "w", encoding="utf-8")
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
            raise SystemExit("the server exited; see %s\\eval-%s.out" % (TMP, label))
    p.terminate()
    raise SystemExit("the server did not load in 300 s")


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        raise SystemExit(0)
    label = sys.argv[1]
    extra = dict(a.split("=", 1) for a in sys.argv[2:])
    quality.URL = "http://127.0.0.1:%d" % PORT
    p = start(label, extra)
    try:
        out = {"label": label, "when": time.strftime("%Y-%m-%d %H:%M:%S"), "env": extra, "cases": []}
        passed, rates = 0, []
        for name, prompt, mx, check, what in quality.CASES:
            r = quality.ask(prompt, mx)
            ok = False
            try:
                ok = bool(check(r["content"]))
            except Exception as e:
                r["checker_error"] = str(e)
            r.update(name=name, what=what, pass_=ok, prompt=prompt[:120])
            out["cases"].append(r)
            passed += ok
            if r.get("completion_tokens") and r["wall_s"] > 0:
                rates.append(r["completion_tokens"] / r["wall_s"])
            print("%-14s %-4s %5.1fs %s" % (name, "PASS" if ok else "FAIL", r["wall_s"],
                                            r["content"][:60].replace("\n", " ")))
        out["passed"], out["total"] = passed, len(quality.CASES)
        out["speed"] = {"mean_tok_s": round(sum(rates) / len(rates), 1) if rates else None,
                        "samples": len(rates)}
        path = os.path.join(TMP, "quality-%s.json" % label)
        json.dump(out, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        print("\n%s: %d/%d passed, %.1f tok/s (wall) -> %s" % (label, passed, len(quality.CASES),
                                                               out["speed"]["mean_tok_s"] or 0, path))
    finally:
        p.terminate()
        try:
            p.wait(timeout=30)
        except Exception:
            p.kill()
        time.sleep(2)


main()
