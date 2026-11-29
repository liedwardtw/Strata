"""Measure where a cached turn's time goes: send a long prompt, then the same prompt plus a few
tokens, straight to the engine, and print every PP line and the DONE fields.

    python ik2cache.py [--tokens 48422] [--extra 17] [--gen 4]
"""
import argparse
import json
import os
import subprocess
import sys
import time

CFG = os.environ.get("IK2_CFG") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "ik2-native-640k.json")
PY = sys.executable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=48422)
    ap.add_argument("--extra", type=int, default=17)
    ap.add_argument("--gen", type=int, default=4)
    ap.add_argument("--env", action="append", default=[])
    a = ap.parse_args()

    cfg = json.load(open(CFG, encoding="utf-8"))
    env = dict(os.environ)
    env.update({k: str(v) for k, v in (cfg.get("env") or {}).items()})
    for kv in a.env:
        k, _, v = kv.partition("=")
        env[k] = v
    args = [cfg["exe"]] + [str(x) for x in cfg["args"]] + ["--serve"]
    # (a deterministic token stream: the cache matches on tokens, so any filler works)
    base = [(1000 + (i * 37) % 90000) for i in range(a.tokens)]
    more = base + [(200000 + i) for i in range(a.extra)]

    p = subprocess.Popen(args, cwd=cfg.get("cwd") or None, env=env, stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    t0 = time.time()
    for line in p.stdout:
        if line.startswith("READY"):
            break
        if time.time() - t0 > 900:
            print("no READY"); p.kill(); return 1
    print("engine ready in %.1f s" % (time.time() - t0))

    def send(ids, tag):
        p.stdin.write("GEN %d temperature=0 %s\n" % (a.gen, ",".join(map(str, ids))))
        p.stdin.flush()
        pp, done, first = [], None, None
        t = time.time()
        for line in p.stdout:
            if line.startswith("PP"):
                pp.append(line.strip())
            elif line.startswith("VPROF4"):
                print("   " + line.strip())
            elif line.startswith("DONE"):
                done = line.strip()
                break
        el = time.time() - t
        print("\n== %s: %d prompt tokens, wall %.1f s" % (tag, len(ids), el))
        for x in pp:
            f = x.split()
            print("   PP read=%s total=%s chunk_ms=%s tok_s=%s reused=%s" % (f[1], f[2], f[3], f[4], f[5] if len(f) > 5 else "-"))
        print("   DONE %s" % done)

    send(base, "T1 cold")
    send(more, "T2 cached (the same prompt plus %d tokens)" % a.extra)
    p.stdin.write("QUIT\n"); p.stdin.flush()
    try:
        p.wait(timeout=30)
    except Exception:
        p.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
