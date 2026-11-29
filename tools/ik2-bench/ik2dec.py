"""Measure and profile AR decode (the single-token path), one config per run.

  python ik2dec.py --gen 128                          # plain decode speed, CUDA graph on
  python ik2dec.py --gen 128 --env IK2_PROF_FAST=1 --env IK2_GRAPH=0   # 13-phase profile
  python ik2dec.py --gen 128 --env IK2_MV_NW=6        # one knob at a time

The prompt is short, so the read costs little and decode_ms is almost all decode. The
engine prints its RESIDENT DECODE PROFILE (IK2_PROF_FAST=1) when it exits, so QUIT and wait.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time

CFG_PATH = os.environ.get("IK2_CFG") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "ik2-native-640k.json")
def load_cfg():
    """The engine config the launcher writes: IK2_CFG, or a copy beside this script."""
    try:
        with open(CFG_PATH, encoding="utf-8") as fh:
            return json.load(fh)
    except OSError:
        raise SystemExit("no engine config at %s - set IK2_CFG (see README.md)" % CFG_PATH)


class _LazyCfg(dict):
    """Loaded on first use, so --help works without a config beside the script."""

    def _load(self):
        if not dict.__len__(self):
            dict.update(self, load_cfg())
        return self

    def __getitem__(self, k):
        return dict.__getitem__(self._load(), k)

    def get(self, k, d=None):
        return dict.get(self._load(), k, d)

    def items(self):
        return dict.items(self._load())

    def keys(self):
        return dict.keys(self._load())

    def __iter__(self):
        return dict.__iter__(self._load())

    def __contains__(self, k):
        return dict.__contains__(self._load(), k)

    def __bool__(self):
        return bool(self._load())


CFG = _LazyCfg()


def build_env(pairs):
    env = dict(os.environ)
    for k, v in (CFG.get("env") or {}).items():
        if k == "PATH":
            env["PATH"] = str(v) + ";" + env.get("PATH", "")
        else:
            env[k] = str(v)
    for item in pairs:
        k, _, v = item.partition("=")
        env[k.strip()] = v
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=64, help="prompt length (keep it small)")
    ap.add_argument("--gen", type=int, default=128, help="tokens to decode")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE, repeatable")
    ap.add_argument("--set-args", default="", help="extra engine arguments")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    argv = list(CFG["args"]) + (args.set_args.split() if args.set_args.strip() else []) + ["--serve"]
    env = build_env(args.env)
    out, err = [], []
    t0 = time.time()
    p = subprocess.Popen([CFG["exe"]] + argv, cwd=CFG.get("cwd") or None, env=env,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, encoding="utf-8", errors="replace", bufsize=1)

    def pump(stream, sink):
        for line in stream:
            sink.append((time.time() - t0, line.rstrip()))

    threading.Thread(target=pump, args=(p.stdout, out), daemon=True).start()
    threading.Thread(target=pump, args=(p.stderr, err), daemon=True).start()

    deadline = time.time() + 420
    while time.time() < deadline and not any(l.startswith("READY") for _, l in out):
        if p.poll() is not None:
            print(json.dumps({"tag": args.tag, "error": "engine exited %s" % p.returncode,
                              "argv": argv,
                              "stdout_tail": [l for _, l in out][-12:],
                              "stderr": [l for _, l in err][-10:]}, ensure_ascii=False, indent=1))
            return 1
        time.sleep(0.25)

    ids = ",".join(str(1000 + (i % 500)) for i in range(args.tokens))
    reps = []
    for rep in range(args.reps):
        mark = len(out)
        started = time.time()
        p.stdin.write("GEN %d %s\n" % (args.gen, ids))
        p.stdin.flush()
        done, deadline = None, time.time() + 600
        while time.time() < deadline:
            for _, line in out[mark:]:
                if line.startswith("DONE "):
                    done = line
                    break
            if done or p.poll() is not None:
                break
            time.sleep(0.05)
        if not done:
            reps.append({"rep": rep, "error": "no DONE", "wall_s": round(time.time() - started, 1)})
            continue
        f = done.split()
        gen, dec_ms = int(f[1]), float(f[4])
        toks = [int(l.split()[1]) for _, l in out[mark:] if l.startswith("T ")]
        reps.append({"rep": rep, "generated": gen, "decode_ms": round(dec_ms, 1),
                     "decode_tok_s": round(gen / (dec_ms / 1e3), 2) if dec_ms > 0 else None,
                     "wall_s": round(time.time() - started, 2), "tokens": toks[:16]})
        mark = len(out)

    try:
        p.stdin.write("QUIT\n")
        p.stdin.flush()
    except Exception:
        pass
    time.sleep(4.0)
    if p.poll() is None:
        p.kill()

    prof = []
    grab = False
    for _, line in out + err:
        if line.startswith("RESIDENT DECODE PROFILE"):
            grab = True
        if grab:
            prof.append(line)
            if len(prof) > 16:
                break
    good = [r["decode_tok_s"] for r in reps if r.get("decode_tok_s")]
    print(json.dumps({"tag": args.tag, "env_overrides": args.env, "prompt_tokens": args.tokens,
                      "gen": args.gen, "reps": reps,
                      "median_decode_tok_s": sorted(good)[len(good) // 2] if good else None,
                      "profile": prof,
                      "startup": [l for _, l in out if l.startswith(("expert cache", "resident:", "kv cache",
                                                                     "EC budget", "experts "))][:6],
                      "stderr_tail": [l for _, l in err][-6:]}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
