"""Measure the ik2 engine's prompt read (prefill) speed directly, one config per run.

The engine is a resident process: it loads once, then each GEN line reads a prompt
and decodes. Every repetition below starts the prompt with a different token, so the
conversation cache can never match and each repetition is a full read of the same
length - the number we want.

  python ik2bench.py --tokens 8192 --reps 3
  python ik2bench.py --tokens 8192 --reps 3 --env IK2_WMMA_GEMM=0 --tag no-wmma
  python ik2bench.py --tokens 8192 --reps 3 --set-args "--prefill 8192"

Prints one JSON object: the per-repetition prompt_ms and tokens/s, the median, and
the decode speed, plus the engine's own startup lines (so a config that failed to
apply is visible).
"""
import argparse
import json
import os
import statistics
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
        if not _:
            raise SystemExit("--env wants KEY=VALUE, got %r" % item)
        env[k.strip()] = v
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=8192, help="prompt length")
    ap.add_argument("--reps", type=int, default=3, help="full reads to time")
    ap.add_argument("--max-new", type=int, default=4, help="tokens to decode after the read")
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE, repeatable")
    ap.add_argument("--set-args", default="", help="extra engine arguments, appended last")
    ap.add_argument("--tag", default="", help="label in the output")
    ap.add_argument("--load-timeout", type=float, default=420.0)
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

    def died():
        return p.poll() is not None

    deadline = time.time() + args.load_timeout
    while time.time() < deadline and not any(l.startswith("READY") for _, l in out):
        if died():
            print(json.dumps({"tag": args.tag, "error": "engine exited %s" % p.returncode,
                              "stdout": [l for _, l in out][-20:],
                              "stderr": [l for _, l in err][-20:]}))
            return 1
        time.sleep(0.25)
    load_s = time.time() - t0
    if not any(l.startswith("READY") for _, l in out):
        print(json.dumps({"tag": args.tag, "error": "no READY in %.0f s" % args.load_timeout,
                          "stdout": [l for _, l in out][-20:]}, ensure_ascii=False))
        return 1

    base = [1000 + (i % 500) for i in range(args.tokens)]
    reps = []
    for rep in range(args.reps):
        # A different first token every time: the prefix can never match a parked conversation.
        ids = [1000 + 137 * (rep + 1) % 4000] + base[1:]
        mark_out, mark_err = len(out), len(err)
        started = time.time()
        p.stdin.write("GEN %d %s\n" % (args.max_new, ",".join(str(i) for i in ids)))
        p.stdin.flush()
        deadline = time.time() + 600
        done = None
        while time.time() < deadline:
            for _, line in out[mark_out:]:
                if line.startswith("DONE "):
                    done = line
                    break
            if done or died():
                break
            time.sleep(0.05)
        wall = time.time() - started
        if not done:
            reps.append({"rep": rep, "error": "no DONE", "wall_s": round(wall, 2)})
            continue
        f = done.split()
        prompt_n, prompt_ms, decode_ms = int(f[2]), float(f[3]), float(f[4])
        pp = [l.split() for _, l in out[mark_out:] if l.startswith("PP ")]
        pps = [float(p[4]) for p in pp]
        # PP <read> <total> <ms> <rate> <reused>: the read positions are cumulative, so the
        # step sizes are their differences (the first step is the first position).
        reads = [int(p[1]) for p in pp]
        steps = sorted({reads[0]} | {b - a for a, b in zip(reads, reads[1:])}) if reads else []
        reps.append({
            "rep": rep,
            "prompt_ms": round(prompt_ms, 1),
            "prompt_tok_s": round(prompt_n / (prompt_ms / 1e3), 1) if prompt_ms > 0 else None,
            "pp_chunk_tok_s": round(statistics.fmean(pps), 1) if pps else None,
            # How many PP lines, and how many tokens each one covered: a handful of big steps is the
            # chunked path, many 512-token steps is the super-chunk path (forward_prefill_sup).
            "pp_lines": len(pp),
            "pp_steps": steps[:6],
            "decode_tok_s": round(int(f[1]) / (decode_ms / 1e3), 1) if decode_ms > 0 else None,
            "done": done,
        })
        mark_out = len(out)

    try:
        p.stdin.write("QUIT\n")
        p.stdin.flush()
    except Exception:
        pass
    # The engine prints its profile (IK2_PROF=1) on the way out, so give it a moment.
    time.sleep(2.5)
    if p.poll() is None:
        p.kill()

    good = [r["prompt_tok_s"] for r in reps if r.get("prompt_tok_s")]
    summary = {
        "tag": args.tag,
        "argv_tail": " ".join(argv[-8:]),
        "env_overrides": args.env,
        "load_s": round(load_s, 1),
        "prompt_tokens": args.tokens,
        "median_prompt_tok_s": round(statistics.median(good), 1) if good else None,
        "best_prompt_tok_s": max(good) if good else None,
        "reps": reps,
        "engine_startup": [l for _, l in out if l.startswith(("strata-ik2:", "conversation cache:", "READY", "INFO"))][:12],
        # IK2_PROF=1 / IK2_STATS=1 output, and the engine's own budget lines: where the time went.
        "profile": [l for _, l in out if any(k in l for k in ("PREFILL", "PROF", "STATS", "moe ", "cache ", "fit("))][:40],
        "stderr_tail": [l for _, l in err][-8:],
        "stdout_tail": [l for _, l in out][-30:],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
