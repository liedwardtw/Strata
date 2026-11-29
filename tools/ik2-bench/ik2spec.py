"""Measure the DSpark speculative path in CLI mode (where the engine prints SpecStats).

  python ik2spec.py --ctx 20000 --gen 128
  python ik2spec.py --ctx 20000 --gen 128 --env IK2_BATCH_MOE_DEVICE=1

The engine's CLI tail prints:
  speculative: <steps> steps, <tokens> a step (accepted drafts: ...); drafting <ms> ms a step, verifying <ms> ms
so we report tokens/s, the accept rate, and the draft/verify split.
"""
import argparse
import json
import os
import re
import subprocess
import sys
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
DRAFT = r"D:\Inkling-data\hf-native\mtp.safetensors"


def model_path():
    a = CFG["args"]
    return a[a.index("--model") + 1]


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
    ap.add_argument("--ctx", type=int, default=20000)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--tokens", type=int, default=32, help="prompt length")
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--draft", default=DRAFT)
    ap.add_argument("--no-draft", action="store_true")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--tag", default="")
    ap.add_argument("--timeout", type=int, default=900)
    args = ap.parse_args()

    ids = ",".join(str(1000 + (i % 500)) for i in range(args.tokens))
    argv = ["--model", model_path(), "--ctx", str(args.ctx), "--chunk", str(args.chunk),
            "--tokens", ids, "--gen", str(args.gen)]
    if not args.no_draft:
        argv += ["--draft", args.draft]
    env = build_env(args.env)

    t0 = time.time()
    p = subprocess.run([CFG["exe"]] + argv, cwd=CFG.get("cwd") or None, env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=args.timeout)
    wall = time.time() - t0
    text = (p.stdout or "") + "\n" + (p.stderr or "")

    spec = None
    m = re.search(r"speculative: (\d+) steps, ([\d.]+) tokens a step.*?drafting ([\d.]+) ms a step, verifying ([\d.]+) ms", text)
    if m:
        spec = {"steps": int(m.group(1)), "tokens_a_step": float(m.group(2)),
                "draft_ms": float(m.group(3)), "verify_ms": float(m.group(4))}
    drafter = None
    m2 = re.search(r"drafter: (.*?), ([\d.]+) GiB of VRAM, ([\d.]+) s", text)
    if m2:
        drafter = {"info": m2.group(1), "gib": float(m2.group(2)), "load_s": float(m2.group(3))}
    gen = None
    m3 = re.search(r"generated (\d+) tokens in ([\d.]+) s \(([\d.]+) tok/s\)", text)
    if m3:
        gen = {"tokens": int(m3.group(1)), "seconds": float(m3.group(2)), "tok_s": float(m3.group(3))}
    if not gen:
        m4 = re.search(r"([\d.]+) tok/s", text)
        if m4:
            gen = {"tok_s": float(m4.group(1))}

    out = {"tag": args.tag, "ctx": args.ctx, "chunk": args.chunk, "prompt": args.tokens,
           "gen": args.gen, "draft": None if args.no_draft else args.draft,
           "env_overrides": args.env, "exit": p.returncode, "wall_s": round(wall, 1),
           "drafter": drafter, "spec": spec, "generation": gen,
           "stderr_tail": [l for l in (p.stderr or "").splitlines()[-8:]],
           "stdout_tail": [l for l in (p.stdout or "").splitlines()[-6:]]}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
