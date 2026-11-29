"""Profile one prefill chunk with the engine's CLI mode (IK2_PROF=1 prints the breakdown on exit).

  python ik2prof.py 4096

The CLI takes the prompt on the command line, so 4096 tokens (about 20 KB of text) fits
under the Windows limit. This is the same chunked forward() the serve path uses, one chunk,
which is the part of a long prompt's read that sets its speed.
"""
import json
import os
import subprocess
import sys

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
if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help"):
    print("usage: ik2prof.py [N] [K=V ...]   # CLI profile of an N-token prompt (IK2_PROF=1)")
    raise SystemExit(0)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 4096

env = dict(os.environ)
for k, v in (CFG.get("env") or {}).items():
    if k == "PATH":
        env["PATH"] = str(v) + ";" + env.get("PATH", "")
    else:
        env[k] = str(v)
env["IK2_PROF"] = "1"
for item in sys.argv[2:]:
    k, _, v = item.partition("=")
    env[k] = v

ids = ",".join(str(1000 + (i % 500)) for i in range(N))
p = subprocess.run([CFG["exe"]] + CFG["args"] + ["--tokens", ids, "--gen", "4"],
                   cwd=CFG.get("cwd") or None, env=env, capture_output=True, text=True,
                   encoding="utf-8", errors="replace", timeout=1800)
for line in p.stdout.splitlines():
    if any(k in line for k in ("PREFILL", "profile", "moe detail", "MoE branch", "generation:", "PFDBG", "FWDDBG")):
        print(line)
print("--- stderr ---")
for line in p.stderr.splitlines()[-6:]:
    print(line)
