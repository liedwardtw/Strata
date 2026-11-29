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
CFG = json.load(open(CFG_PATH, encoding="utf-8"))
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
