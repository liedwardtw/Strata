"""Decode-budget matrix: prompt length x {base, one ablation per phase, graph off}, interleaved, 2 reps.

  python ik2budget.py run  --lengths 64,8192,48000,131072 --reps 2
  python ik2budget.py run  --lengths 48000 --reps 2 --only base,attn
  python ik2budget.py md                      # rebuild decode-budget.md from the json

Raw: C:\\Users\\liedw\\AppData\\Local\\Temp\\decode-budget.json   Table: decode-budget.md
"""
import json
import os
import re
import subprocess
import sys
import time

PY = os.environ.get("IK2_PY") or sys.executable
DEC = r"C:\Users\liedw\AppData\Local\Temp\ik2dec.py"
OUT_JSON = r"C:\Users\liedw\AppData\Local\Temp\decode-budget.json"
OUT_MD = r"C:\Users\liedw\AppData\Local\Temp\decode-budget.md"

GEN = {64: 24, 8192: 16, 48000: 16, 131072: 16}

# name -> extra env.  base = graph on + profiler on (the instrument under test); graph0 = the old launch-by-launch
# cross-check; every other name is IK2_ABLATE=<name>.
VARIANTS = [
    ("base", []),
    ("attn", ["IK2_ABLATE=attn"]),
    ("experts", ["IK2_ABLATE=experts"]),
    ("proj", ["IK2_ABLATE=proj"]),
    ("wo", ["IK2_ABLATE=wo"]),
    ("head", ["IK2_ABLATE=head"]),
    ("router", ["IK2_ABLATE=router"]),
    ("norms", ["IK2_ABLATE=norms"]),
    ("kv", ["IK2_ABLATE=kv"]),
    ("graph0", ["IK2_GRAPH=0"]),
]
PHASES = ["emb_norm", "loop_bank", "input_norm", "proj", "prep_kv", "attn", "wo", "moe_norm", "router_route",
          "experts", "combine", "head", "tail"]
HDR = re.compile(r"RESIDENT DECODE PROFILE \((\d+) tokens, ([\d.]+) ms/token total, in-graph marks (\d+), timed (\d+)\)")
PH = re.compile(r"^\s+(\w+)\s+([\d.]+) ms/token\s+([\d.]+)%")


def run_one(length, name, env_extra, rep, timeout=1800):
    tag = "L%d-%s-r%d" % (length, name, rep)
    cmd = [PY, DEC, "--tokens", str(length), "--gen", str(GEN[length]), "--env", "IK2_PROF_FAST=1"]
    for e in env_extra:
        cmd += ["--env", e]
    cmd += ["--tag", tag]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    dt = time.time() - t0
    obj = None
    i = p.stdout.find("{")
    if i >= 0:
        try:
            obj, _ = json.JSONDecoder().raw_decode(p.stdout[i:])
        except Exception as e:
            obj = {"parse_error": str(e), "stdout_tail": p.stdout[-800:]}
    if obj is None:
        obj = {"error": "no json", "stdout_tail": p.stdout[-1200:], "stderr_tail": p.stderr[-800:]}
    obj["wall_s"] = round(dt, 1)
    obj["length"] = length
    obj["variant"] = name
    obj["rep"] = rep
    obj["env"] = env_extra
    return obj


def profile_of(obj):
    """-> dict(header=(ntok, ms_total, marks, timed), phases={name: ms})"""
    out = {"header": None, "phases": {}}
    for line in obj.get("profile") or []:
        m = HDR.search(line)
        if m:
            out["header"] = {"ntok": int(m.group(1)), "ms_total": float(m.group(2)), "marks": int(m.group(3)),
                             "timed": int(m.group(4))}
            continue
        m = PH.match(line)
        if m:
            out["phases"][m.group(1)] = float(m.group(2))
    return out


def best(obj):
    """the rep's decode numbers: median of its reps list (one GEN per process, so one entry)"""
    reps = [r for r in obj.get("reps") or [] if r.get("decode_tok_s")]
    if not reps:
        return None
    r = reps[0]
    return {"ms_per_token": r["decode_ms"] / r["generated"], "tok_s": r["decode_tok_s"], "generated": r["generated"]}


def load():
    if os.path.exists(OUT_JSON):
        return json.load(open(OUT_JSON, encoding="utf-8"))
    return []


def save(rows):
    json.dump(rows, open(OUT_JSON, "w", encoding="utf-8"), indent=1, ensure_ascii=False)


def cmd_run(argv):
    lengths = [int(x) for x in _opt(argv, "--lengths", "64,8192,48000,131072").split(",")]
    reps = int(_opt(argv, "--reps", "2"))
    only = _opt(argv, "--only", "")
    variants = [v for v in VARIANTS if not only or v[0] in only.split(",")]
    rows = load()
    done = {(r["length"], r["variant"], r["rep"]) for r in rows}
    for length in lengths:
        for rep in range(1, reps + 1):
            for name, env in variants:   # interleaved: every variant once, then the next rep
                if (length, name, rep) in done:
                    print("skip", length, name, rep, flush=True)
                    continue
                obj = run_one(length, name, env, rep)
                b = best(obj)
                pr = profile_of(obj)
                obj["best"] = b
                obj["prof"] = pr
                rows.append(obj)
                save(rows)
                hdr = pr["header"]
                print("L%-6d %-8s r%d  %s  %s" % (
                    length, name, rep,
                    ("%.2f tok/s %.2f ms/tok" % (b["tok_s"], b["ms_per_token"])) if b else "NO DECODE",
                    ("marks=%d timed=%d sum=%.2f" % (hdr["marks"], hdr["timed"], hdr["ms_total"])) if hdr else "no profile"),
                    flush=True)
    return 0


def _opt(argv, name, dflt):
    if name in argv:
        return argv[argv.index(name) + 1]
    return dflt


def cmd_md(argv):
    rows = load()
    by = {}
    for r in rows:
        if not r.get("best"):
            continue
        by.setdefault((r["length"], r["variant"]), []).append(r)
    lengths = sorted({k[0] for k in by})
    lines = []
    lines.append("# IK2 decode budget (RX 7900 XTX, Inkling-2-Mini Q4_K_XL, INT4 experts + INT4 KV)\n")
    lines.append("Command per run: `python ik2dec.py --tokens L --gen G --env IK2_PROF_FAST=1 [--env ...]`")
    lines.append("(production config `D:\\Inkling-data\\deploy\\ik2-native-640k.json`, `--serve`, one GEN per process).")
    lines.append("`graph0` = `IK2_GRAPH=0`; every other variant is graph on, plus `IK2_ABLATE=<name>` where named.\n")

    # ---- per-length base numbers and phase table (graph on)
    lines.append("## 1. Base: ms/token and tok/s per prompt length (graph on, profiler on), both reps\n")
    lines.append("| length | gen | rep | ms/token | tok/s | phase sum ms | sum/base | marks | timed |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for L in lengths:
        for r in sorted(by.get((L, "base"), []), key=lambda x: x["rep"]):
            b, h = r["best"], r["prof"]["header"]
            lines.append("| %d | %d | %d | %.3f | %.2f | %s | %s | %s | %s |" % (
                L, b["generated"], r["rep"], b["ms_per_token"], b["tok_s"],
                "%.3f" % h["ms_total"] if h else "-",
                "%.1f%%" % (100 * h["ms_total"] / b["ms_per_token"]) if h else "-",
                h["marks"] if h else "-", h["timed"] if h else "-"))
    lines.append("")

    lines.append("## 2. Phase table, graph on (ms/token, and % of the phase sum); rep 1 / rep 2\n")
    lines.append("| phase | " + " | ".join("%d" % L for L in lengths) + " |")
    lines.append("|---|" + "---|" * len(lengths))
    for ph in PHASES:
        cells = []
        for L in lengths:
            rs = sorted(by.get((L, "base"), []), key=lambda x: x["rep"])
            vals = [r["prof"]["phases"].get(ph, 0.0) for r in rs]
            tots = [r["prof"]["header"]["ms_total"] for r in rs if r["prof"]["header"]]
            if not vals:
                cells.append("-")
                continue
            pcts = ["%.1f%%" % (100 * v / t) if t else "-" for v, t in zip(vals, tots)]
            cells.append(" / ".join("%.3f (%s)" % (v, p) for v, p in zip(vals, pcts)))
        lines.append("| %s | %s |" % (ph, " | ".join(cells)))
    lines.append("| **sum** | " + " | ".join(
        " / ".join("%.3f" % r["prof"]["header"]["ms_total"] for r in sorted(by.get((L, "base"), []), key=lambda x: x["rep"]))
        if by.get((L, "base")) else "-" for L in lengths) + " |")
    lines.append("")

    # ---- ablations vs events
    lines.append("## 3. Ablation vs event timing (ms/token, mean of the reps; delta = base - ablated)\n")
    for L in lengths:
        lines.append("### %d tokens\n" % L)
        lines.append("| phase | event ms | ablation delta ms | disagreement | base ms/token | ablated ms/token |")
        lines.append("|---|---|---|---|---|---|")
        base_rs = sorted(by.get((L, "base"), []), key=lambda x: x["rep"])
        if not base_rs:
            lines.append("| - | - | - | - | - | - |")
            continue
        base_ms = sum(r["best"]["ms_per_token"] for r in base_rs) / len(base_rs)
        for ph in ["attn", "experts", "proj", "wo", "head", "router", "norms", "kv"]:
            rs = sorted(by.get((L, ph), []), key=lambda x: x["rep"])
            if not rs:
                continue
            ab_ms = sum(r["best"]["ms_per_token"] for r in rs) / len(rs)
            delta = base_ms - ab_ms
            ev = sum(r["prof"]["phases"].get(ph if ph != "router" else "router_route", 0.0) for r in base_rs) / len(base_rs)
            if ph == "kv":
                ev_s = "(inside attn)"
            else:
                ev_s = "%.3f" % ev
            dis = ("%+.0f%%" % (100 * (delta - ev) / ev)) if (ph != "kv" and ev) else "-"
            lines.append("| %s | %s | %+.3f | %s | %.3f | %.3f |" % (ph, ev_s, delta, dis, base_ms, ab_ms))
        g0 = sorted(by.get((L, "graph0"), []), key=lambda x: x["rep"])
        if g0:
            lines.append("| graph0 (all launches) | - | %+.3f | - | %.3f | %.3f |" % (
                base_ms - sum(r["best"]["ms_per_token"] for r in g0) / len(g0), base_ms,
                sum(r["best"]["ms_per_token"] for r in g0) / len(g0)))
        lines.append("")

    open(OUT_MD, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("wrote", OUT_MD, len(rows), "rows")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "md"
    sys.exit(cmd_run(sys.argv[2:]) if cmd == "run" else cmd_md(sys.argv[2:]))
