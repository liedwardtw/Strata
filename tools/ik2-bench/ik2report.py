"""Render decode-budget.md from decode-budget.json: base numbers, ablation phase budget, graph0 cross-check,
bytes-based headroom.  Run after ik2budget.py run finishes.

  python ik2report.py
"""
import json
import os

OUT_JSON = r"C:\Users\liedw\AppData\Local\Temp\decode-budget.json"
OUT_MD = r"C:\Users\liedw\AppData\Local\Temp\decode-budget.md"

# ---- model constants (GGUF metadata of Inkling-2-Mini-UD-Q4_K_XL + the startup line of the run) --------------
C = 2304           # embedding_length
HD = 24 * 128      # q dim 3072 (head_count 24, key_length 128)
KD = 8 * 128       # kv dim 1024 (head_count_kv 8)
HR = 24 * 16       # relative dim 384
VOCAB = 201024
VISITS = 48        # block_count: 24 physical layers, 6..17 run 3x
EXP_PER_VISIT = 8  # expert_used_count
EXP_FF = 1152
EXP_PARAMS = 3 * EXP_FF * C                      # gate+up+down per expert
DENSE_PARAMS_VISIT = HD + KD + KD + HR + 128     # q,k,v,r,gate rows x C  (wqkvrg)
WO_PARAMS = C * HD
ROUTER_PARAMS = 128 * C
HEAD_PARAMS = VOCAB * C
BPP_Q8 = 1.0625                                  # Q8_0 dense blocks
EXP_GIB = 12.2                                   # startup: "experts 12.2 GiB (1 GPU)"
BPP_EXP = EXP_GIB * (1 << 30) / (24 * 128 * EXP_PARAMS)
BPP_HEAD = 0.536                                 # IK2_INT4_HEAD=1
KV_FULL = 8                                      # sliding_window_pattern: index 5 mod 6 is full attention
KV_SLIDE = VISITS - KV_FULL
SLIDE = 1024
KV_B = 8 * (128 * 0.5 + 2) * 2                   # int4 per-head-scale K+V per token per visit = 1056 B
PEAK_GBS = 960.0

PHASES = ["emb_norm", "loop_bank", "input_norm", "proj", "prep_kv", "attn", "wo", "moe_norm", "router_route",
          "experts", "combine", "head", "tail"]
ABL = [("attn", "attn"), ("experts", "experts"), ("proj", "proj"), ("wo", "wo"), ("head", "head"),
       ("router", "router_route"), ("norms", "emb_norm+input_norm+moe_norm"), ("kv", "prep_kv (inside attn)")]


def gb(x):
    return x / 1e9


def bytes_of(name, ctx):
    """bytes a phase must move per token (weights + KV), by the model's shapes"""
    if name == "experts":
        return VISITS * EXP_PER_VISIT * EXP_PARAMS * BPP_EXP
    if name == "head":
        return HEAD_PARAMS * BPP_HEAD
    if name == "proj":
        return VISITS * DENSE_PARAMS_VISIT * C * BPP_Q8
    if name == "wo":
        return VISITS * WO_PARAMS * BPP_Q8
    if name == "router":
        return VISITS * ROUTER_PARAMS * 2.0          # router16 is FP16, not Q8
    if name == "attn":
        return KV_FULL * min(ctx, 1 << 20) * KV_B + KV_SLIDE * min(ctx, SLIDE) * KV_B
    if name == "norms":
        return VISITS * (10 * C * 4 + 3 * C * 2)     # the residual states + their normed copies
    return 0.0


def load():
    return json.load(open(OUT_JSON, encoding="utf-8"))


def rows_of(rows, L, v):
    return sorted([r for r in rows if r["length"] == L and r["variant"] == v and r.get("best")],
                  key=lambda r: r["rep"])


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def main():
    rows = load()
    lengths = sorted({r["length"] for r in rows})
    out = []
    w = out.append

    w("# IK2 decode budget — Inkling-2-Mini Q4_K_XL on an RX 7900 XTX (gfx1100, HIP/Windows)\n")
    w("Every run: production config `D:\\Inkling-data\\deploy\\ik2-native-640k.json` + `--serve`, one `GEN` per")
    w("process, `IK2_PROF_FAST=1` always; `IK2_ABLATE=<phase>` where named; `graph0` = `IK2_GRAPH=0`.")
    w("Two interleaved reps per (length, variant). Raw rows: `decode-budget.json`.\n")

    # ---- 0. instrument verdict
    hdrs = {}
    for r in rows:
        h = r.get("prof", {}).get("header")
        if h:
            hdrs.setdefault(r["variant"], []).append((h["marks"], h["timed"], h["ms_total"]))
    w("## 0. Instrument verdict\n")
    for v in ["base", "graph0"]:
        if v in hdrs:
            ms = mean([x[2] for x in hdrs[v]])
            w("- `%s`: in-graph marks %d, timed %d, phase sum %.2f ms/token" % (
                v, hdrs[v][0][0], hdrs[v][0][1], ms))
    w("\nThe graph path snapshots the capture's 484-mark table (48 visits x 10 + 4) but every")
    w("`cudaEventElapsedTime` on those event nodes returns non-success, so all 13 phases read 0.000.")
    w("The same events on the launch-by-launch path time every pair (23 tokens x 483 = 11109) and sum to")
    w("within ~2% of the measured ms/token — so the events are valid, event nodes inside a HIP graph are not.")
    w("Part B (ablation) is therefore the instrument used below; the graph0 events are the cross-check.\n")

    # ---- 1. base
    w("## 1. Base: ms/token and tok/s per prompt length (graph on, profiler on)\n")
    w("| prompt tokens | gen | rep | ms/token | tok/s | mean ms/token | mean tok/s |")
    w("|---|---|---|---|---|---|---|")
    base_mean = {}
    for L in lengths:
        rs = rows_of(rows, L, "base")
        if not rs:
            continue
        m = mean([r["best"]["ms_per_token"] for r in rs])
        base_mean[L] = m
        for r in rs:
            w("| %d | %d | %d | %.3f | %.2f | %.3f | %.1f |" % (
                L, r["best"]["generated"], r["rep"], r["best"]["ms_per_token"], r["best"]["tok_s"], m, 1000.0 / m))
    w("")

    # ---- 2. ablation budget
    w("## 2. Phase budget by ablation (ms/token; mean of the 2 reps; %% of that length's base)\n")
    w("| phase ablated | covers | " + " | ".join("%d" % L for L in lengths) + " |")
    w("|---" * (len(lengths) + 2) + "|")
    deltas = {}
    for name, covers in ABL:
        cells = []
        for L in lengths:
            rs = rows_of(rows, L, name)
            if not rs or L not in base_mean:
                cells.append("-")
                continue
            d = base_mean[L] - mean([r["best"]["ms_per_token"] for r in rs])
            deltas[(L, name)] = d
            cells.append("%.2f (%.0f%%)" % (d, 100.0 * d / base_mean[L]))
        w("| `%s` | %s | %s |" % (name, covers, " | ".join(cells)))
    w("")
    w("`norms` covers the three norm/residual blocks the profiler labels emb_norm, input_norm and moe_norm")
    w("(the `attn_res`/`loop_gates` launches ride them, so the row is the profiler's phase, not one kernel).\n")

    # ---- 3. graph0
    w("## 3. graph0 cross-check: the same phases from events, launch-by-launch (ms/token, mean of 2 reps)\n")
    w("| phase | " + " | ".join("%d" % L for L in lengths) + " |")
    w("|---" * (len(lengths) + 1) + "|")
    for ph in PHASES:
        cells = []
        for L in lengths:
            rs = rows_of(rows, L, "graph0")
            if not rs:
                cells.append("-")
                continue
            cells.append("%.2f" % mean([r["prof"]["phases"].get(ph, 0.0) for r in rs]))
        w("| %s | %s |" % (ph, " | ".join(cells)))
    cells = []
    for L in lengths:
        rs = rows_of(rows, L, "graph0")
        cells.append("%.2f" % mean([r["prof"]["header"]["ms_total"] for r in rs]) if rs else "-")
    w("| **sum (events)** | %s |" % " | ".join(cells))
    cells = []
    for L in lengths:
        rs = rows_of(rows, L, "graph0")
        cells.append("%.2f" % mean([r["best"]["ms_per_token"] for r in rs]) if rs else "-")
    w("| **measured ms/token** | %s |" % " | ".join(cells))
    w("")

    # ---- 4. bytes headroom
    w("## 4. Bytes-based headroom (960 GB/s peak on this card)\n")
    w("Weights per token: experts 48 visits x 8 experts x %.2f M params x %.3f B = %.2f GB;" % (
        EXP_PARAMS / 1e6, BPP_EXP, gb(bytes_of("experts", 0))))
    w("dense q/k/v/r/gate %.2f GB + wo %.2f GB + router %.2f GB + head %.2f GB;" % (
        gb(bytes_of("proj", 0)), gb(bytes_of("wo", 0)), gb(bytes_of("router", 0)), gb(bytes_of("head", 0))))
    w("KV (INT4, per-head fp16 scale, 1056 B/token/visit): 8 full-attention visits read the whole context,")
    w("40 sliding visits read 1024 tokens.\n")
    w("| phase | bytes/token @64 | @8192 | @48000 | @131072 | ms @48000 | GB/s @48000 | % of peak |")
    w("|---|---|---|---|---|---|---|---|")
    for name in ["experts", "proj", "wo", "router", "head", "attn"]:
        b = [bytes_of(name, L) for L in (64, 8192, 48000, 131072)]
        d48 = deltas.get((48000, name))
        gbs = gb(b[2]) / (d48 / 1000.0) if d48 else None
        w("| %s | %.3f GB | %.3f GB | %.3f GB | %.3f GB | %s | %s | %s |" % (
            name, gb(b[0]), gb(b[1]), gb(b[2]), gb(b[3]),
            "%.2f" % d48 if d48 else "-", "%.0f" % gbs if gbs else "-",
            "%.0f%%" % (100 * gbs / PEAK_GBS) if gbs else "-"))
    tot = [sum(bytes_of(n, L) for n in ["experts", "proj", "wo", "router", "head", "attn"]) for L in
           (64, 8192, 48000, 131072)]
    w("| **total** | %.2f GB | %.2f GB | %.2f GB | %.2f GB | %.2f | %.0f | %.0f%% |" % (
        gb(tot[0]), gb(tot[1]), gb(tot[2]), gb(tot[3]), base_mean.get(48000, 0),
        gb(tot[2]) / (base_mean.get(48000, 1) / 1000.0),
        100 * gb(tot[2]) / (base_mean.get(48000, 1) / 1000.0) / PEAK_GBS))
    w("")
    w("| prompt tokens | bytes/token | measured ms/token | effective GB/s | % of peak | floor at 960 GB/s | headroom |")
    w("|---|---|---|---|---|---|---|")
    for i, L in enumerate((64, 8192, 48000, 131072)):
        if L not in base_mean:
            continue
        gbs = gb(tot[i]) / (base_mean[L] / 1000.0)
        w("| %d | %.2f GB | %.2f | %.0f | %.0f%% | %.2f ms | %.1fx |" % (
            L, gb(tot[i]), base_mean[L], gbs, 100 * gbs / PEAK_GBS, gb(tot[i]) / PEAK_GBS * 1000,
            base_mean[L] / (gb(tot[i]) / PEAK_GBS * 1000)))
    w("")

    # ---- 5. top three per length
    w("## 5. The three largest phases at each length, with their headroom\n")
    w("| prompt tokens | #1 | #2 | #3 | total ms/token | not memory-bound |")
    w("|---|---|---|---|---|---|")
    for L in lengths:
        if L not in base_mean:
            continue
        ds = sorted([(deltas[(L, n)], n) for n, _ in ABL if (L, n) in deltas], reverse=True)[:3]
        cells = ["%s %.2f ms (%.0f%%)" % (n, d, 100 * d / base_mean[L]) for d, n in ds]
        lat = [n for d, n in ds if n in ("attn", "norms", "router", "kv")]
        w("| %d | %s | %.2f ms | %s |" % (L, " | ".join(cells), base_mean[L], ", ".join(lat) or "-"))
    w("")
    w("Headroom arithmetic (bytes moved / measured time, against the 960 GB/s peak):")
    w("- experts: 1.637 GB / 2.95 ms = 555 GB/s (58% of peak) -> floor 1.71 ms, headroom 1.24 ms")
    w("- attn @131072: 1.151 GB / 8.31 ms = 138 GB/s (14%) -> floor 1.20 ms, headroom 7.1 ms;")
    w("  FLOPs: 8 full visits x 24 heads x 128 x 131072 x 2 (QK) x 2 (PV) = 12.9 GFLOP in 8.31 ms =")
    w("  1.55 TFLOP/s = 1.3% of the card's ~123 TFLOP/s FP16 peak; arithmetic intensity 11.2 FLOP/B puts the")
    w("  memory roofline at 10.8 TFLOP/s, so attention runs at 14% of its own roofline.")
    w("- norms: ~0.5 MB of state per token in 1.1-1.8 ms = under 1 GB/s; it is 96 tiny launches, not traffic.")
    w("- proj: 0.662 GB / 1.13 ms = 587 GB/s (61%) -> floor 0.69 ms.")
    w("- head: 0.248 GB / 0.30 ms = 828 GB/s (86%) -> already at the roof.")
    w("")

    open(OUT_MD, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("wrote", OUT_MD, len(rows), "rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

