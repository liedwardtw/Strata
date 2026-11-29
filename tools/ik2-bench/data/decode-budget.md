# IK2 decode budget — Inkling-2-Mini Q4_K_XL on an RX 7900 XTX (gfx1100, HIP/Windows)

Every run: production config `D:\Inkling-data\deploy\ik2-native-640k.json` + `--serve`, one `GEN` per
process, `IK2_PROF_FAST=1` always; `IK2_ABLATE=<phase>` where named; `graph0` = `IK2_GRAPH=0`.
Two interleaved reps per (length, variant). Raw rows: `decode-budget.json`.

## 0. Instrument verdict

- `base`: in-graph marks 484, timed 0, phase sum 0.00 ms/token
- `graph0`: in-graph marks 0, timed 11109, phase sum 15.92 ms/token

The graph path snapshots the capture's 484-mark table (48 visits x 10 + 4) but every
`cudaEventElapsedTime` on those event nodes returns non-success, so all 13 phases read 0.000.
The same events on the launch-by-launch path time every pair (23 tokens x 483 = 11109) and sum to
within ~2% of the measured ms/token — so the events are valid, event nodes inside a HIP graph are not.
Part B (ablation) is therefore the instrument used below; the graph0 events are the cross-check.

## 1. Base: ms/token and tok/s per prompt length (graph on, profiler on)

| prompt tokens | gen | rep | ms/token | tok/s | mean ms/token | mean tok/s |
|---|---|---|---|---|---|---|
| 64 | 24 | 1 | 8.483 | 117.88 | 8.508 | 117.5 |
| 64 | 24 | 2 | 8.533 | 117.19 | 8.508 | 117.5 |
| 8192 | 16 | 1 | 9.794 | 102.11 | 10.378 | 96.4 |
| 8192 | 16 | 2 | 10.963 | 91.22 | 10.378 | 96.4 |
| 48000 | 16 | 1 | 13.075 | 76.48 | 12.309 | 81.2 |
| 48000 | 16 | 2 | 11.544 | 86.63 | 12.309 | 81.2 |
| 131072 | 16 | 1 | 15.231 | 65.65 | 15.309 | 65.3 |
| 131072 | 16 | 2 | 15.387 | 64.99 | 15.309 | 65.3 |

## 2. Phase budget by ablation (ms/token; mean of the 2 reps; %% of that length's base)

| phase ablated | covers | 64 | 8192 | 48000 | 131072 |
|---|---|---|---|---|---|
| `attn` | attn | 1.40 (17%) | 2.73 (26%) | 4.56 (37%) | 8.31 (54%) |
| `experts` | experts | 2.98 (35%) | 2.98 (29%) | 2.95 (24%) | 2.76 (18%) |
| `proj` | proj | 1.03 (12%) | 1.36 (13%) | 1.13 (9%) | 1.08 (7%) |
| `wo` | wo | 0.47 (5%) | 0.93 (9%) | 0.66 (5%) | 0.39 (3%) |
| `head` | head | 0.32 (4%) | 0.19 (2%) | 0.30 (2%) | 0.26 (2%) |
| `router` | router_route | 0.60 (7%) | 0.53 (5%) | 1.13 (9%) | 0.62 (4%) |
| `norms` | emb_norm+input_norm+moe_norm | 1.66 (19%) | 1.29 (12%) | 1.83 (15%) | 1.07 (7%) |
| `kv` | prep_kv (inside attn) | 0.59 (7%) | 0.63 (6%) | 1.18 (10%) | 0.60 (4%) |

`norms` covers the three norm/residual blocks the profiler labels emb_norm, input_norm and moe_norm
(the `attn_res`/`loop_gates` launches ride them, so the row is the profiler's phase, not one kernel).

## 3. graph0 cross-check: the same phases from events, launch-by-launch (ms/token, mean of 2 reps)

| phase | 64 | 8192 | 48000 | 131072 |
|---|---|---|---|---|
| emb_norm | 0.09 | 0.52 | 0.09 | 0.09 |
| loop_bank | 0.48 | 0.56 | 0.54 | 0.56 |
| input_norm | 1.04 | 1.56 | 1.08 | 1.02 |
| proj | 1.39 | 2.22 | 1.33 | 1.34 |
| prep_kv | 0.26 | 0.57 | 0.26 | 0.30 |
| attn | 2.45 | 5.07 | 5.55 | 9.14 |
| wo | 0.52 | 0.56 | 0.55 | 0.60 |
| moe_norm | 0.83 | 0.82 | 0.89 | 0.86 |
| router_route | 0.83 | 1.39 | 0.72 | 0.81 |
| experts | 3.43 | 4.66 | 3.22 | 3.17 |
| combine | 0.19 | 0.28 | 0.20 | 0.19 |
| head | 0.49 | 0.33 | 0.31 | 0.30 |
| tail | 0.00 | 0.00 | 0.00 | 0.00 |
| **sum (events)** | 12.01 | 18.54 | 14.74 | 18.39 |
| **measured ms/token** | 11.79 | 18.66 | 14.11 | 17.59 |

## 4. Bytes-based headroom (960 GB/s peak on this card)

Weights per token: experts 48 visits x 8 experts x 7.96 M params x 0.536 B = 1.64 GB;
dense q/k/v/r/gate 0.66 GB + wo 0.36 GB + router 0.03 GB + head 0.25 GB;
KV (INT4, per-head fp16 scale, 1056 B/token/visit): 8 full-attention visits read the whole context,
40 sliding visits read 1024 tokens.

| phase | bytes/token @64 | @8192 | @48000 | @131072 | ms @48000 | GB/s @48000 | % of peak |
|---|---|---|---|---|---|---|---|
| experts | 1.637 GB | 1.637 GB | 1.637 GB | 1.637 GB | 2.95 | 555 | 58% |
| proj | 0.662 GB | 0.662 GB | 0.662 GB | 0.662 GB | 1.13 | 587 | 61% |
| wo | 0.361 GB | 0.361 GB | 0.361 GB | 0.361 GB | 0.66 | 550 | 57% |
| router | 0.028 GB | 0.028 GB | 0.028 GB | 0.028 GB | 1.13 | 25 | 3% |
| head | 0.248 GB | 0.248 GB | 0.248 GB | 0.248 GB | 0.30 | 828 | 86% |
| attn | 0.003 GB | 0.112 GB | 0.449 GB | 1.151 GB | 4.56 | 98 | 10% |
| **total** | 2.94 GB | 3.05 GB | 3.39 GB | 4.09 GB | 12.31 | 275 | 29% |

| prompt tokens | bytes/token | measured ms/token | effective GB/s | % of peak | floor at 960 GB/s | headroom |
|---|---|---|---|---|---|---|
| 64 | 2.94 GB | 8.51 | 346 | 36% | 3.06 ms | 2.8x |
| 8192 | 3.05 GB | 10.38 | 294 | 31% | 3.18 ms | 3.3x |
| 48000 | 3.39 GB | 12.31 | 275 | 29% | 3.53 ms | 3.5x |
| 131072 | 4.09 GB | 15.31 | 267 | 28% | 4.26 ms | 3.6x |

## 5. The three largest phases at each length, with their headroom

| prompt tokens | #1 | #2 | #3 | total ms/token | not memory-bound |
|---|---|---|---|---|---|
| 64 | experts 2.98 ms (35%) | norms 1.66 ms (19%) | attn 1.40 ms (17%) | 8.51 ms | norms, attn |
| 8192 | experts 2.98 ms (29%) | attn 2.73 ms (26%) | proj 1.36 ms (13%) | 10.38 ms | attn |
| 48000 | attn 4.56 ms (37%) | experts 2.95 ms (24%) | norms 1.83 ms (15%) | 12.31 ms | attn, norms |
| 131072 | attn 8.31 ms (54%) | experts 2.76 ms (18%) | proj 1.08 ms (7%) | 15.31 ms | attn |

Headroom arithmetic (bytes moved / measured time, against the 960 GB/s peak):
- experts: 1.637 GB / 2.95 ms = 555 GB/s (58% of peak) -> floor 1.71 ms, headroom 1.24 ms
- attn @131072: 1.151 GB / 8.31 ms = 138 GB/s (14%) -> floor 1.20 ms, headroom 7.1 ms;
  FLOPs: 8 full visits x 24 heads x 128 x 131072 x 2 (QK) x 2 (PV) = 12.9 GFLOP in 8.31 ms =
  1.55 TFLOP/s = 1.3% of the card's ~123 TFLOP/s FP16 peak; arithmetic intensity 11.2 FLOP/B puts the
  memory roofline at 10.8 TFLOP/s, so attention runs at 14% of its own roofline.
- norms: ~0.5 MB of state per token in 1.1-1.8 ms = under 1 GB/s; it is 96 tiny launches, not traffic.
- proj: 0.662 GB / 1.13 ms = 587 GB/s (61%) -> floor 0.69 ms.
- head: 0.248 GB / 0.30 ms = 828 GB/s (86%) -> already at the roof.

