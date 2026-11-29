# What upstream Strata and Basalt have that `engine/src/ik2` could reuse

Recon and merge assessment, 2026-11-29.

| | |
|---|---|
| **Our tree** | `C:\Users\liedw\Documents\deepseek-harness\XTX\repos\strata-ik2`, HEAD `f1eda445`, base upstream commit `afed622e` |
| **Upstream** | `github.com/Niko1221/Strata` @ `8db8753d55850a1e36cf61db19faf8f08fa90f30` (2026-11-28), branch `main` |
| **Basalt** | `github.com/jesdga95/basalt` @ `main` (2026-11-29), 2,320 stars |
| **Our hardware** | RX 7900 XTX (gfx1100, RDNA3, HIP on Windows), Inkling-2-Mini Q4_K_XL GGUF + INT4 expert sidecars, INT4 KV, 640K context, single stream |
| **Method** | `git log`/`show` on the local repo, GitHub commits API (commit messages), `raw.githubusercontent.com` file reads. **No benchmark was run.** Every number below is quoted from a commit message, a doc, or a source comment; every "we" claim is static reading of `engine/src/ik2` at `f1eda445`. |

Out of scope: our own committed optimisations (prefix cache, 7168/16384-token prefill chunks, parked-snapshot pinning, per-visit timers).

---

## 0. Our starting point, measured

| Number | What it is |
|---|---|
| ~13.5 TFLOPS | our prefill projections = 22% of the card's fp16 peak |
| ~1 TFLOPS | our prefill expert GEMM, because the prefill MoE is 128 small GEMMs |
| 5.54 ms | one decode attention visit at 48K context (`attn_split_int_gqa_kernel`) |
| 8468 lines | `engine/src/ik2/ik2_engine.cu` |

`engine/src/ik2/` today: `ik2_engine.cu` (517,505 B), `ik2_kernels.cu` (536,228 B), `ik2_kernels.cuh` (68,014 B), `ik2_draft.cu` (43,714 B) + `.hpp`, `ik2_main.cpp` (1,153 B), `ik2_iq_tables.h`, `ik2_cpu.cpp/.hpp`. The drafter wiring was removed in `9f74c254`; there is no speculative path in the tree.

### 0.1 Our prefill has two expert paths and we run the weak one

- **Resident INT4** — `engine/src/ik2/ik2_engine.cu:3058-3088`: `gather_f32_16_kernel` (:3067) → `i4_pad_h_kernel` (:3078) → a per-expert INT4 GEMM (the call between :3078 and :3088) → `scatter_add_rows_kernel` (:3088). Source comment at :3058: *"Resident INT4: no NVFP4 decode, no gathered weight pointers. Rows are tiled to the scratch capacity."* This is the ~1 TFLOPS path.
- **NVFP4-direct** — `ik2_engine.cu:3103-3119`: `gather_f16_16_kernel` (:3103) → `k::experts_prefill_gate_up_wmma(...)` (:3110) → `k::experts_prefill_down_wmma(...)` (:3116) → `scatter_add_rows_kernel` (:3119). Comment at :3109: *"NVFP4-direct multi-token WMMA: no decode_f16 whole-weight expand; fragments read in the GEMM."*
- Kernels: `engine/src/ik2/ik2_kernels.cu:6179 experts_prefill_gate_up_wmma_kernel(const uint8_t* sl, size_t eb_up, int C, int F, int n, const uint16_t* x16, float* gu)` and `:6210 experts_prefill_down_wmma_kernel`, both `__launch_bounds__(32)` and launched `<<<g, 32, 0, s>>>` — **one warp per block**, 16 output rows × 16 tokens per block tile, K in 16-value sub-blocks, `ik2_nvfp4_frag()` + `ik2_wmma_f16()`. Host wrappers at `:6236` / `:6243`.

So the multi-token expert GEMM scaffolding already exists; only the NVFP4 codec is wired to it.

### 0.2 We already own the IQ decode machinery

`engine/src/ik2/ik2_kernels.cu:2397-2413` (`d_iq4nl[16]`, `iq4nl_at`), `:2465` IQ4_XS block layout `d, scales_h, scales_l[4], qs[128]`, `:2472` dequant `d * (ls - 32) * iq4nl_at(...)`, `:2583-2584 iq4nl_lut4(uint32_t w, bool hi)` (4 IQ4_NL values as int8 in a u32), `:2594 iq4xs_sub_dot`, `:2603` (`dot_u32_f4(iq4nl_lut4(w,false), xv[k]) + dot_u32_f4(iq4nl_lut4(w,true), xv[4+k])`), type dispatch at `:2724` / `:2897` (`type == kIQ3_XXS || type == kIQ4_XS`), gate/up at `:2904-2905`.

Per-expert kernels: `:3055 experts_gate_up_kernel`, `:3075 experts_gate_up_swiglu_kernel` (with `ty_gate == ty_up` at `:3092`), `:3107 experts_down_kernel`; grouped variants `:3630 experts_gate_up_g_kernel`, `:3648 experts_gate_up_swiglu_g_kernel`, `:3671 experts_down_g_kernel`.

### 0.3 We already have gfx1100 WMMA, including int8

`ik2_kernels.cu:1521/1538/6042` `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a,b,c)`; `:8690-8691` `__builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true/false, xa, true, wb, cin, false)`; comment at `:8455` *"activations on gfx1100 v_wmma_i32_16x16x16_iu4"*. The gfx11 family also has an `iu8` form, which is the one an int8 expert GEMM wants.

### 0.4 Our reduction is already non-atomic (see §C)

---

## A. DFlash 2 — the drafter and its cost policy

**Where.** `engine/src/inkling2/cuda/ink_dflash2.cuh` (58,974 B, kernels + loader), `ink_dflash2_kernels.cuh`, `ink_dflash2_path.cuh` (8,785 B, gating + VRAM math), `ink_dflash2_mix.h`; the cost policy is `engine/src/inkling2/cuda/ink_5090_draft_policy.cuh` (33,070 B). Ports exist for HIP (`engine/src/inkling2/hip/ink_hip_df2.hip.h`, 84,448 B), Metal (`metal/ink_metal_dflash2.{h,metal}`) and SYCL (`sycl/ink_sy_dflash2.h`).

**Mechanism** (commit `d9d28506`, *"DFlash 2 block-diffusion drafter for Inkling 2 Mini (sidecar dflash2.safetensors), long-context window cost, 2-block chain"*): 5 non-causal sliding-window layers wrapped in 2-tap group-16 dynamic convolutions, a rank-256 bilinear candidate selector over the exact top-16 of the target's head, the full-vocabulary tail for confidence; per-slot sliding-window context rings of 41 MiB each; a batched split-K block attention; one int8 tensor-core pass over the target's Q8 unembed for the head; Q8 block weights (4-bit grouped on 16 GB cards) with a dp4a skinny GEMV. Design credited to tjm8874 (MIT); weights `incoai/Inkling-2-Mini-DFlash2` (Apache-2.0).

**Fixed cost model** (`ink_5090_draft_policy.cuh:29-40`, commit `6cbe48e0`, *"the RTX 5090 C1 draft policy runs on a fixed cost model: the same greedy tokens on every server start"*):

```
ema_plain_base_ms = 4.72   ema_draft_ms = 1.30   verify_scale = 1.00
ema_df2_rate = 0.52        ema_gain_tok = 0.75   obs_acc_ema = 0.72
obs_pred_ema = 0.72        cal_alpha = 1.00      pld_gen_step_p = 0.90
pld_prompt_step_p = 0.80   probe_interval = 8
```

Verify cost, `M = 0..16` (`:100-125`): `{4.72, 4.72, 6.11, 7.27, 8.11, 8.96, 9.96, 10.88, 11.76, 13.76, 14.32, 14.91, 15.44, 15.96, 16.49, 17.02, 17.55}` ms, `+0.53*(m-16)` beyond 16. Context term:

```
k1k = apos/1024
if (m <= 5) return 0.036*k1k
nslab = (m<=10) ? 2 : ((m<=15) ? 3 : 4)
return (0.036 + 0.018*(nslab-1))*k1k
```

with the comment *"tc_attn reads the entire global KV cache ONCE per 5-row slab (nslab = 1 for M = 1..5!), so M = 2..5 pays ZERO extra long-KV penalty!"* — i.e. `t_plain(apos) = 4.72 + 0.036*(apos/1024)` and `t_verify(m, apos) = kCurve[m] + ctx_kv_ms(m, apos)`.

**What the policy decides** (`build_df2_window`, `:347+`): `short_ctx = anchor_pos < 4352`, `max_w = clamp(base_max, 2, 8)`. Confidence is power-calibrated (`eff_pow = clamp(conf_pow*cal_alpha, 0.65, 1.45)`, `pc = clamp(rc,0,0.995)^eff_pow`), cumulated into expected accepted tokens `e_tok[]`, and then:

1. **Ultra-long guard** at `anchor_pos >= 49152`: if `cal_p_out[0] < 0.08 && rem_m2_rate < rem_plain_rate*0.94` → plain M=1 tree. Note *"never throw away an already-computed draft at 4K-32K VRAM KV"*.
2. **Break-even window**: `best_rate = max over m in [2..max_w] of e_tok[m] / (ema_draft_ms + t_verify_ms(m, apos))` against `plain_rate = 1/t_plain_ms(apos)`. The verify window size M is chosen by **expected tokens per millisecond**, not fixed.
3. **Zero-Draft Root-PLD** (Choice A): a 0.004 ms CPU suffix match that skips DFlash 2 when the suffix beats the drafted tokens/ms. **Pre-draft plain M=1 bypass** (Choice B) is *disabled*, with the note *"calibrated M=2..5 DFlash 2 with nslab=1 beats plain decode across 4K-128K!"*. **Choice C**: neural-confirmed suffix splice + root-divergence graft + priced second-branch fork.
4. **Accept-rate feedback**: `observe_df2_step` does censored survival calibration in log space on the tested main-chain tokens only, `n_obs_df2 = min(7, max(0, main_drafts))`, `ema_df2_rate = 0.82*ema_df2_rate + 0.18*rate`; `reset_request` restores 0.52 *"so a request's windows do not depend on the requests before it"*; after 6 steps with `ema_gain_tok < -0.06` it falls back to plain.
5. **Knobs**: `STRATA_INK_5090_DRAFTPOL=0`, `_EXACT=1`, `STRATA_INK_SPEC_LOG=1` → one line `[5090-DPOL-STATE] plain_base=%.3f draft=%.3f vscale=%.3f df2_rate=%.3f verify_obs(M=2..16):` (`:698-700`) plus counters `stat_df2 / stat_pld / stat_splice / stat_fork / stat_plain_pre / stat_plain_post`.

**The residency rule** — `engine/include/strata/core/ink_draft_rule.hpp` (6,969 B), host-only, unit-tested, identical on every backend: `kDraftTierCutLimit = 0.10`, `kDraftPlainCtxHybrid = 2048`, `kDraftPlainCtxSlowArch = 3072`, `kDraftSlowArchBelowCc = 80`. Principle 1, **residency first**, at load time: do not load a default drafter when its weights + rings would move the model from full to hybrid residency, or take ≥10% of the VRAM left for experts. Principle 2, **plain steps by context**, per step: on a hybrid card, from 2048 tokens of context a step is plain (re-checked every step); on a fully resident card the window governor decides alone (except sm<80, 3072). The rule only ever turns drafting **off**.

Measured on our class of card, quoted in the header: *"a 20 GB RX 7900 XT with SQ-20 fits fully; DFlash 2's 536 MiB made it hybrid: decode 65.7 -> 52.3 tok/s, prefill 1715 -> 794 tok/s, with no drafting active."*

**Long-context off-switch** (`d9d28506`): *"on small cards a verify row costs about 2.2e-5 plain steps per context token, so from about 25K tokens the engine decodes plain steps and keeps no PLD rows."*

**Other gating** (`ink_dflash2_path.cuh:55-80`): no drafter when `df2_small_card() && 2 <= df2_parallel() < 16` (*"RTX 5060 Ti -14 / -16 percent at 4 / 8 slots"*); bypass with `STRATA_INK_DFLASH2_FORCE=1` / `--draft on` / `STRATA_INK_DRAFTER=dflash2`. Memory: `df2_total_mib(v, slots) = (f32 ? 224 : 112) + df2_big_mib(v) + 42*min(slots,8) + 120`, where `df2_big_mib` is 5 layers × (18.9 M attention + 47.8 M feed-forward params).

**Measured speedups.**

- Metal, `eae3ca0f` (SQv2-20, M5 Max, greedy, 128 new tokens, 3 rounds, decode tok/s without/with): prose 57.0/55.9 (19% of offered drafts accepted), chat 57.0/81.0, json 56.9/135.1, code 56.9/131.3, count 56.9/115.7, tool 56.9/112.7. 4K/8K/16K documents stay plain; *"4K and 8K documents lost 9 to 12 percent decode and 25 percent prompt speed with it"*.
- 5090 Laptop, `fb497b98` (82 SMs, 24 GB, set = big set minus `MOE_OPT` and `TC_ATTN`): decode mean 241 vs 201 tok/s, 4K document 187 vs 118, 4K prefill 6.8k vs 4.2k tok/s.
- Determinism, `6cbe48e0`: before, 18 of 36 short prompts differed across 3 server starts; after the fixed table, 36/36 identical in both occurrences.

**HIP/CUDA-specific?** The drafter kernels are CUDA-authored with a real HIP port; the **policy, cost table, gating and residency rule are backend-neutral host C++**.

> **REUSE: yes (policy only) — effort: S for the rule / L for a drafter — risk: low / high — why: `9f74c254` removed our drafter wiring entirely, so today only `ink_draft_rule.hpp` is actionable; a drafter is a project, not a port.**

---

## B. RCO tensor-core prefill — decode each weight block once for 8 token groups

**Where.** Commit `93e5e3932a15fe0de1a4d8f8c4d83772e251965d` (2026-11-27 22:05Z), *"inkling2 CUDA: the RCO tensor-core prefill kernels decode each weight block once for 8 token groups (STRATA_INK_IQ_TG), IQ4_NL down in the same kernel"*. Message body is the title only — **no measured numbers**. Touches `engine/src/inkling2/cuda/ink_moe_cuda.cuh` (+105 −64) and `ink_gguf_types_test.cu` (+9 −9). Parent `4401b387` (IQ1_S/IQ2/IQ3 gate-up and Q2_0 down tensor-core prefill, `STRATA_INK_IQ_TC=0` to disable) is also title-only. Merge `b4f39964`.

**Mechanism** (verbatim kernel comment added by `93e5e393`): *"TG token groups (8 tokens each) share every decoded weight fragment: a warp decodes the A fragments of a 32-value block once and runs TG mmas against TG sets of activation fragments (the first version decoded the block again for every group of 8 tokens: 16 times for the 128 tokens an expert gets from a 2048-token chunk)."*

Kernel: `template <bool GU, int WT, int TG> __global__ void __launch_bounds__(128) k_ink_moe_iq_tc(const uint8_t* sec4_base, const InkExpertDev* experts, const InkMoeTables& tb, const InkQ8_1_G32* aq, const float* topk_w, float* out)` under `#if __CUDA_ARCH__ >= 800`; 128 threads = 4 warps, each warp 16 output rows; grid.y = active expert (`const int ai = blockIdx.y; if (ai >= *tb.nact) return;`).

Restructure: `for (int k0 = 0; k0 < cnt; k0 += 8*TG)`, `n_e = min(8*TG, cnt-k0)`, `ngrp = (n_e+7)>>3`, per-group tail masks `vb[t]/v0[t]/v1[t]` and pointers `pb[t] = arow(8*t + (vb[t]?g:0))`. Register blocking: `float acc[NMAT][TG][4]` (was `acc[NMAT][4]`) plus hoisted fragments `uint32_t w0l/w0h/w1l/w1h[NMAT]; float d0l/d0h/d1l/d1h/t0/t1[NMAT];` filled once per 32-value block by `ink_iq_wfrag<WT>(wr[mt][0], b, tig, w0l[mt], w0h[mt], d0l[mt], d0h[mt], t0[mt])`, then `for (int t = 0; t < TG; ++t) { ... mma_m16n8k32_s8(c, w0l[mt], w1l[mt], w0h[mt], w1h[mt], bw0, bw1); acc[mt][t][i] = fmaf(d0l[mt]*xd0, (float)c[i], acc[mt][t][i]); }`. `#pragma unroll 2` on K, `#pragma unroll` on t. Dispatch `launch_iq_tc` picks TG ∈ {8,4,2,1} from `static const int rco_tg = getenv("STRATA_INK_IQ_TG") ? atoi : 8` — default 8, i.e. **64 tokens per weight decode**. IQ4_NL branch (`WT == 20`): `blk = row + b*18u; q = ld32_u(blk + 2 + 4*tig); wlo = ink_iq4nl_lut4(q & 0x0F0F0F0Fu); whi = ink_iq4nl_lut4((q >> 4) & 0x0F0F0F0Fu); dlo = dhi = f16_to_f32(ld16_u(blk));`.

**Measured prefill tok/s:** none published for this change (`docs/DETAILS.md` and `docs/QUANTS.md` carry no IQ_TG/RCO prefill figure). The only quantitative claim is structural: **16× fewer weight decodes per expert** for a 2048-token chunk.

**Is the technique applicable to us?** Yes, and it is exactly our disease: our prefill MoE is 128 small GEMMs at ~1 TFLOPS. Reusing a decoded weight fragment across token groups is the small-M fix. Basalt implements the better variant of the same idea (§7.2), so B should be ported *in Basalt's shape*, not Strata's.

> **REUSE: yes — effort: M — risk: med — why: the idea maps onto our INT4 sidecars and our existing `experts_prefill_*_wmma` entry points; Strata's version is the register-blocking reference, Basalt's is the codec-correct one.**

---

## C. The non-atomic MoE prefill reduction

**Upstream.** Commit `90577e65a5c2632e1623c1e9ddab52146bc1f330`, *"inkling2(cuda): the fast prefill reduces the MoE output without atomics: the same tokens on every start for long prompts (STRATA_INK_5090_PF_ATOMIC=1 restores the old path)"*. Prefill steps of ≥1024 rows on a card whose fast set has `MOE_OPT` (RTX 5090, RTX PRO 4000/4500/5000/6000, GB10) summed the MoE output with float atomics (`atomic_pf_moe` in `engine/src/inkling2/cuda/ink_runner.cuh`); the order of the additions, hence the rounding, changed from start to start. Default is now the non-atomic reduction the 17..1023-row steps already used; `STRATA_INK_5090_PF_ATOMIC=1` is registered as a rollback switch. Short prompts (<1024 rows) unaffected.

**Measured** (RTX 5090, 575 W, SQ-20 v2, 3 separate server starts, 16 documents 4K/8K/16K/32K ×4 + the 128K doc): all 16+1 prompts identical across starts with the new path, all 16+1 different with the atomic path. Cost: prefill tok/s 4K 27,561 → 26,311 (−4.5%), 8K 26,381 → 25,290 (−4.1%), 16K 24,989 → 23,991 (−4.0%), 32K 22,882 → 22,076 (−3.5%), 128K 15,288 → 14,928 (−2.4%); decode unchanged within noise.

**Our side — we are already correct.** `engine/src/ik2/ik2_engine.cu:2180 scatter_add_rows_kernel(const float* y, const int* idx, const float* wr, int C, float* out, int ld)`: one block per row (`const int row = blockIdx.x`), float4 read-modify-write, **no atomic**; comment *"one expert's tokens: each token at most once, so no two rows collide"*. `:2197 moe_batch_scatter_kernel(...)`: one block per token, serial scan over rows, no atomic, same add order. Call sites `:3073`, `:3104`, `:3135`, `:3251` launch per expert in ascending index (serialized stream ⇒ fixed order); `:4440` launches the batch form. The **only** `atomicAdd` sites in `engine/src/ik2` are `ik2_kernels.cu:2322` and `:2355` (sampling histogram and counter) and `ik2_engine.cu:2241` (`atomicAdd(&cnt[top[tid]], 1)`, an int expert count). None is a float accumulation.

> **REUSE: no code — effort: S — risk: low — why: the non-determinism does not apply to us (static analysis of both kernels and their call sites; not yet confirmed by a 3-start token-identity run). Adopt Basalt's row-invariance test instead (§7.7).**

---

## D. Quality measurement — how the KLD numbers are produced

**Strata's harness is inside the engine**: `engine/src/inkling2/ink_tail_kl.h` (21,789 B), *"teacher-forced KL harness for the opt-in router tail skip (lane TAILSKIP, 2026-11-26)"*. CLI:

```
strata-inkling --native MODEL --max-context N \
  --tail-kl CORPUS.tsv --tail-cfgs CFGS.tsv --tail-out DIR \
  [--tail-chunk 2048] [--tail-only NAME,...]
```

- `CORPUS.tsv`: one sequence per line, `name <TAB> stride <TAB> ids[,ids] [<TAB> ranges "a-b,c-d"]`. Scored rows are input positions i — the logits that predict token i+1 — every stride-th from 16 on, or every position inside the given ranges (stride thins those).
- `CFGS.tsv`: `name <TAB> spec [<TAB> chunk]`, where spec is a `set_tail_skip()` spec and `off` = exact. **The exact baseline runs first for every sequence, in the same process**, and every config is compared against it.
- One pass per (sequence, config): slot 0 reset, the sequence fed in chunks, the logits of the scored rows compared with the baseline's.
- Outputs: `DIR/rows.tsv` (sequence, name, rows, tokens, offset), `DIR/cfg_<name>.bin` (12-byte records: float KL, float dNLL, uint32 top1-match), `DIR/summary.jsonl` (mean KL per config and sequence, plus tail-skip counters).

Reading the reported numbers: *"teacher-forced KLD at width 64 on 2047 real tokens"* = one 2,048-token chunk scored at its 2,047 predictive positions (matching the `--tail-chunk 2048` default) at a forward width of 64 tokens; the *"floor"* is the same-engine floor — the KL between two runs of the **same** configuration, i.e. run-to-run rounding noise — used as the acceptance band. `docs/DETAILS.md` gives examples *"same-engine floor 0.0006-0.0007"* and *"KL 0.0015 on the 3060 (floor 0.0013)"*. So *"0.0110 prose / 0.0099 code against 0.0098 / 0.0092 for the default (floor 0.0055 / 0.0047)"* means the delta (0.0012 / 0.0007) is far inside the floor, and *"EXACT 0.000000"* means the exact form reproduces the reference bit for bit. The numbers themselves come from `82bb6a65` (R9700 multi-slot decode: 285.0 → 359.6 tok/s end to end, 359.6 → 461.7 steady).

**Lighter companion**: `terminal/tools/par/kl_logits.py` — `kl_logits.py DIR PREFIX REF ARM...` reads raw little-endian float32 logits dumps written by `STRATA_DUMP_FIRST_LOGITS=DIR/PREFIX-<arm>` (files `.0`, `.1`, …), log-softmaxes each, prints per arm `mean KL / median / max / top-1 same`. It is a port of `phaseA-tests/026q klcmp.py`.

**Neither is an OpenAI-endpoint script**: both need in-engine float32 logits, which the HTTP API does not expose. Cheapest adoption for us: a `--kl` mode in `engine/src/ik2/ik2_main.cpp` (1,153 B) that runs the exact config first and then each variant, computing KL / dNLL / top-1 per scored row. `ink_tail_kl.h` is host-only code over a backend interface and copies cleanly.

**`STRATA_INK_SPEC_LOG`** prints the draft-policy state line quoted in §A (`[5090-DPOL-STATE] …`) plus the telemetry counters — it is a policy trace, not a KLD report.

> **REUSE: yes — effort: M — risk: low — why: a self-contained in-engine harness we can imitate with our existing logits; no server or API change needed.**

---

## E. Decode attention on the matrix cores

**CUDA: solved, and it is the single biggest decode win in the tree.** `engine/src/inkling2/cuda/ink_attn_tc.cuh` (34,282 B), `k_ink_attn_tc` (`:260`, `__launch_bounds__(128, 2)`), merge kernel `k_ink_tc_merge` (`:491`), commit `6ad0c00004`. Shape: one block per (KV head, key slice, group of up to 16 verify rows); *"a block owns one KV head, one slice of the keys and a group of rows (3 query heads per row, up to 16 rows = 48 query rows = 3 slabs of 16); every K/V tile is read once for the whole group, converted to FP16 in shared memory and consumed by mma.m16n8k16; one warp owns one 16-row slab and keeps its scores, probabilities (as A fragments) and output in registers."* Constants: `kTile = 32` keys, `kLd = 136` (*"padded FP16 row stride (272 B): ldmatrix rows land on different banks"*), `kPScale = 32768.0f` (2^15), `kMinSlice = 128`, `kMaxSplits = 96`, `kSlots = 97` (the last slot is the exact FP32 verify tail with the sink), `kPieces = (FMT==0) ? 16 : 8`, `kPasses = kTile/(128/kPieces)`. Fast mode only; falls back to the old kernels for K8V8/K8V4, SWA visits and prefill chunks.

**Measured**: relative L2 4-8e-4 (FP8) / 2.9e-4 (FP16) against the scalar kernel on synthetic KV; on an RTX 5070 at 128K, M=16, **0.96 ms against 9.99 ms per visit (10×)**, 5-10× from M=5 up. `docs/INKLING_SM120.md`: *"7-12x faster per visit at 128K for M = 5..16 rows on an RTX 5070"*; joined the 5090 default set in `a3756689` (*"128K decode 84 to 238 tok/s"*).

**HIP: not solved.** There is **no** gfx1100 WMMA decode attention upstream. The only HIP WMMA attention is prompt/prefill: `engine/src/inkling2/hip/ink_hip_ops.hip.h:2103 k3_flash_swa_gqa_prefill_wmma` (BQ=64, BK=64, head_dim 128, LDS 27.0 KB, `#if INK_HAS_WMMA`, *"zero WMMA emitted on RDNA2"*) and `hip/ink_hip_r9700_attn.hip.h:230 k_r9700_flash_swa_gqa_prefill_fused` (`#if defined(__gfx1201__) && INK_HAS_WMMA`), commit `73ba4496` *"HIP (S6): RDNA4 matrix-core prompt attention for int8 KV, opt-in (STRATA_HIP_WMMA=1, gfx12 only)"*. HIP decode stays scalar/vector (4-wave split-KV Flash-SWA / Flash-GQA) with a separate merge kernel. `CMakeLists.txt` lists gfx1100 explicitly in `STRATA_HIP_ARCHS`.

**Our position.** `ik2_kernels.cu:7436 attn_split_int_gqa_kernel` (scalar, launch `:8221`, 128 threads, grid `dim3(Hkv, P, 1)`), and a hanging `attn_decode_mma_kernel` at `:1804` (launched `:6774`, occupancy probes `:6755-6756`), plus `attn_decode_mma_combine_kernel` (`:1993`).

**The honest read.** Both upstream TC decode kernels fold 3 query heads into the MMA M dimension. At **M=1** that fills 3 of 16 rows, so a single-stream decode with no verify rows gets little from the tensor cores — and our 5.54 ms at 48K is byte-bound, not FLOP-bound. What *is* cheap and portable is the slice-count policy: Basalt's `src/models/inkling2/kernels/slices.hpp` `slice_count(sms, resident, heads, lo, hi)` picks the split count whose launches end in the fewest partial waves — host-side only, applied to the fixed `P` of our launch.

> **REUSE: partly (split-count only) — effort: S — risk: low — why: upstream has no gfx1100 decode TC kernel, and the MMA shape only pays once we have verify rows; reviving our hanging `attn_decode_mma_kernel` is not worth it.**

---

## F. Settings discipline

`tools/settings_register.py` (30,208 B): *"The settings register: every STRATA_* environment setting the engine reads, in one file (terminal/data/settings-register.json)"*. Subcommands: default = regenerate; `--check` *"scan only; print what is missing from / extra in the register; exit 1 on a difference"*; `--names`; `--no-git`; `--docs` (writes `docs/SETTINGS.md`).

- **What counts as a read**: the name is the string-literal argument of a `getenv` call or one of the engine's env helpers (`env_on`, `env_int`, `pipe_dbg_env`, …) under `ENGINE_DIRS = ("engine/src", "engine/include", "engine/metal/src", "engine/sycl/src")`. Writers (`_putenv_s`, `put_env`, `set_env`, `unset_env`) are not reads; they land in `engine_sets`.
- Regexes: `NAME_RE = re.compile(r"STRATA_[A-Z0-9_]+")`; `CALL_RE = re.compile(r'(\w*(?:getenv|env\w*|\w*_env\w*)\s*\(\s*)"(STRATA_[A-Z0-9_]+)"')`; `FLAG_FNS`/`INT_FNS`/`FLOAT_FNS` classify the parse.
- **Automatic** fields, rebuilt every run: backends, reads, parse, code_default, default_state, engine_sets, launch_sets, launch_reads, doc_mentions, first/last commit, first release. **Hand-kept** fields, never overwritten: `HAND_FIELDS = ("status", "owner", "note", "retire_after", "retired_in")`. `STATUSES = ("default", "rollback", "opt-in", "research", "retire-candidate", "unsure", "retired")` — *"registered as a rollback switch"* is just `status = "rollback"`. A new name arrives with an empty status and the test refuses it until a human sets one.
- Size at `8db8753d`: **1,441 settings** (`5c1c5905`); test `tools/test_settings_register.py`. Standard library only.

**Adoption cost for our ~60 `IK2_*` switches**: the scanner is hard-coded to the `STRATA_` prefix, so either rename `IK2_*` → `STRATA_IK2_*` (mechanical) or copy the tool and change two regexes. Then generate the JSON, fill `status`/`owner` per name, run `--docs`, and wire `--check` into CI (exit 1 on drift). `--no-git` skips the history fields. No engine change.

> **REUSE: yes — effort: S — risk: low — why: pure tooling; it makes every later A/B switch in §B and §E declarable and testable instead of folklore.**

---

## 7. Basalt — what it has that neither we nor Strata do

Basalt is **CUDA sm_120/sm_121 only** (`README.md:21-22`: *"Linux x86-64 with AVX2, or Windows 10 1903+ x64, with an NVIDIA Blackwell GPU (compute capability 12.0)"*; DGX Spark/GB10 = 12.1). No HIP, no AMD. Nothing moves as code; several things move as design.

### 7.1 The relevant files

```
src/models/inkling2/kernels/attn.cu            112,952   decode + prompt attention
src/models/inkling2/kernels/attn_mma.cuh         1,463   ldmatrix + mma16816 helpers
src/models/inkling2/kernels/slices.hpp           1,296   split-count policy
src/models/inkling2/kernels/prep.cuh            13,281   attention preparation stages
src/models/inkling2/kernels/experts.cu          11,004   expert epilogue, tile selection
src/models/inkling2/kernels/kernels_parity.cpp 129,160   per-kernel CPU-reference tests
src/kernels/cuda/expert_tile.cuh                26,116   grouped expert GEMM (NVFP4/MXFP8)
src/models/qwen4exp/prefill/moe_fused_iq.cu     58,768   IQ-codec prefill MoE   <-- §B
include/basalt/spec/draft_policy.hpp             6,287   draft/verify policy
include/basalt/core/{expert_tier,expert_source,peer_experts}.hpp  tiering + placement
src/models/inkling2/{copy_heat,wide_chunk}.hpp   5,900 / 5,520   what earns VRAM, wide chunks
```

No settings register; tuning ships as data (`data/profiles/*.prof`, e.g. `qwen4exp-48x512.prof`, 196 KB).

### 7.2 `moe_fused_iq.cu` — the best fit for our INT4 sidecars

Header L4-36 is a complete specification. An activation block of 32 values is `x = d_x·a` with `a = round(x/d_x)` in −127..127 in natural order (per 64 values: 64 codes, then `{d_0,d_1}` and 8 unused bytes = 80 bytes, Q2_0's size). A weight block is `w = d_w·q` with `q` int8: the i-quants' codebook entries with signs (IQ2_XXS/IQ2_XS/IQ2_S 0..43, IQ3_XXS 0..62, IQ3_S 0..15, IQ4_XS/IQ4_NL −127..113), Q2_0's code −1. Then `sum w x = d_w·d_x·sum(q·a)` and `|sum q a| ≤ 32·127·127 < 2^22`, so *"the int32 dot becomes a float exactly with one float add: the mma starts from C = 0x4B400000 (the bits of 1.5·2^23), so as_float(D) − 1.5·2^23 is the dot."*

The v2 kernel (L23-36) is the part worth copying:

- copies each weight row's **raw GGUF bytes with 16-byte cp.async** from the 16-byte-aligned chunks around them — *"coalesced, no decode stage in between"*;
- **decodes weights straight into the mma A fragments** — *"lane (g, t) needs entries t and 4 + t of rows g and g + 8 of a 32-value sub-block: two codebook words with their signs, or one IQ4_NL word through the table"*;
- *"gives every warp its own 32 weight rows against all the item's routed rows (up to 128, 16 n8 tiles), so each weight is decoded once per item and no warp waits for another's decode"*;
- takes the dot's scale in one fma — `d_w` is a half times a small integer, so `1.5·2^23·d_w` is exact and `fma(as_float(D), d_w, −1.5·2^23·d_w)` is `round(dot·d_w)`; then `acc = fma(that, d_x, acc)`;
- hands out work items through an atomic counter and prefetches the next item's first weights into L2.

`mma.sync m16n8k32` (m16n8k16 for per-16-value scale formats); codebooks in smem up to 8 KB (IQ2_S); activations by cp.async four stages deep; fragments by ldmatrix; epilogues (SwiGLU, H→int8 per 32 features, down into per-slot rows) reused from `moe_fused.cu`. *"Same math as above, rounded in another order: the products agree to the last bits, H's int8 codes almost always."*

**Why this beats Strata's `k_ink_moe_iq_tc` for us**: it is IQ-aware (the same codec family as our sidecars), it puts the routed tokens in the MMA's **N** dimension rather than in extra accumulator arrays (so the weight fragment is decoded once and reused 16× with no register blow-up), and its numerics are documented bit-exactly.

**And it gets simpler on gfx1100**: our `__builtin_amdgcn_wmma_i32_16x16x16_iu4_w32`/`iu8` returns an **int32** accumulator, so the `1.5·2^23` bias is unnecessary — `|dot| < 2^22` means `__int2float_rn(D)` is already exact, and we avoid the f32-accumulator hazard the bias exists to dodge.

### 7.3 `expert_tile.cuh` — the tile/stage vocabulary

Adapted from ingine-batch's `batch/moe.cu` (Apache-2.0). *"a work item is ROWS weight rows (warps of 16) x one tile of up to TT entries of one expert over the whole K; each weight is decoded once a tile, straight from the staged codes into A fragments in registers; K streams in chunks of 128 values through NS shared-memory stages (cp.async, weights read once: evict-first), two or more blocks an SM."* Output = four fp32 MMA chains over K, chain m taking the m-th k16 product of every 64 values, added `(c0 + c1) + (c2 + c3)`, times the expert's FP32 scale — *"Nothing in it depends on the tile's shape, its other entries or the call's size, so an entry gives the same bits alone and batched, at every tile shape."* `Cfg<TY,K,TT,ROWS,NS>` with `kChunk = 128`, `kTicketCh = 64`, `SMEM ≤ 100 KB`, `static_assert(K % kChunk == 0 && ROWS % 16 == 0 && TT % 8 == 0)`.

Tile selection, `src/models/inkling2/kernels/experts.cu:119-126`: *"few pairs (a single conversation's window) take 8-entry tiles of 64 rows and three stages; more take 16-entry tiles of 128 rows; a wide batch 32-entry tiles of 128 rows NVFP4 … **Every shape gives an entry the same bits.**"* (`kSmallPairs = 128`, `kWidePairs = 1024`, `kFf = 1152`.)

### 7.4 `slices.hpp` — the split-count policy

`slice_count(int sms, const std::vector<int>& resident, int heads, int lo, int hi)` picks the count whose `heads×count` launches end in the fewest partial waves, summing `((blocks+slots-1)/slots)/count` over every residency, larger count on a tie: *"One count for every plan, so a row's slices do not depend on its window's width."* Host-side only.

### 7.5 `attn.cu` — the decode shape, and exact INT8 without integer conversion

Block = one row × one KV head (its 3 query heads) × one slice; warp walks 32-key tiles with a lane a key; deep INT8 reads share K/V tiles across consecutive rows of the same conversation. `kWarps = 4`, `kTile = 32`, `kMaxSplits = 64`, `kMmaSingleton = true` (*"a deep row uses the same arithmetic alone and in a verify window"*). The TC kernel (`:452`) is `template <bool FP8, int BM, int KH = 64, bool NVFP4 = false> … attn_mma_kernel(...)` with `CHUNK = 64`, `LD = HD + 8;  // padded fp16 stride: bank-conflict-free ldmatrix`, a `ScoreRow` union (`float s[CHUNK+1]` / `__half p[CHUNK+8]`), smem `qs[BM][LD]`/`kvs[KH][LD]`, and *"BM=16: up to 5 verify rows; BM=32: up to 10 verify rows"*.

The portable gem (`:120-135`): *"A code's float is its byte, biased by 128, placed under 2^23's exponent, less 2^23 + 128: no integer conversion"*; *"A code's exact half is its biased byte under 1024's exponent, less 1152. When scaled, the fp16 product has the same bits as the exact fp32 product rounded to fp16."* (`const __half2 bias = __half2half2(__ushort_as_half(0x6480u));`)

### 7.6 `draft_policy.hpp` — the determinism-safe alternative to a fixed table

`DraftPolicy(int max_t, double margin = 0.03, bool timed = true)` with `choose/observe/window/may_verify/choose_window/lookup_rate/chance_rate/cost_ms`. *"`timed` false: round times are not read, every round costs the prior shape of its size, so the picks follow the drafts' outcomes alone (the same tokens give the same windows on every run)."* Lookup drafting *"lost 2-8% on ordinary text: a long lookup window costs much more to verify than the MTP's usual 3-4 tokens"*.

### 7.7 `kernels_parity.cpp` — the test we are missing

*"Every kernel is checked for a row's bits not depending on the rows beside it, and timed."* CPU references use double accumulation; exit 77 without a GPU. This is the structural version of the guarantee Strata bought with −4.5% prefill in §C.

### 7.8 VRAM economics (relevant if we ever add a drafter)

`copy_heat.hpp`: which RAM experts earn a card copy, ranked by decayed lookup heat (`kHalfLifeRows = 320.0`, `kPriorShare = 0.5f`, `kVisitPower = 0.75`), tie-broken by the profile's spill order. `wide_chunk.hpp`: a long prompt's wider chunk borrows room from expert copies, then the arena's rest, then the drafter's wider tap, each step undoable — *"Memory whose release could not be confirmed is never counted free again."*

---

## 8. Merge plan

| # | Technique | Source (path:line) | Target in `engine/src/ik2` | Effort | Risk | Expected |
|---|---|---|---|---|---|---|
| 1 | IQ prefill MoE: decode weights once into A fragments, N = routed tokens | Basalt `src/models/qwen4exp/prefill/moe_fused_iq.cu:23-36`; register blocking from Strata `cuda/ink_moe_cuda.cuh` (`93e5e393`) | `ik2_kernels.cu:6179`/`:6210` (add a codec dispatch), redirect `ik2_engine.cu:3058-3088` to the existing entry points at `:3110`/`:3116` | M | med | the ~1 TFLOPS expert GEMM |
| 2 | K-stage pipeline + ≥2 blocks/SM for the projection GEMM | Basalt `src/kernels/cuda/expert_tile.cuh:1-20` (`Cfg`, `NS`, `kChunk = 128`) | our f16 WMMA projection GEMM (13.5 TFLOPS = 22% of peak) | M | low-med | occupancy, not numerics |
| 3 | Split-count policy for decode attention | Basalt `src/models/inkling2/kernels/slices.hpp` | `attn_split_int_gqa_kernel` launch `ik2_kernels.cu:8221` (fixed `P`) | S | low | removes partial waves from the 5.54 ms visit |
| 4 | Row-invariance + CPU-parity test | Basalt `kernels_parity.cpp:1-7` | new test beside `ik2_kernels.cu`; covers `scatter_add_rows_kernel` (`ik2_engine.cu:2180`) | S | low | locks in §C |
| 5 | Teacher-forced KL harness | Strata `engine/src/inkling2/ink_tail_kl.h` | `--kl` mode in `ik2_main.cpp` | M | low | every future A/B becomes measurable |
| 6 | Settings register | Strata `tools/settings_register.py` | copy + 2 regexes for ~60 `IK2_*` | S | low | drift-free switch inventory |
| 7 | Draft residency veto (only if a drafter returns) | Strata `engine/include/strata/core/ink_draft_rule.hpp`; determinism variant Basalt `include/basalt/spec/draft_policy.hpp` (`timed=false`) | new host header + `ik2_draft.*` | S (rule) / L (drafter) | low / high | prevents the 65.7→52.3 tok/s regression |

### Do not port

- **`k_ink_attn_tc` / `attn_mma_kernel` as our decode kernel** — 3 query heads fill 3 of 16 M rows at M=1; our visit is byte-bound.
- **Our hanging `attn_decode_mma_kernel`** (`ik2_kernels.cu:1804`) — delete or leave dead rather than revive.
- **Basalt's `expert_tile.cuh` codec layer** — NVFP4/MXFP8 only; our sidecars are IQ4_XS/IQ3_XXS. Take the tile vocabulary, not the decode.
- **Strata's `ink_moe_cuda.cuh` wholesale** — it assumes `InkMoeTables`/`InkExpertDev`/`InkQ8_1_G32` structures we do not have; only the TG register-blocking transfers.

## 9. Top 3, by expected speed per unit of work

1. **IQ prefill MoE in Basalt's v2 shape** → `experts_prefill_gate_up_wmma_kernel` / `_down_wmma_kernel` (`ik2_kernels.cu:6179`/`:6210`), fed from `ik2_engine.cu:3058-3088`. The biggest number in the tree (1 TFLOPS) meets a design that already has the entry points, the scratch and the row lists. Base: Basalt `moe_fused_iq.cu` (no SHA — port from `main`), cross-read Strata `93e5e393`.
2. **K-stage pipelining + occupancy on the projection GEMM** (13.5 TFLOPS = 22% of peak) using `expert_tile.cuh`'s `Cfg`/`NS` vocabulary. Same file, no numerics change.
3. **`slices.hpp` split-count** for `attn_split_int_gqa_kernel` (`ik2_kernels.cu:7436`/`:8221`) — ~30 host-side lines against a 5.54 ms visit.

In the same week, not for speed: the settings register (F), the row-invariance test (C), and the `--kl` harness (D).

## 10. What is not yet known

- No prefill tok/s figure exists anywhere for `STRATA_INK_IQ_TG`; the 16× weight-decode reduction is a structural claim, not a measured one.
- No HIP/gfx1100 measurement of DFlash 2 exists in the tree; the closest is the Metal numbers and the 7900 XT *residency* regression (no drafting active).
- Our §C conclusion is static analysis, not a 3-start token-identity run.
- Basalt's IQ path is exercised on qwen4exp, not Inkling 2; its kernel is model-agnostic but unproven on our geometry (`kFf = 1152`).
- gfx1100 `iu8` WMMA throughput is unmeasured in our tree; `iu4` is the only form currently used (`ik2_kernels.cu:8690`).
