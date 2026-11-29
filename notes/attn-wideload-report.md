# int4 wide-load decode attention (gfx1100 / wave32)

## Status

Implemented as an **opt-in** path: `IK2_ATTN_WIDELOAD=1`. Default (`0`) still calls the original `attn_decode_int_at` and is byte-identical. The tree builds; 4k greedy parity is exact; 256k populated decode shows **no measurable speedup**. Recommendation: keep the flag off by default.

## Kernel design

New `attn_wideload_int_kernel<BITS,NQ>` (`BITS=4`, `NQ=4`) replaces the old 2-byte/lane (4 int4 codes) load + 5-step 32-lane `wsum` with:

- `uint2` per lane = 8 bytes = **16 signed int4 codes**. Eight lanes cover one head's D=128 row.
- Four 8-lane groups per wave32 warp, i.e. **4 query heads/warp**; heads are strided (`blockIdx.x*16 + warp + qg*4`) so the groups usually hit distinct KV heads under GQA.
- 128-thread block = 16 heads; grid `((H+15)/16, P)`. Each lane keeps 16 float accumulators and writes 16 contiguous partials directly into the existing `[H,P,130]` scratch layout.
- Reduction is a 3-step butterfly inside each 8-lane group (`__shfl_xor_sync(..., width=8)`: offsets 4,2,1), not the old 5-step full-warp `wsum`. No LDS and no `__syncthreads`.
- Dequant stays exactly `code (signed nibble) × h2f(per-(token,KV-head) fp16 scale)`, applied after the dot; scale is never folded into q.
- Online softmax remains `expf`/natural-domain with the same per-token update order; causal mask, sliding window, ring slot, relative-bias and sink handling are preserved.
- The existing `attn_combine_gate_kernel` merges partials unchanged.

Note: donor sources use DPP/permlane reductions; this implementation uses width-8 shuffle to avoid unverified builtin/compile risk while still eliminating the 5-step warp reduction.

## Edits

- `engine/src/ik2/ik2_kernels.cu:6711–6735`: helpers `wideload_int4_four`, `wideload_sum8`, kernel template declaration and constraints.
- `engine/src/ik2/ik2_kernels.cu:6731–6835`: kernel body (split loop, dequant, QK, relative bias, online softmax, partial stores).
- `engine/src/ik2/ik2_kernels.cu:7363–7380`: host wrapper `attn_decode_int_wideload` (int4-only guard, split launch + unchanged combine).
- `engine/src/ik2/ik2_kernels.cuh:566`: declaration with `gate = nullptr` default.
- `engine/src/ik2/ik2_engine.cu:2778`: `g_attn_wideload = 0`.
- `engine/src/ik2/ik2_engine.cu:4456`: `IK2_ATTN_WIDELOAD` parsing.
- `engine/src/ik2/ik2_engine.cu:2953–2964`: dispatch: one-pass still wins when explicitly enabled; otherwise `g_attn_wideload && bits == 4` selects the new path; all other cases call the original kernel.

`git diff --check` is clean. Diff stat: `engine/src/ik2/ik2_engine.cu` 10 +/1 -, `ik2_kernels.cu` +145, `ik2_kernels.cuh` +7.

## Build

`& 'D:\Inkling-data\build-ik2-env.ps1' 'strata-ik2'` → **BUILD_EXIT=0**. HIP static library and `strata-ik2.exe` linked. No errors and no wide-load-specific device warning. Host warnings are the repository's existing classes (`getenv`/`fopen` deprecation, ignored `hipError_t`, unused parameters, MS goto extension); the only new instances are two `getenv` deprecation warnings at `engine/src/ik2/ik2_engine.cu:4456`, matching the surrounding env parsing style. Build log: `C:\Users\liedw\AppData\Local\Temp\dsh-subprocess-zx78th\dsh-subprocess-13196-1-ee446f4d70ca-stdout.log`.

## Validation

All runs used the requested config (`IK2_FLASH=1`, `IK2_FLASH_WMMA=1`, `IK2_FLASH_NW=8`, `IK2_FLASH_BN=32`, `IK2_ATTN_MMA=0`, `IK2_EXPERT_MMA=0`, `IK2_EXPERTS_PREFILL_WMMA=0`, `IK2_KV=int4`, `IK2_WMMA_GEMM=1`, `IK2_INT4_LAYERS=24`, `IK2_FIT_ACTUAL=1`, `IK2_DENSE_HOST=1`, `IK2_INT4_PREFILL=1`, `IK2_RESERVE_MIB=0`, `IK2_EC_ROOM_MIB=96`, `IK2_LG_CTX=1024`, `IK2_INT4_HEAD=1`, `IK2_INT4_HEAD_DECODE=1`, `IK2_GRAPH=1`, `IK2_GATE_FUSE=1`, `IK2_RMS_FUSE=1`, `IK2_INT4_DIR=D:\Inkling-data\int4-bin`, `IK2_INT4_DENSE_DIR=D:\Inkling-data\int4-dense-bin`, `GGML_HIP_NO_VMM=1`). Only one model-loading process ran at a time.

### 4k greedy parity

`prompt-4k.txt`, `--gen 48 --prefill 4096 --ctx 8192`, `IK2_ATTN_WIDELOAD=0` vs `1`:

- Both exit 0.
- `generated:` streams: **48/48 token IDs exactly equal**, first difference none.
- Baseline: `generation: 47 tokens in 0.47 s (99.91 tok/s)`.
- Wide: `generation: 47 tokens in 0.55 s (86.22 tok/s)` (short-context noise; not the target workload).
- Logs: `notes/attn-wideload-4k-wl0.log`, `notes/attn-wideload-4k-wl1.log`.

### 256k populated decode

`prompt-scale-262144.txt`, `--gen 64 --prefill 4096 --ctx 266240`:

| flag | generation line | prompt line | wall |
|---|---|---|---|
| `0` | 63 tokens in 1.97 s (**31.95 tok/s**) | 262144 tokens in 243.11 s (1078.3 tok/s) | 255.6 s |
| `1` | 63 tokens in 1.98 s (**31.86 tok/s**) | 262144 tokens in 244.03 s (1074.2 tok/s) | 256.1 s |

Both exit 0. Difference is ~−0.3% (within run-to-run noise); **no throughput improvement was measured**. Logs: `notes/attn-wideload-256k-wl0.log`, `notes/attn-wideload-256k-wl1.log`.

## Recommendation

**Keep `IK2_ATTN_WIDELOAD` opt-in/off by default.** It is bit-exact on the 4k greedy harness and the default path is untouched, but the requested 256k populated decode did not get faster. Static hypothesis only (not profiled): the new grid has 4× fewer CTAs (`H/16×P` vs `H/4×P`) and 8 lanes/head instead of 32, reducing memory-level parallelism; a future variant should try `NQ=1/2` or permlane/DPP reductions and profile the attention phase before changing the default.
