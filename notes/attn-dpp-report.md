# int4 decode attention: RDNA3 DPP warp-sum variant (`IK2_ATTN_DPP`)

## Status

Implemented as an **opt-in** path: `IK2_ATTN_DPP=1`. Default (`0`, unset) still calls the unchanged
`attn_decode_int_at` → `attn_flash_range_int<BITS>` / `wsum()` path. The tree builds, the DPP builtins compile
on this gfx1100 HIP toolchain, greedy output is bit-exact (48/48 at 4k, 64/64 at 256k), and the 256k populated
decode is **repeatably ~6% faster** (32.30 → 34.24–34.28 tok/s). That is below the agreed ≥10% gate, so the
recommendation is **keep the default OFF**. No git push; the main report and parameter guide were not touched.

## Design

The default int4 decode kernel is unchanged in shape: grid `(H/4, P)`, 128-thread blocks (4 warps, 32 lanes/head),
2-byte-per-lane K/V loads (4 int4 codes/lane), per-(token, KV-head) FP16 dequant at load, natural-domain `expf`
online softmax, `[H,P,130]` partials and the existing `attn_combine_gate_kernel`. Only the 5-step 32-lane
reduction is swapped when the opt-in is enabled.

`wsum()` is a 5-step `__shfl_xor_sync(0xffffffffu, v, o)` butterfly with `o = 16, 8, 4, 2, 1`; on gfx1100 a
xor-shuffle lowers to `ds_bpermute` (LDS path). The new `wsum_dpp()` exchanges the **same lane partner at the
same step, in the same order**, using register ops only:

- `o = 16`: `__builtin_amdgcn_permlanex16(0, x, 0x76543210, 0xfedcba98, false, false)` (v_permlanex16).
- `o = 8/4/2/1`: `__builtin_amdgcn_update_dpp(0, x, 0x160 | o, 0xf, 0xf, false)` (DPP `row_xmask:o`).
- Float bits are moved with `__float_as_int` / `__int_as_float`; the five `float +=` additions happen in exactly
  the same sequence as `wsum()`, so the QK sum and the relative-bias sum are bit-identical.
- Non-gfx11 targets fall back to `__shfl_xor_sync` at compile time. No fallback to a width-16 shuffle variant
  was needed: the builtins compiled cleanly here.

The primitive is copied from code already proven in this tree, not invented: `engine/src/kernels/cuda/qsa_decode_attn.cu:510-528`
(`shfl_x<DPP,M>` + `warp_sum_x`) and `repos/Strata-rdna3/include/strata/hip_compat/intrinsics.hpp:116-130`
(gfx11 `dpp_xor32`). The existing `wave32_sum` at `ik2_kernels.cu:7574-7576` was deliberately **not** reused: its
pairing order (`0xB1, 0x4E, 0x141, 0x140` then row swap) is not the xor order and would break parity.

`DPP` is a template parameter with default `0`; both `wsum` and `wsum_dpp` are present in the compiled kernel
and the constant selects one. A separate host wrapper launches `attn_split_int_kernel<4,1>` with the identical
grid and the same combine kernel, leaving the default wrapper and every other `attn_flash_range_int` caller
(`attn_decode_int_kernel`, `attn_decode_onepass_int_kernel`, `attn_multi_shared_int_kernel`) on the original code.

## Exact edits

All paths relative to `repos/strata-ik2/`:

- `engine/src/ik2/ik2_kernels.cu:252-277`: new `dpp_xor_exchange<M>()` and `wsum_dpp()` next to the untouched
  `wsum()` at `:247-251`.
- `engine/src/ik2/ik2_kernels.cu:6866`: `template <int BITS, int DPP = 0>` on `attn_flash_range_int`.
- `engine/src/ik2/ik2_kernels.cu:6891` and `:6894`: `(DPP ? wsum_dpp(a) : wsum(a)) * qk_scale` and
  `l += DPP ? wsum_dpp(b) : wsum(b)`. Nothing else in the online softmax changed.
- `engine/src/ik2/ik2_kernels.cu:6920`: `template <int BITS, int DPP = 0>` on `attn_split_int_kernel`.
- `engine/src/ik2/ik2_kernels.cu:6937`: forwards `DPP` to `attn_flash_range_int<BITS, DPP>`.
- `engine/src/ik2/ik2_kernels.cu:7424-7440`: new int4-only `attn_decode_int_at_dpp()` wrapper:
  `attn_split_int_kernel<4,1><<<dim3(H,P),128>>>` + unchanged `attn_combine_gate_kernel<<<dim3(H,1),128>>>`.
- `engine/src/ik2/ik2_kernels.cuh:575-580`: declaration with `gate = nullptr` default.
- `engine/src/ik2/ik2_engine.cu:2779`: `int g_attn_dpp = 0;`.
- `engine/src/ik2/ik2_engine.cu:2962-2966`: after the existing `g_attn_wideload` branch,
  `g_attn_dpp && bits == 4` selects the new wrapper; all other cases (including int8 and onepass) fall through
  to the original `attn_decode_int_at`.
- `engine/src/ik2/ik2_engine.cu:4462`: `IK2_ATTN_DPP` env parse (`!= 0`).

`git diff --check` is clean. Diff stat: `ik2_engine.cu` 6 +, `ik2_kernels.cu` 56 +/6 -, `ik2_kernels.cuh` 6 +.
`git status --short`: only those three `M` files plus the pre-existing untracked `?? notes/`.

## Build

`& 'D:\Inkling-data\build-ik2-env.ps1' 'strata-ik2'` → **BUILD_EXIT=0**; HIP static library and
`strata-ik2.exe` linked. No DPP-related device error or warning. Host warnings are the repository's existing
classes (`getenv`/`fopen` deprecation, ignored `hipError_t`, unused parameters), plus one new `getenv`
deprecation at `ik2_engine.cu:4462`, matching the surrounding env-parsing style.

## Validation

All runs used the requested config (`IK2_FLASH=1`, `IK2_FLASH_WMMA=1`, `IK2_FLASH_NW=8`, `IK2_FLASH_BN=32`,
`IK2_ATTN_MMA=0`, `IK2_EXPERT_MMA=0`, `IK2_EXPERTS_PREFILL_WMMA=0`, `IK2_KV=int4`, `IK2_WMMA_GEMM=1`,
`IK2_INT4_LAYERS=24`, `IK2_FIT_ACTUAL=1`, `IK2_DENSE_HOST=1`, `IK2_INT4_PREFILL=1`, `IK2_RESERVE_MIB=0`,
`IK2_EC_ROOM_MIB=96`, `IK2_LG_CTX=1024`, `IK2_INT4_HEAD=1`, `IK2_INT4_HEAD_DECODE=1`, `IK2_GRAPH=1`,
`IK2_GATE_FUSE=1`, `IK2_RMS_FUSE=1`, `GGML_HIP_NO_VMM=1`, `IK2_INT4_DIR=D:\Inkling-data\int4-bin`,
`IK2_INT4_DENSE_DIR=D:\Inkling-data\int4-dense-bin`, SDK PATH from `Strata-rdna3\.rocm-win\...\bin` and
`lib\llvm\bin`). `IK2_ATTN_WIDELOAD` was explicitly unset. gpu_guard pid 15072 stayed alive; only one
model-loading process ran at a time; every run had a 420 s (7 min) kill timeout and finished normally.
Runner: `notes/run-dpp-ab.ps1` (writes a tiny `.bat` that echoes `%ERRORLEVEL%`, because this harness does not
surface `Start-Process -PassThru` exit codes). All six runs ended with `SHELL_EXIT=0`.

### 4k greedy parity

`prompt-4k.txt`, `--gen 48 --prefill 4096 --ctx 8192`, `IK2_ATTN_DPP=0` vs `1`:

- **48/48 token IDs exactly equal**, zero differences; the 64-token 256k streams also share this same 48-token
  prefix, verified across all six logs programmatically.
- Baseline `generation: 47 tokens in 0.47 s (100.16 tok/s)`; DPP `0.45 s (103.71 tok/s)` (short-context noise,
  not the target workload).
- Logs: `notes/attn-dpp-4k-base.log`, `notes/attn-dpp-4k-dpp.log`.

### 256k populated decode (A/B/A/B, order counterbalanced)

`prompt-scale-262144.txt`, `--gen 64 --prefill 4096 --ctx 266240`:

| run | flag | generation line | prompt line |
|---|---|---|---|
| 1 | `0` (base) | 63 tokens in 1.95 s (**32.30 tok/s**) | 262144 tokens in 242.85 s |
| 2 | `1` (DPP)  | 63 tokens in 1.84 s (**34.28 tok/s**) | 262144 tokens in 243.70 s |
| 3 | `1` (DPP)  | 63 tokens in 1.84 s (**34.24 tok/s**) | 262144 tokens in 243.86 s |
| 4 | `0` (base) | 63 tokens in 1.95 s (**32.30 tok/s**) | 262144 tokens in 244.03 s |

- DPP vs baseline: **+6.0% tok/s** (32.30 → 34.24/34.28), identical in both orders; decode time 1.95 → 1.84 s.
- All four `generated:` streams are **64/64 token-ID identical** to each other and to the 4k baseline prefix.
- Prompt/prefill time is unchanged within noise (~243–244 s); only decode moved.
- Logs: `notes/attn-dpp-256k-base.log`, `notes/attn-dpp-256k-dpp.log`,
  `notes/attn-dpp-256k-dpp2.log`, `notes/attn-dpp-256k-base2.log`.

## Recommendation

**Keep `IK2_ATTN_DPP` opt-in/OFF by default.** The reduction swap is real, compiles cleanly and is bit-exact,
and the 256k gain is repeatable (~+6%), but it is below the agreed ≥10% bar for changing a default. This is
consistent with the earlier finding that the long-context bottleneck is KV bytes × 8 full visits (~85 GB/s
effective vs 960 GB/s peak), so shaving a few LDS/shuffle instructions per key step can only yield a modest
gain while CTA count and load shape stay fixed. Users who want the extra ~6% on int4 decode can set
`IK2_ATTN_DPP=1`; no default behavior changed. Nothing was pushed to git.
