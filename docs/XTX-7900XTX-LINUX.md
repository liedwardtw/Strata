# Moving the IK2 engine to Linux

What would change if this ran on Ubuntu on the same RX 7900 XTX, what would not, and how much
machine it needs. Every number below was measured on the Windows box described in
`XTX-7900XTX-HANDOVER.md` §1 (RX 7900 XTX 24 GiB, Intel 14-core / 20-thread at 2.2 GHz,
31.8 GB RAM, PCIe 4.0 x16). Anything marked **prediction** has not been measured on Linux yet;
§7 says how to settle it in one afternoon.

## 1. The short answer

The GPU work is identical — same card, same kernels, same 267 GB/s of a 960 GB/s peak — so the
big number does not move. What does move is the *platform* cost around it:

| | Measured today (Windows) | On Linux | Which number it changes |
|---|---|---|---|
| Host ↔ VRAM copies (conversation cache) | park 3.75 GB/s, restore 10.98 GB/s (both pinned) | **prediction** 20-28 GB/s | a cached turn 360 ms → ~270 ms |
| VRAM budget cliff | chunk 8,192 collapses to 1,435 tok/s at a 640K context | **prediction** the cliff goes away | prompt read 2,613 → 2,800-3,000 tok/s |
| Kernel launch / graph replay | 1,016 nodes at ~1.9 µs ≈ 1.95 ms of an 8.5 ms token | **prediction** 0.5-1 µs a node | decode 64 tokens +10-15%, 8K +8%, 131K +0-2% |
| GPU kernels (attention, experts, projections) | — | **no change** | — |

There is also one non-speed gain that matters more than any of them: **Linux has rocprof**. On
Windows we are blind — HIP silently drops event nodes from a captured graph (72 runs, 483
event pairs, `timed 0`), so the per-phase budget had to be reconstructed by ablation
(`IK2_ABLATE`, `docs/XTX-7900XTX-HANDOVER.md` §10). On Linux the kernels can be profiled
directly.

## 2. Why the platform cost is what it is

**The copies.** After every reply the engine parks the conversation (the convolution state plus
the full-attention KV) into host RAM, and a cache hit copies it back. At 48,422 tokens that is
454 MB parked in 120.7 ms (3.75 GB/s) and 452 MB restored in 41.2 ms (10.98 GB/s) — both
already using pinned host memory (`PinAlloc` in `engine/src/ik2/ik2_engine.cu`). PCIe 4.0 x16
allows 25 GB/s; Windows reaches it only for small transfers because host-visible memory goes
through the WDDM staging path. Linux submits straight to the amdgpu driver.

**The VRAM cliff.** The engine is told it has 22.98 GiB and uses 19.19 GiB at a 640K context
with a 7,168-token chunk. Raising the chunk to 8,192 grows the working buffers and the resident
expert sidecars get paged out: `loop_gates` goes 0.545 s → 5.755 s while the tiled MoE phases
get *faster* (gather 1.184 → 0.868 s), which is the signature of paging, not of a slower
algorithm. The control: the same 8,192 chunk at a 32,768 context reads **2,463 tok/s, faster
than 7,168 does (2,276)**. Windows hands the process a WDDM budget and reserves memory for the
desktop; the amdgpu driver does not work that way, so the same configuration may simply fit.

**The launches.** One decode token is ~788 launches over 48 layer visits. With the CUDA graph
captured they replay as 1,016 nodes and cost ~1.9 µs each on this stack; without the graph the
token is 11.6 ms instead of 8.5 ms, i.e. 3.2 ms of host submission. Linux's graph replay is
cheaper per node, so both the graph-on number and (much more) the graph-off number improve.

## 3. What does not change

The kernels. At a 131,072-token context one token moves 4.09 GB in 15.31 ms = **267 GB/s, 28% of
the 960 GB/s peak**; attention moves 1.151 GB at 138 GB/s and reaches 14% of its own roofline
(10.8 TFLOP/s, achieved 1.55). Those are kernel-efficiency numbers. Changing the operating
system cannot move them; `docs/XTX-7900XTX-HANDOVER.md` §13 lists what would.

## 4. The machine it needs

Measured on this box, during real requests:

| | prefill 54,030 tokens | decode 128 tokens |
|---|---|---|
| Wall | 21.31 s | 1.89 s |
| Engine CPU time | 12.75 s | 1.52 s |
| Share of one core | **59.8%** | **80.2%** |

- **CPU: one fast core is the requirement, not many cores.** `--threads 8 / 16 / 32` reads
  2,605 / 2,605.5 / 2,609.9 tok/s — no difference — because the host side of the expert loop is
  single-threaded. A 4-core box is enough, 8 is comfortable (the Python server needs a little),
  but a low-clocked N100-class chip would hurt.
- **RAM: ~2.5 GB for the processes.** The engine's working set is 1.29 GB idle, 1.93 GB after a
  54k-token read, 2.24 GB peak; the server is 0.02 GB (0.21 GB private). The 16.42 GB GGUF is
  **not** held in the engine's heap — it is streamed to VRAM and released, so the rest is page
  cache and reclaimable. 8 GB runs (each start re-reads the file: 8.8 s at ~1.9 GB/s); 24-32 GB
  makes restarts free.
- **Disk: 17 GB** for the model, plus the INT4 sidecar directories the engine generates
  (`IK2_INT4_DIR`, `IK2_INT4_DENSE_DIR`).
- **VRAM: 24 GB.** The 640K configuration commits 19.19 GiB; 1,048,576 tokens fits at 22.40 of
  22.98 GiB.

So an 8-core / 32 GB / 24 GB-VRAM Ubuntu machine is the same class as this one. The port does
not need a bigger box.

## 5. What has to be done

**The engine: no code change is expected.** There are six `_WIN32` sites in
`engine/src/ik2/`, all `#ifdef`-guarded: binary stdin/stdout (`_O_BINARY`, the `open`/`close`
macros, `ssize_t`/`off_t`) and two Windows workarounds — the expert-load path (Windows cannot
pin multi-gigabyte host memory, so it defaults to mmap; `engine/src/ik2/ik2_engine.cu:6666`) and
the `cudaMemGetInfo` shim that works around the WDDM budget (`:7770`). The target is already in
the build: `engine/cmake/strata_gpu_engine.cmake:579-594` defines `strata_ik2` and the
`strata-ik2` executable, and `engine/cmake/hip_backend.cmake` lists **gfx1100 as validated**.

```sh
cmake -G Ninja -S engine -B build-hip \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DGGML_HIP=ON \
  -DAMDGPU_TARGETS=gfx1100 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_HIP_COMPILER=clang
ninja -C build-hip strata-ik2
```

Two build traps carry over from Windows and one is new: `CMAKE_BUILD_TYPE` must be `Release`
(a Debug build's `-O0` device code looks like a frozen engine — 30 MB binary, no `PP` line, the
server reports "the engine said nothing for 181 s"); the compiler names must be `clang` and
`clang++` without `.exe`; and on Linux the ROCm toolchain has to be the system one (the Windows
build used the `_rocm_sdk_devel` wheel from `Strata-rdna3/.rocm-win`).

**The server: it already runs on Linux.** `terminal/serve` carries explicit Linux branches
(`lifeline.py` `LINUX = sys.platform.startswith("linux")`, `oomd_pacer.py` is Linux-only,
`keepawake.py` skips non-Windows, `lastrun.py` is Linux-only). `python -m serve.server --engine
strata --config CFG --host 0.0.0.0 --port 8099 --api-monitor` is the whole launch.

**The launcher: rewrite.** `D:\Inkling-data\deploy\start-daily.ps1` (and the portable
`scripts/native-serve/run-native-serve.ps1`) are ~100 lines of PowerShell that (a) write the
engine config JSON, (b) set the environment, (c) start the server detached and wait for
`/health`. On Linux that is a `start-daily.sh` of about the same length;
`tools/ik2-bench/ik2-native-640k.example.json` is the config shape with Linux paths.

**A better host path becomes available.** `ik2_engine.cu:6666` says it plainly: Windows cannot
pin multi-gigabyte host memory (`cudaHostAlloc` fails with OOM), so the default there is
`IK2_HOST=mmap`. The Linux branch of the same code registers anonymous `mmap` memory with
`cudaHostRegister` (the comment records "323 GiB in ~60 s from VAST"). Since every expert is
resident in VRAM after load, this affects load time rather than steady-state speed — but it is
one more reason the Linux box will not be slower.

## 6. What will be worse, or unknown

- **`attn_decode_mma_kernel` hangs on this Windows stack** (`engine/src/ik2/ik2_kernels.cu:1804`;
  `IK2_KV=f16 IK2_ATTN_MMA=1` never produces a `DONE`, at any context). It may work on Linux,
  and it may fail the same way. Nothing in the current plan depends on it: int4 KV is already
  the faster of the two at a 48K context (5.540 ms against f16's 6.121 ms), so the tensor-core
  decode attention is not the lever it looked like.
- **WSL2 does not count as Linux** for these measurements: it still goes through `/dev/dxg` and
  the WDDM scheduler, which is the layer most of the predicted gain comes from. Use a native
  install (dual boot or a second machine). A container is fine
  (`--device=/dev/kfd --device=/dev/dri`); a virtual machine needs VFIO passthrough.
- **ROCm version drift.** The Windows build used clang 22 from the ROCm SDK wheel. A system
  ROCm may emit different code for the same kernels; the ablation budget in §10 of the handover
  is the reference to compare against.

## 7. How to settle it

Same card, same scripts (`tools/ik2-bench`), four lengths, two interleaved repetitions each:

```sh
export IK2_CFG=/srv/inkling/ik2-native-640k.json IK2_PY=$(command -v python3)
python3 tools/ik2-bench/ik2dec.py --tokens 64    --gen 24 --reps 2 --tag lin-64
python3 tools/ik2-bench/ik2dec.py --tokens 8192  --gen 24 --reps 2 --tag lin-8k
python3 tools/ik2-bench/ik2dec.py --tokens 48000 --gen 24 --reps 2 --tag lin-48k
python3 tools/ik2-bench/ik2dec.py --tokens 131000 --gen 16 --reps 2 --tag lin-131k
python3 tools/ik2-bench/ik2bench.py --tokens 44288 --reps 2 --tag lin-prefill
python3 tools/ik2-bench/ik2bench.py --tokens 44288 --reps 2 --set-args "--ctx 655360 --prefill 8192" --tag lin-chunk8192
```

Compare against `docs/XTX-7900XTX-HANDOVER.md` §9 and §10. Acceptance, written before the run:

| | Windows today | Linux must reach |
|---|---|---|
| decode, 64 tokens | 117.5 tok/s (8.508 ms) | ≥ 125 tok/s |
| decode, 8,192 | 96.4 tok/s (10.378 ms) | ≥ 102 tok/s |
| decode, 48,000 | 81.2 tok/s (12.309 ms) | ≥ 85 tok/s |
| decode, 131,072 | 65.3 tok/s (15.309 ms) | ≥ 66 tok/s |
| prompt read, 44,288 | 2,613 tok/s (chunk 7,168) | ≥ 2,700 tok/s |
| prompt read, 44,288, chunk 8,192 | 1,435 tok/s | ≥ 2,600 tok/s (the cliff gone) |
| cached turn, 48k | 360 ms | ≤ 300 ms |
| quality | 11/11 | 11/11 |
| serve tests | 39 passed | 39 passed |

If the chunk-8,192 row does not reach 2,600, the VRAM-budget theory is wrong and the cliff is
in the kernels; that is the single most informative line in the table.
