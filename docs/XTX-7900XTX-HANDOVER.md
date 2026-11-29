# Handover: the IK2 engine on an RX 7900 XTX

Everything a person needs to pick this work up: what the system is, where it lives, how to run and
build it, what was changed and why, every measurement that was taken (with the conditions), what was
ruled out, and where the remaining headroom is.

Written 2026-11-29. HEAD at the time of writing: `f1eda445` on branch `fix/ik2-prefix-cache`,
pushed to `github.com/liedwardtw/Strata` (`main`). One uncommitted change: the decode timer and the
ablation switch in `engine/src/ik2/ik2_engine.cu` (see §10).

---

## 0. What this document is

Three things happened in the session this documents, and they are separable:

1. **Three serving bugs were fixed** — a conversation cache that never survived an unrelated request,
   a monitor that could not show prompt-read progress, and a reply that reported "max tokens" when the
   model had actually stopped (§6).
2. **The engine was made faster and the speed was measured properly** — prefill, decode, and a set of
   experiments that failed and are recorded as failures (§7, §9, §12).
3. **The decode path was instrumented and analysed for the first time** — the old profiler reads zero
   on the serving path, and the reason turned out to be a HIP limitation, not our bug (§10).

§11 is an upstream investigation, §13 is the ranked opportunity list, §14 the plan that follows from
it, §15 a code map, §16 the operational traps that cost real time, §17 the commit history.

Everything numerical here was measured on this machine unless it is explicitly attributed to a
document, a commit message, or another project.

---

## 1. The system in one page

**Strata** is a local inference engine. This checkout is the `ik2` backend: a hand-written C++/HIP
engine for **Inkling-2-Mini** (a Qwen-family mixture-of-experts model, 2304-wide, 128 experts with 8
per token, 24 layers where layers 6–17 run three times, so 48 "visits" per token).

**Hardware**: one Radeon RX 7900 XTX (gfx1100), 24 GB, on Windows, via HIP. Peak bandwidth 960 GB/s;
~123 TFLOPS FP16 matrix, ~61 TFLOPS FP32 vector.

**Three parts**:

| part | path | what it is |
|---|---|---|
| engine | `engine/src/ik2/` | `ik2_engine.cu` (8468 lines, the scheduler + serving loop), `ik2_kernels.cu` (the kernels), `ik2_main.cpp` (CLI) |
| server | `terminal/serve/` | `server.py` (8871 lines) + `server_parts/{core,engines,openai_api,anthropic_api,http_api,end_tokens}.py`; OpenAI- and Anthropic-compatible API, the chat UI and the monitor |
| web UI | `terminal/serve/web/` | `app.js` (chat + `#monitor`), `monitor.html`/`monitor.js` (the API monitor at `/api-monitor`) |

The engine is a **resident process**: it loads the model once, prints `READY`, and then reads
line-oriented commands on stdin and writes tokens on stdout. The Python server owns it, feeds it
prompts, and streams tokens to the client. That protocol is in §5 because almost every bug in §6
lived at that boundary.

---

## 2. Where everything lives

**Runtime (not in git)**

```
D:\Inkling-data\deploy\
  start.bat / stop.bat              double-click wrappers
  start-daily.ps1                   the real launcher (this is the one to edit)
  stop-daily.ps1
  ik2-native-640k.json              the config the server reads (exe, args, env, tokenizer, log)
  engine.log                        the engine's stderr — where the cache lines and the
                                    speculative stats go (added this session, see §6.2)
  native-serve.log / .err           the server's stdout / stderr
D:\Inkling-data\models\
  Inkling-2-Mini-UD-Q4_K_XL.gguf    16.42 GB, the production model
D:\Inkling-data\int4-bin\           169 files, the INT4 expert sidecars
D:\Inkling-data\int4-dense-bin\     172 files, the INT4 dense-projection sidecars
D:\Inkling-data\hf-native\          mtp.safetensors (the DSpark drafter) + chat_template
D:\Inkling-data\deploy\inkling-pack\tokenizer\
  tokenizer.json (custom compact format), chat_template.jinja, merges.txt, token_type.json, vocab.json
```

**Source (this repo)**

```
engine/src/ik2/ik2_engine.cu        the scheduler, the serving loop, the conversation cache
engine/src/ik2/ik2_kernels.cu       every kernel (matvec, GEMM, attention, MoE, norms, head)
engine/src/ik2/ik2_main.cpp         the CLI entry (--serve, --tokens, --gen)
build-hip-win/strata-ik2.exe        the built engine (7.3 MB Release; gitignored)
scripts/build-windows-hip.ps1       the build script (fixed this session, see §4)
scripts/native-serve/               the portable launcher pair
terminal/serve/                     the server + web UI
docs/XTX-7900XTX-*.md               the technical documents (§17 lists what each covers)
```

**Measurement harnesses** (in `C:\Users\liedw\AppData\Local\Temp\`, not in git — copy them if you
want them kept). Run all of them with
`C:\Users\liedw\AppData\Local\Programs\Strata\control\python\python.exe` and `PYTHONIOENCODING=utf-8`:

| script | what it does |
|---|---|
| `ik2bench.py` | spawns the engine, N prompt reads, reports prefill tok/s, PP steps, decode |
| `ik2dec.py` | one `GEN`, reports decode tok/s and the resident decode profile |
| `ik2cache.py` | prompt + continuation, prints every `PP`/`VPROF4`/`DONE` line |
| `ik2spec.py` | CLI mode with `--draft`, prints the speculative stats |
| `ik2prof.py` | CLI mode with `IK2_PROF=1`, the prefill phase profile |
| `quality.py` | the 11-case fixed-prompt quality set (`run <label>`, `diff a b`) |
| `evalenv.py` | starts a server on 8098 with env overrides and runs the quality set |
| `needle.py` / `needleenv.py` | the needle-in-a-haystack check at a chosen context |
| `ik2probe3.py` / `ik2probe45k.py` | the 4-turn conversation-cache probes (7 K and 48 K tokens) |
| `dspec_serve.py` / `dspec48k.py` | speculative vs plain A/B through the real server |
| `ik2budget.py` / `ik2report.py` | the decode-budget matrix and its report (§10) |

---

## 3. How to run it

```powershell
# start (returns immediately; the serve and the engine keep running)
powershell -NoProfile -ExecutionPolicy Bypass -File D:\Inkling-data\deploy\start-daily.ps1
# with a smaller context and a bigger chunk (see §9.1 for why you might):
powershell ... -File D:\Inkling-data\deploy\start-daily.ps1 -Ctx 131072 -Chunk 16384

# stop
powershell -NoProfile -ExecutionPolicy Bypass -File D:\Inkling-data\deploy\stop-daily.ps1
```

It prints the three addresses:

```
OK inkling-2-mini ready on http://127.0.0.1:8099/ (pid NNNN) - running in background, you can close this window.
  monitor: http://127.0.0.1:8099/#monitor   OpenAI API: http://127.0.0.1:8099/v1/chat/completions
  on the LAN: http://192.168.100.117:8099/  (any device on this network; no API key, so only on a network you trust)
  stop:    powershell -ExecutionPolicy Bypass -File stop-daily.ps1
```

The server binds `0.0.0.0` (added this session, §7.6), so other devices on the LAN can use it. There
is **no API key**: only run it on a network you trust, or add `--api-key` in the launcher.

Health and state:

```powershell
Invoke-RestMethod http://127.0.0.1:8099/health          # {"status":"ok",...,"loaded":true}
Invoke-RestMethod http://127.0.0.1:8099/metrics         # includes conversation_cache {...}
Invoke-RestMethod http://127.0.0.1:8099/api/requests    # the request history the monitor shows
```

The launcher writes `D:\Inkling-data\deploy\ik2-native-640k.json` every start. Its shape:

```json
{ "exe": "...\\build-hip-win\\strata-ik2.exe",
  "args": ["--model","D:\\Inkling-data\\models\\Inkling-2-Mini-UD-Q4_K_XL.gguf",
           "--ctx","655360","--max-context","655360","--prefill","7168",
           "--gpus","1","--threads","8","--cache-gb","60","--conversation-cache-mib","8192"],
  "cwd": "D:\\Inkling-data\\deploy",
  "tokenizer": "D:\\Inkling-data\\deploy\\inkling-pack\\tokenizer",
  "model_name": "inkling-2-mini", "reasoning_budget_tokens": 256,
  "log": "D:\\Inkling-data\\deploy\\engine.log",
  "env": { "IK2_FLASH":"1", "IK2_FLASH_WMMA":"1", "IK2_FLASH_NW":"8", "IK2_FLASH_BN":"32",
           "IK2_WMMA_GEMM":"1", "IK2_INT4_LAYERS":"24", "IK2_KV":"int4", "IK2_ATTN_GQA":"1",
           "IK2_ATTN_DPP":"1", "IK2_GRAPH":"1", "IK2_INT4_DIR":"D:\\Inkling-data\\int4-bin",
           "IK2_INT4_DENSE_DIR":"D:\\Inkling-data\\int4-dense-bin", "IK2_CONV_CACHE_MIB":"8192",
           "IK2_MONITOR_INFO":"1", "GGML_HIP_NO_VMM":"1", "HIP_PLATFORM":"amd", "...":"..." } }
```

`IK2_MONITOR_INFO=1` and `log` were both added this session: without the first the monitor cannot see
the conversation-cache budget, without the second the engine's stderr goes to the null device and the
monitor's cache card stays empty forever (§6.2).

The engine's stdout is the protocol pipe and is **not** logged; its stderr is `engine.log`. Anything
you want a human to see must go to stderr.

---

## 4. How to build it

```powershell
& .\scripts\build-windows-hip.ps1 `
    -EngineDir .\engine -BuildDir .\build-hip-win `
    -RocmSdk 'C:\Users\liedw\Documents\deepseek-harness\XTX\repos\Strata-rdna3\.rocm-win\Lib\site-packages\_rocm_sdk_devel'
```

Four traps, all of which cost time:

1. **The Visual Studio generator cannot build HIP.** The script originally passed no `-G`, so CMake
   picked "Visual Studio 18 2026" and died with `HIP language not currently supported by "Visual
   Studio 18 2026" generator`. Fixed: the script now passes `-G Ninja`.
2. **`-DCMAKE_BUILD_TYPE` was unset, so the build was Debug** (`-O0 -g` on the *device* code). The
   binary was 30 MB instead of 7 MB and a 7 K-token prompt produced no `PP` line at all; the server
   reported *"the engine said nothing for 181 s and used no CPU or disk in that time (frozen;
   STRATA_ENGINE_STALL_S sets this, 0 = off)"*. Fixed: the script passes `-DCMAKE_BUILD_TYPE=Release`.
   If a rebuild suddenly runs 30× slower, check `CMAKE_BUILD_TYPE` in `build-hip-win\CMakeCache.txt`
   first.
3. **`clang.exe` as a `-D` value splits at the dot.** CMake then reports *"Ignoring extra path from
   command line: \".exe\""* and picks the wrong compiler. Pass `clang` / `clang++`, no extension.
4. **A running engine holds the exe, so the link fails** with
   `lld-link: error: failed to write output 'strata-ik2.exe': permission denied`. Compilation still
   succeeds; stop the serve (or kill every `strata-ik2` pid) and re-run for a fast relink.

The build takes ~10 minutes from scratch, ~1 minute when only one file changed.

---

## 5. The engine ⇄ server protocol

The engine reads commands on stdin, one per line, and writes tokens on stdout:

```
GEN <max_new> [key=value ...] <ids>      ids are COMMA separated and form ONE token
     keys: temperature= top_p= top_k= seed=
PP <read> <total> <ms> <tok/s> <reused>  one per prompt chunk (both prefill paths now)
RESUME <n>                               how many prompt tokens were reused from the cache
T <id>                                   one generated token
DONE <gen> <prompt> <pp_ms> <dec_ms> <stop|length|cancel> 0 0 <reused>
ERR <msg>                                then DONE ... cancel
STOP                                     cancel the current request
QUIT                                     exit
```

Things that bit us:

- **`<ids>` must be comma-separated.** The parser reads `in >> max_new` then `while (in >> w)` with
  key=value pairs recognised by an `=`; a space-separated id list is read as one token and the prompt
  silently becomes one token long. (`ik2_engine.cu:8164-8180`.)
- **`PP` used to be printed only in the dead super-chunk path.** The shipped binary printed none at
  all, so the server's prompt-read progress never worked (§6.2).
- **The `RESUME` line used to be gated on `IK2_MONITOR_INFO`**, so the server could not learn the
  cached-token count in production. It is now printed for every served request.
- **The engine's eos set comes from the GGUF** (`tokenizer.ggml.eos_token_id` = 200006, plus 199999).
  The server has its own stop set, and the two disagreed — that was bug 3 (§6.3).
- **`batch_slots` must report 0** for a single-stream engine, or the server takes the batched path and
  deadlocks.

---

## 6. The three serving bugs (fixed)

### 6.1 The conversation cache never survived an unrelated request

**Symptom**: every agent turn re-read the whole prompt. The log showed 44 288 tokens read in 19 s,
then a 195-token title request, then the next turn read 45 359 tokens again — `cached_tokens: 0`,
`prompt_ms: 19 728`.

**Cause**: snapshots stored only `pos` (a length), never the tokens they covered, and the restore
search only accepted a snapshot whose `pos` was `<= L`, where `L` is the longest common prefix
against the *live* history. One unrelated request overwrote the live history, so `L` collapsed to ~50
and the 44 K snapshot was rejected. Worse, `reset()` set `pos = -1` on **every** snapshot, so a single
miss threw the whole cache away.

**Fix** (`15fe4296`): snapshots are content-addressed. `struct Snap` gained
`std::vector<int> toks; std::vector<uint64_t> sigs;`, selection scans every snapshot for the longest
one that is a full prefix of the new prompt (`std::equal(sn.toks.begin(), sn.toks.end(), ids.begin())`),
`reset()` no longer clears the snapshots, and a snapshot is parked after the reply as well as after
the prompt.

**Verified** (`ik2probe3.py`, four turns, 7 222 tokens, an unrelated 29-token request between T3 and T4):

| turn | prompt | cached | prompt_ms | finish |
|---|---|---|---|---|
| T1 | 7 222 | 0 | 3 292 | stop |
| T2 | 7 239 | 7 222 | 306 | stop |
| T3 | 7 257 | 7 239 | 316 | stop |
| SIDE | 29 | 0 | — | length (it really did hit max_tokens = 8) |
| T4 | 7 275 | **7 257** | 322 | stop |

At a realistic 48 422-token conversation (`ik2probe45k.py`) turn 2 takes 445.9 ms against 18 830.6 ms
— **42×** — and the unrelated request still does not evict.

### 6.2 The monitor could not show prompt-read progress or read speed

Three separate causes, all needed fixing:

1. **`PP` was never printed** outside the dead super-chunk path, so `self.progress` stayed `None`.
   Now both prefill paths print it.
2. **The read speed was not displayed.** `_progress()` printed
   `reading the prompt: 1 of max 65536 tokens, 4.0 tok/s, 19 s` — it took the rate from the wrong
   variable and had no percentage. It now prints
   `reading the prompt: 4,096 of 7,222 tokens (57%), 2,002 tok/s, 2 s so far`, and the reused prefix
   is reported separately so the rate is not diluted by cache hits.
3. **The monitor's cache card could never fill.** It parses the server's log for
   `strata serve: conversation cache: ...`, but the engine wrote those lines to **stderr with no
   prefix**, and the config had no `log` key so stderr went to `subprocess.DEVNULL`. Now the config
   carries `log`, the engine prefixes every cache line with `strata serve: conversation cache:`, and
   `IK2_MONITOR_INFO=1` makes the engine report its cache budget in the `INFO` line.

**Added to the UI** (`monitor.html`/`monitor.js`): a fifth card **Prompt read** (live percentage, or
the last request's prefill speed), a per-row note (`· reading 95% (20,480 of 21,623 tokens, 2,628
t/s)` / `· prompt 2,514 t/s`), and two detail facts **Prefill speed** and **Prompt reused**.
Verified in a real browser at `/api-monitor`: the card read `95%` with the note `20,480 of 21,623
tokens · 2,628 t/s` during a read and `2,514` after it; the detail pane showed `Prefill speed 2,514`
and `Prompt reused 0 of 21,623`.

### 6.3 Replies reported "max tokens" when the model had stopped

**Symptom**: `finish_reason: "length"` on replies that had clearly ended, with 65–79 tokens out of a
65 536 budget.

**Cause**: the model ends a turn with `<|content_model_end_sampling|>` = token **200006**, which is
the GGUF's `eos_token_id`. The engine stops on it (correct). The server's stop set, built by
`end_tokens.py:end_token_ids()`, added `<|im_end|>` and `<|endoftext|>` when each was one token and
only fell back to the tokenizer's `special_ids["eos"]` **if the set was still empty**. Since
`<|endoftext|>` is one token (199999), the set was `{199999}` and 200006 was never in it — so the
server never saw its own stop token, left `finish = "length"`, and OpenAI's mapping reported
`max_tokens`.

**Fix**: `end_tokens.py` now always adds every named eos/eot id
(`EOS_KEYS = ("eos", "tokenizer.ggml.eos_token_id", "eot", "tokenizer.ggml.eot_token_id")`), and
`server.py` gained a backstop: if the server's finish is still `length` while the engine's own `DONE`
said `stop`, the engine wins. Verified: every normal turn now reports `stop`, and
`[strata] done: 77 tokens in 4 s (89.6 tok/s) (stop, cancel=False)`.

**Tests**: `terminal/serve/test_stop_holdback.py` has four tests that pin the old behaviour
(`test_pieces_of_the_qwen_markers_are_not_stop_ids`,
`test_qwen_markers_that_are_one_token_each_are_the_stop_ids`,
`test_no_marker_and_no_eos_means_no_stop_id`,
`test_a_service_without_a_family_does_not_stop_on_im`) — all still pass, because `ByteTokenizer` has
no `special_ids` attribute, so the new loop adds nothing for it.

---

## 7. What landed for speed

### 7.1 A 7 168-token prefill chunk (+10.5 %)

The prefill chunk was 4 096. Swept at the production 44 288-token prompt: 3 072 → 2 216, 4 096 →
2 368, 5 120 → 2 510, 6 144 → 2 563, **7 168 → 2 619**, 8 192 → 1 435, 10 240 → 694. Paired A/B,
interleaved, two rounds: 4 096 → 2 271.8 / 2 277.7; 7 168 → 2 515.2 / 2 520.7 = **+10.5 %,
repeatable**. Decode is unchanged by the chunk (paired: 88.11/88.23 vs 89.3/86.62 at 8 K).

The 8 192 cliff is **VRAM paging**, not an algorithm: at `--ctx 32768` the same 8 192 chunk is
*faster* than 7 168 (2 463 vs 2 276 tok/s), and the phase profile at 640 K shows the two phases that
stream the largest scratch buffers (projections 5.20 s, loop gates 5.76 s) collapsing while the tiled
MoE phases get *faster*.

### 7.2 The context and the chunk are launcher parameters (+7.3 % at ctx ≤ 131 K)

`start-daily.ps1` gained `param([int]$Ctx = 655360, [int]$Chunk = 7168)`. The 2-D sweep at 44 288
tokens:

| ctx | chunk 7168 | 10240 | 12288 | 14336 | 16384 | 20480 |
|---|---|---|---|---|---|---|
| 655 360 | **2 613** (default) | | | | 721 | |
| 131 072 | | 2 699 | 2 751 | 2 754 | **2 804** | 768 |
| 65 536 | | | | | 2 805 | 952 |
| 196 608 | | | | | 1 466 | |
| 262 144 | | | | | 1 103 | |
| 393 216 | | | | | 721 | |

Two cliffs: **chunk > 16 384 collapses at any context** (a buffer or kernel limit), and **ctx >
131 072 with a 16 K chunk pages**. End to end through the server at a 48 422-token prompt,
`-Ctx 131072 -Chunk 16384` reaches the first token in 17.63 s against 18.83 s (+6.8 %), and the
conversation cache still reuses 48 422 / 48 439 / 48 457 tokens at 412–439 ms. The default stays
640 K / 7 168 because that is the capability that was chosen; the launcher prints a tip about the
trade-off.

### 7.3 The park is capped, so a 393 K conversation is 7× faster

Making the full-attention KV part of the snapshot (needed for correctness) meant the park copied
3.2 GB synchronously — 42 s per request at 393 K. `IK2_CONV_CACHE_PARK_MIB` (default 1024) makes the
park skip any conversation whose snapshot would exceed it; past the cap that conversation is simply
not cached. Decode at 393 K: 13.52 → 35.41 tok/s from the cap alone.

### 7.4 The park no longer sits inside the decode timer

The park ran between the last token and the `DONE` line, and the decode timer read `now()` after it,
so a request that decoded at 89 tok/s reported 64. Fixed by capturing `t_done` right after the decode
loop and moving the park after the `DONE` print. Measured at 48 K: 64.08 / 56.98 tok/s before,
**88.74 / 86.70** after, against a cache-off control of 89.36 / 87.29.

### 7.5 The snapshot buffers are pinned

`PinAlloc` (a `cudaHostAlloc` allocator with a "PINNED" header) backs the four snapshot vectors.
Restore 452 MB: **76.3 → 41.2 ms (5.93 → 10.98 GB/s)**; park 454 MB: 143.0 → 120.7 ms (3.17 →
3.75 GB/s). The park barely moved, so it is limited by the device side, not the host pages.

### 7.6 LAN access

`--host 0.0.0.0` in the launcher, plus a printed LAN URL. Verified by
`Invoke-RestMethod http://192.168.100.117:8099/health` → `{"status":"ok",...,"loaded":true}`. Note
`Get-NetTCPConnection -LocalPort 8099` can report no listener while it is in fact serving — trust an
HTTP request.

### 7.7 The INT4 expert cache is sized from the budget

`--cache-gb 60` never actually sized anything: the pools were pinned at a `pmin = E` floor of
128 + 128 slots (1.58 GiB) regardless. With `--prefill 8192` the engine then died with
`--cache-gb too small: need at least 17 MiB`. Now the INT4 pools are sized from the remaining budget
and may be **0 slots** — which is correct, because with `IK2_INT4_LAYERS=24` every layer reads a
resident sidecar pointer table and the expert cache has no hot consumer at all.

### 7.8 Small things

- `gather_f32_16_kernel` reads in 16-byte loads (`88d64edc`): gather 0.426 → 0.393 s per chunk, end
  to end +1 % (inside the noise — recorded as such, not as a win).
- `IK2_PF_PROFILE=1` prints the prefill phase breakdown per served request (the CLI cannot profile a
  chunk larger than 4 096 tokens because the prompt is a command-line argument and Windows caps it at
  32 767 characters).
- `IK2_VPROF4=1` prints per-visit timings for a chunk (one sync per chunk, so it does not change what
  it measures).

---

## 8. What was removed (and why it stays removed)

### 8.1 DSpark / speculative decoding

The drafter is fully wired in the engine (`--draft`, `IK2_SERVE_DSPEC=1`, `IK2_SPEC_N`,
`IK2_VERIFY_FAST/GRAPH`, `IK2_DRAFT_HEAD_INT4`, `IK2_DRAFT_KV_FP8`, `IK2_DRAFT_CTX_CAP`), and two real
bugs in it were found and fixed on the way (`2ee471da` per-chunk seeding of the drafter — the old code
read past `g_taps` for any prompt longer than one chunk; `18e15704` the FP8 draft KV had no ring, so
with `IK2_DRAFT_CTX_CAP=1` it walked off the end of a 2048-row buffer and crashed at position 2048).

It was then **measured and rejected**. In the real serve path at ctx 655 360:

| | repetitive prompt | prose |
|---|---|---|
| DSpark | 12.65 tok/s (3.89 tokens a step) | 11.43 (2.50 a step) |
| plain AR | **38.54** | **62.32** |

Two cliffs explain it: the **verify** degrades between 500 K and 600 K (63.8 → 150.9 ms, i.e. ~245 →
~100 GB/s — the resident expert sidecars stop being resident), and the **draft** collapses above 640 K
(6.0 → 91.7 ms). At 48 K the drafter costs 37.7 ms a step for 106 MB, which is 340× off its own byte
floor, because the one global draft layer walks every key one warp iteration at a time. Break-even
needs ~7 of 8 accepted drafts, and prose accepts 2–3. The switches were removed from both launchers
(`9f74c254`); the engine code is still there behind env vars if it is ever revisited.

### 8.2 `IK2_FULL_WINDOW`

A non-bit-exact lever that made the 8 full-attention layers read only the last N keys. It bought 7.1×
at 393 K (13.52 → 95.73 tok/s) and made a 600 K prompt readable at all, and it was priced honestly
with a needle test at 22 251 tokens: PASS at N = 32 768, FAIL at 16 384 and 4 096. The user rejected
it; it was removed (`9f74c254`). Consequence to keep in mind: long-context decode is back to
64.1 / 45.2 / 35.4 tok/s at 128 K / 256 K / 393 K, and a 600 K prompt cannot be prefilled.

---

## 9. The measurements

All numbers below are from this machine with the production config unless stated. Run-to-run noise is
**±12 % on prefill** and up to **±20 % on decode at 48 K**, so only interleaved paired runs resolve
differences below ~15 %.

### 9.1 Prefill

**Ceiling by prompt length** (chunk 7 168, INT4 KV, all experts resident, two reps):

| prompt tokens | tok/s |
|---|---|
| 16 384 | **2 954** (2 843 / 3 066) |
| 44 288 | 2 613–2 649 |
| 600 000 | 2 483 |

The 3 053 tok/s in `docs/XTX-7900XTTX-BENCHMARKS.md` was a 16 K prompt with **FP16 KV** and chunk
9 216. With INT4 KV the attention cannot use the tensor-core path
(`const bool mma = (g_attn_mma == 1 || (g_attn_mma == 2 && !Ly.sliding)) && !kv_is_int();`,
`ik2_engine.cu:3538`), so a 7 168 chunk beats 9 216 here.

**The environment space is exhausted.** At 44 288 tokens against a 2 613 baseline: `IK2_FLASH_NW=16`
2 490, `=4` 2 512, `IK2_FLASH_BN=64` 2 530, `IK2_ATTN_GQA=0` 2 609, `IK2_EXPERTS_PREFILL_WMMA=1`
2 605, `IK2_INT4_PREFILL=1` 2 582, `IK2_GATE_FUSE=0` 2 596, `IK2_RMS_FUSE=0` 2 602; `--threads
8/16/32` → 2 605.0 / 2 605.5 / 2 609.9. At the fast configuration (ctx 131 072, chunk 16 384) against
2 810: `IK2_INT4_PREFILL=1` 2 754 / 2 783, `IK2_FLASH_NW=16` 2 700 / 2 699,
`IK2_EXPERTS_PREFILL_WMMA=1` 2 805 / 2 819. Nothing beats the defaults at either chunk size.

**Phase split** (4 096-token chunk, `IK2_PROF=1`; read the shares, not the absolute times, because
the profiler syncs per phase and costs 19 %): attention 1.03 s (projections 0.618, output 0.313),
experts 1.21 s (gather 0.393, gemm16 0.546, scatter 0.118), loop gates 0.244 s, router 0.03 s.
The projections run at ~13.5 TFLOPS, which is **11 % of the card's ~123 TFLOPS FP16 matrix peak** (or
22 % of its 61 TFLOPS FP32 rate — both are quoted in the docs; the 123 figure is the right one for
WMMA work). The expert GEMMs are ~1 TFLOPS because the prefill MoE is 128 small GEMMs of ~256 rows.

**The per-visit floor** (`IK2_VPROF4=1`, the useful discovery of the last round): a chunk's cost is
**4.36 ms per visit + 0.0065 ms per token**, not per chunk and not per token. A 17-token chunk costs
209.4 ms (4.36/visit), an 832-token chunk 492.7 ms (10.27/visit), a 7 168-token chunk 2 457.8 ms
(51.20/visit). The cause is `run_prefill_moe` looping the experts on the host with six kernels each —
~540 launches a visit at ~8 µs. On a 7 168-token read that is 209 ms of 2 458 = 8.5 %. Eight other
candidates were measured and excluded (§12).

This also explains the 16 K chunk gain exactly: 44 288 tokens is 7 chunks at 7 168 and 3 at 16 384,
and four fewer chunks at ~300 ms is 1.2 s of a 17 s read = 7 %, against the measured +7.3 %.

### 9.2 Decode

Single stream, greedy, 24–32 tokens after the prompt:

| prompt | base | with the (now removed) window | notes |
|---|---|---|---|
| 64 | 112–119 | — | 112.17 with the CUDA graph, 79.35 without (+41 %) |
| 8 192 | 89–107 | — | spread ±7 % process to process |
| 48 000 | 85.6–88.7 | 64.86 | the window barely helps: KV is not dominant there |
| 128 000 | 64.07 | 96.54 | |
| 256 000 | 45.17 | 93.17 | |
| 393 000 | 35.41 | 95.73 | |

Every documented bit-exact knob was measured and is neutral or worse: `IK2_DECODE_P=32` −1.7 %,
`IK2_FA_RDNA3=15` −1.9 %, `IK2_MV_SLOT_MAJOR` / `IK2_MV_DENSE_NW` / `IK2_LOOPBANK_FUSE` +1.5 % as a
combo (rejected: inside the noise, and a prefill check read 2 515 vs 2 619), `IK2_AR_KSTEP` no effect
on the single stream, `IK2_INT4_DENSE=0` catastrophic (14.7 vs 35.68 tok/s at 128 K).

### 9.3 The conversation cache

42× on turn 2+ at 48 422 tokens (§6.1). Restore 76.3 → 41.2 ms after pinning; park 143.0 → 120.7 ms.
A cached turn still takes ~360 ms, and the restore is only ~41 ms of it — the rest is the short
continuation chunk (a 17-token chunk costs 209 ms, §9.1), not the cache.

### 9.4 The quality set

`quality.py` — 11 fixed cases (arithmetic, a chain, code, a bug fix, exact JSON, a syllogism, a
recall, a Chinese reply, a translation, a needle, a no-loop instruction). **Every configuration
shipped passed 11/11**, and `quality.py diff <before> <after>` proves bit-identical answers for the
bit-exact changes. Note the trap: `max_tokens` must be at least `max(intended) * 4, 448` because the
model thinks first and the server caps thinking at 256 tokens — a small cap measures truncation, not
quality (a first run scored 6/11 purely from that).

---

## 10. The decode budget (new, and the most useful artefact here)

### 10.1 The old profiler was blind, and the reason is HIP

`IK2_PROF_FAST=1` prints a 13-phase breakdown, but with `IK2_GRAPH=1` (the serving default) every
phase reads `0.000`. Cause: `pf_fast::mark()` is called only from `one_token_launches()`, which on the
graph path runs **only inside the capture window**; a replayed token calls `cudaGraphLaunch` and then
`finish()` with `nmark == 0`, so no delta is computed.

The subagent's Part A fixed the snapshot (the capture's mark table is now stored, 484 marks) — and
then proved the deeper problem: **HIP accepts `cudaEventRecord` during capture, instantiates the graph
without error, and silently drops the event nodes.** All 72 graph runs print
`in-graph marks 484, timed 0`: not one of the 483 `cudaEventElapsedTime` pairs returns success. The
same binary with `IK2_GRAPH=0` times every pair (`marks 0, timed 11109`) and its phase sum matches the
measured token to −2.6…+4.7 %.

**So: you cannot time the phases of a captured graph on this stack.** Use ablation.

### 10.2 Phase ablation is the instrument

`IK2_ABLATE=attn|experts|proj|wo|head|router|norms|kv` removes a phase's launches. The seven disjoint
ablations sum to 99.4 / 96.5 / 102.0 / 94.6 % of the measured token at 64 / 8 192 / 48 000 / 131 072.

| phase | 64 tok | 8 192 | 48 000 | 131 072 |
|---|---|---|---|---|
| **attn** (prep_qkv + 96 attention kernels) | 1.40 (16.5 %) | 2.73 (26.3 %) | 4.56 (37.0 %) | **8.31 (54.3 %)** |
| **experts** (route + 384 expert GEMMs) | **2.98 (35.0 %)** | **2.98 (28.7 %)** | **2.95 (24.0 %)** | 2.76 (18.0 %) |
| **norms** (emb + input + moe norm/residual) | 1.66 (19.5 %) | 1.29 (12.4 %) | 1.83 (14.9 %) | 1.07 (7.0 %) |
| **proj** (q/k/v/r/gate GEMMs) | 1.03 (12.1 %) | 1.36 (13.1 %) | 1.13 (9.2 %) | 1.08 (7.1 %) |
| router_route | 0.60 (7.1 %) | 0.53 (5.1 %) | 1.13 (9.2 %) | 0.62 (4.1 %) |
| wo | 0.47 (5.5 %) | 0.93 (9.0 %) | 0.66 (5.4 %) | 0.39 (2.5 %) |
| head (final norm + 201 k logits) | 0.32 (3.8 %) | 0.19 (1.8 %) | 0.30 (2.4 %) | 0.26 (1.7 %) |
| other | 0.05 | 0.36 | −0.25 | 0.82 |
| **total ms/token** | **8.508** | **10.378** | **12.309** | **15.309** |
| **tok/s** | **117.5** | **96.4** | **81.2** | **65.3** |

The 131 072 column is trustworthy (repeats within 0.3–2 %); the 8 192 / 48 000 columns carry ±0.3–0.5
ms of process noise (their repeats differ 12–24 %), so `router` at 48 000 and `wo` at 8 192 there are
noise.

### 10.3 What it means

- **Not bandwidth, not FLOPs — latency and occupancy.** At 131 072 the whole token moves 4.09 GB in
  15.31 ms = **267 GB/s, 28 % of the 960 GB/s peak**; at the byte roof it would be 4.26 ms (234 tok/s).
  Attention alone moves 1.151 GB at **138 GB/s (14 % of peak)**, and its arithmetic intensity of
  11.2 FLOP/B puts its own roofline at 10.8 TFLOP/s against 1.55 TFLOP/s achieved — **14 % of its own
  roofline**. It is a serialized per-key chain of 96 small launches.
- **Already efficient, leave alone**: head 0.248 GB at **828 GB/s (86 % of peak)**; experts 549–593
  GB/s (57–62 %); proj 487–613 GB/s (51–64 %).
- **`norms` is the surprise**: ~0.5 MB, 1.1–1.7 ms, 96 launches at 11–17 µs each. One 463 M-parameter
  head GEMV costs a tenth of one norm launch.
- **Context-independent floor**: with attention ablated the token is 7.0 ms at every length.

Headroom at the byte roof: attention **7.1 ms** at 131 072 (8.31 → 1.20), experts 1.05–1.28, proj
0.39–0.67, norms ~1.1–1.4 (latency, not bytes).

### 10.4 The instrument's code and state

Uncommitted at the time of writing: `engine/src/ik2/ik2_engine.cu`, **131 insertions / 51 deletions**,
every new path env-gated and default off — `pf_fast` snapshot (`:428`), `timed_total` (`:430`), report
header (`:464`), the `IK2_ABLATE` enum/init (`:3427-3437`), its consultation (`:3456`), the capture
snapshot (`:3977`). Verified: 39/39 serve tests, `quality.py` 11/11, and `quality.py diff` against the
pre-change build shows **identical answers**, so the default path is behaviourally unchanged.

Raw data: `C:\Users\liedw\AppData\Local\Temp\decode-budget.json` (80 rows) and `decode-budget.md`.
Drivers: `ik2budget.py`, `ik2report.py`.

---

## 11. The upstream investigation

Upstream is `github.com/Niko1221/Strata`, head `8db8753d` (2026-11-28) against our base `afed622e`.
Its recent work is all in `engine/src/inkling2/` (the production inkling2 backend, version 0.1.71),
not in our `engine/src/ik2/`. The full report is `MERGE-REPORT-ik2-upstream.md` (untracked, 295
lines); the parts that matter:

### 11.1 DFlash 2 — the policy is portable, the drafter is not

Files: `engine/src/inkling2/cuda/ink_dflash2.cuh` (58,974 B), `ink_dflash2_kernels.cuh`,
`ink_dflash2_path.cuh`, `ink_5090_draft_policy.cuh` (33,070 B), and the backend-neutral host rule
`engine/include/strata/core/ink_draft_rule.hpp` (6,969 B). HIP port exists
(`hip/ink_hip_df2.hip.h`, 84,448 B).

The **fixed cost model** is the interesting part: `ema_plain_base_ms = 4.72`, `ema_draft_ms = 1.30`,
`verify_scale = 1.00`, `ema_df2_rate = 0.52`, `probe_interval = 8`, and a verify curve
`kCurve[17] = {4.72, 4.72, 6.11, 7.27, 8.11, 8.96, 9.96, 10.88, 11.76, 13.76, 14.32, 14.91, 15.44,
15.96, 16.49, 17.02, 17.55}` ms for M = 0..16, `+0.53*(m-16)` beyond. The context term has a comment
worth remembering: *"tc_attn reads the entire global KV cache ONCE per 5-row slab (nslab = 1 for
M = 1..5), so M = 2..5 pays ZERO extra long-KV penalty"*. The policy picks the verify width by
`best_rate = max over m in [2..max_w] of e_tok[m] / (ema_draft_ms + t_verify_ms(m, apos))` against
`plain_rate = 1/t_plain_ms(apos)` — expected tokens per millisecond, not a fixed window.

The **residency rule** (`ink_draft_rule.hpp`) is the directly reusable part and it was measured on our
card class: a 20 GB RX 7900 XT with a 536 MiB sidecar went hybrid — **decode 65.7 → 52.3 tok/s,
prefill 1715 → 794 tok/s**. Hence `kDraftTierCutLimit = 0.10`, `kDraftPlainCtxHybrid = 2048`,
`kDraftPlainCtxSlowArch = 3072`. The rule only ever turns drafting **off**.

Measured wins: Metal `eae3ca0f` chat 57.0 → 81.0, json 135.1, code 131.3 tok/s (prose 55.9, i.e. 19 %
acceptance); 5090 Laptop `fb497b98` decode 241 vs 201. None of it is CUDA-only, but the numbers are
5090/Metal-calibrated.

**Relevance**: our drafter was removed (§8.1), so only the residency rule is actionable today.

### 11.2 RCO / token-group prefill (`93e5e393`)

`k_ink_moe_iq_tc<GU,WT,TG>` in `engine/src/inkling2/cuda/ink_moe_cuda.cuh`: 128 threads, a warp
decodes the A fragments of a 32-value weight block **once**, then runs `TG` int8 MMAs against `TG`
activation fragments with `acc[NMAT][TG][4]`; `STRATA_INK_IQ_TG` default 8 = 64 tokens per weight
decode. The commit message's claim is structural only — *"the first version decoded the block again
for every group of 8 tokens: 16 times for the 128 tokens an expert gets from a 2048-token chunk"* —
and **there is no tok/s figure anywhere in the tree for it**.

**Relevance**: this is exactly our bottleneck (128 small GEMMs at ~1 TFLOPS). See §11.7 for the better
shape to port.

### 11.3 The non-atomic MoE reduction (`90577e65`) — we already do this

Upstream replaced float atomics in the prefill MoE with a non-atomic reduction, at 2.4–4.5 % prefill
cost (4 K 27 561 → 26 311 tok/s), to make 16/16 documents identical across three server starts.

Our side is **already non-atomic and order-fixed**: `scatter_add_rows_kernel` (`ik2_engine.cu:2180`)
is one block per row with a float4 read-modify-write, and `moe_batch_scatter_kernel` (`:2197`) is one
block per token with a serial scan. The only `atomicAdd`s in `engine/src/ik2` are two sampling
histograms and one int expert count. Nothing to port; worth adopting is upstream's *test* (three
server starts, same tokens).

### 11.4 A teacher-forced KL harness

`engine/src/inkling2/ink_tail_kl.h` (21,789 B) is a CLI mode:
`strata-inkling --native MODEL --max-context N --tail-kl CORPUS.tsv --tail-cfgs CFGS.tsv --tail-out DIR
[--tail-chunk 2048]`. The exact baseline runs first in the same process; each variant is compared
against it; the output is 12-byte records (float KL, float dNLL, uint32 top-1 match) plus
`summary.jsonl`. The **floor** is the same-engine floor (KL between two runs of the same config,
0.0006–0.0013), so a delta inside it means no measurable change and `EXACT 0.000000` means
bit-identical.

**Why we want it**: every non-bit-exact change we might make (§13) is currently judged only by the
11-case fixed-prompt set, which is coarse. A `--kl` mode in `engine/src/ik2/ik2_main.cpp` (1,153 B)
would make each change measurable on real text.

### 11.5 Decode attention on matrix cores — upstream did not solve gfx1100

CUDA has it (`engine/src/inkling2/cuda/ink_attn_tc.cuh`, `k_ink_attn_tc`): one block per (KV head,
key slice, group of up to 16 verify rows), 32-key tiles, `kLd = 136` padded FP16 LDS, measured
**0.96 ms vs 9.99 ms per 128 K visit at M = 16 on an RTX 5070 (10×)**, 128 K decode 84 → 238 tok/s.

HIP has **no decode** tensor-core attention: `hip/ink_hip_ops.hip.h:2103` and
`hip/ink_hip_r9700_attn.hip.h:230` are prefill-only and gated `__gfx1201__`. And both upstream TC
kernels fold 3 query heads into M, so at M = 1 they fill 3 of 16 rows.

**Relevance**: our visit is not FLOP-bound (§10.3), so a TC port buys little; the only cheap piece is
the split-count policy from `slices.hpp`.

### 11.6 A settings register

`tools/settings_register.py` (30,208 B) scans the engine for `STRATA_*` names that are the literal
argument of `getenv`, keeps a JSON register with automatic fields plus hand-kept
`status`/`owner`/`note`, and `--check` exits 1 on drift. 1,441 settings upstream. For our ~60 `IK2_*`
switches it is either a rename to `STRATA_IK2_*` or a two-regex fork, then `--check` in CI. Cheap, and
it turns "which flag is still load-bearing" into a test.

### 11.7 Basalt (`github.com/jesdga95/basalt`) — design, not code

CUDA sm_120/121 only, 2,320 stars. The file that fits us is
`src/models/qwen4exp/prefill/moe_fused_iq.cu` (58,768 B): an activation block is `x = d_x·a` with int8
`a`, a weight block is `w = d_w·q`, so `sum w x = d_w·d_x·sum(q·a)` and `|sum q a| ≤ 32·127·127 < 2^22`.
Its v2 kernel copies raw GGUF bytes with 16-byte `cp.async`, decodes weights **straight into the MMA A
fragments**, and *"gives every warp its own 32 weight rows against all the item's routed rows (up to
128, 16 n8 tiles), so each weight is decoded once per item"*. Its `1.5·2^23` int→float trick is
unnecessary on gfx1100 because `__builtin_amdgcn_wmma_i32_16x16x16_iu8` returns int32 and
`|dot| < 2^22` makes `__int2float_rn` exact.

Also useful: `src/kernels/cuda/expert_tile.cuh`'s tile/stage vocabulary (`Cfg<TY,K,TT,ROWS,NS>`,
`kChunk = 128`, `SMEM ≤ 100 KB`, *"Every shape gives an entry the same bits"*), `slices.hpp`'s
`slice_count(sms, resident, heads, lo, hi)`, `kernels_parity.cpp`'s row-invariance test, and
`draft_policy.hpp`'s `timed = false` determinism option.

---

## 12. The graveyard — everything that was tried and did not work

Recorded so nobody repeats it. Each entry was measured on this machine.

**Prefill**

- `IK2_EXPERTS_PREFILL_WMMA=1` — 2 605 vs 2 613 (noise); at 16 K in the old docs it was −40 %.
- `IK2_INT4_PREFILL=1` — 2 582 vs 2 613 at chunk 7 168; 2 754/2 783 vs 2 810 at chunk 16 384.
- `IK2_WMMA_GEMM=0` (rocBLAS) — **1 681 vs 2 613**; the WMMA INT4 GEMM is already the fast path.
- `IK2_INT4_DENSE=0` — 2 604 (noise) in prefill, but **14.7 vs 35.68 tok/s** in decode at 128 K.
- `IK2_FLASH_NW=4/16`, `IK2_FLASH_BN=64`, `IK2_ATTN_GQA=0`, `IK2_GATE_FUSE=0`, `IK2_RMS_FUSE=0`,
  `--threads 16/32` — all inside the noise.
- `IK2_KV=f16` at ctx 131 072 — the KV becomes 6.66 GiB against 1.35 GiB and the read drops to
  **261 tok/s** because the extra 5 GiB evicts the resident expert sidecars.
- A masked expert GEMM for the whole prefill MoE (`IK2_PF_MOE_BATCH`, implemented then reverted): it
  fixes the 17-token case (4.36 → 3.27 ms/visit) and destroys the long read (**2 458 → 6 399 ms**),
  because the kernel launches a block per expert and prefill tiles rows by scratch capacity.
- `IK2_INT4_LAYERS=0` (NVFP4 cache path) — 116.29 ms/visit vs 4.36.

**Decode**

- Every documented bit-exact knob (§9.2) — neutral or worse.
- `IK2_INT4_DENSE_MULTI=1` — a real −27 % on the **verify** (57.0 → 41.7 ms) and 11/11 quality, but
  not bit-exact and only useful to a drafter; kept documented, not enabled.
- `IK2_ATTN_ILP4=1` (four keys in flight, four accumulator sets) — **slower**: 78.93/77.52 vs
  80.48/79.88 tok/s at 48 K and 102.74/106.38 vs 115.44/109.39 at 64 tokens. The loop is not limited
  by the accumulator chain; register pressure costs the occupancy it needs. Reverted.
- `IK2_FA_SPLIT=1` (120.18), `IK2_ATTN_WIDELOAD=1` (120.30), `IK2_ATTN_ONEPASS=1` (112.62) against a
  119.05 base at 64 tokens — inside ±3 %.
- `IK2_ATTN_MMA=1` with f16 KV — **hangs**: no `DONE` after 600 s at ctx 131 072 and again at ctx
  8 192. `attn_decode_mma_kernel` (`ik2_kernels.cu:1804`) has no barrier and bounded loops, so it is a
  bad memory access, not a deadlock. Leave it dead.

**Other**

- `IK2_MOE_GROUP_EXPERT=1` — no effect at 20 K, **2.9× worse** at 655 K.
- `IK2_VERIFY_MSHARED=1`, `IK2_DRAFT_ATTN_GQA=1` — no change at 655 K.
- `IK2_AR_KSTEP=1 IK2_AR_K=2` — 106.48 vs 106.90 tok/s on the single stream (the earlier +3.2 % was
  the batch path).
- `IK2_KV_HOST=1` — frees 5 157 MiB, decode −60 %.
- DSpark in every configuration (§8.1).

---

## 13. Where the remaining headroom is

Ranked by expected gain per unit of work, from §10:

| # | lever | now | target | why it is credible | effort |
|---|---|---|---|---|---|
| 1 | **attention: position-major LDS tile kernel** | 8.31 ms @131 K | ≤ 4.0 | 138 GB/s of a 960 GB/s roof; 14 % of its own roofline; 96 launches; the current per-head block reads 64 of every 128 bytes | M |
| 2 | **norms: fuse the two norms per visit** | 1.66 ms @64 tok | ≤ 0.5 | 96 launches at 11–17 µs for 0.5 MB; one head GEMV costs a tenth of that | S |
| 3 | **proj: K-stage pipeline + occupancy** | 1.03–1.36 | ≤ 0.85 | 51–64 % of peak; Basalt's `Cfg`/`NS` vocabulary | M |
| 4 | **experts: prefetch visit k+1 during visit k's attention** | 2.98 | ≤ 2.5 | 57–62 % of peak, and the 48-visit chain is RAW-serialized | M |
| 5 | router_route | 0.60–1.13 | ≤ 0.6 | 9.2 % of the token for a 590 KB matrix | S |
| 6 | prefill: IQ codec into the existing WMMA expert kernels + projection pipeline | 2 613 tok/s @44 K | ≥ 3 200 | expert GEMM ~1 TFLOPS vs projections 13.5 | M |

If 1–4 land: **131 072 → ~10 ms (≈ 100 tok/s, +53 %)** and **64 tokens → ~7.0 ms (≈ 143 tok/s,
+22 %)**.

---

## 14. The plan that follows

1. **Land the instrument** — commit the timer + ablation, and keep §10 here as the decode report
   (fold the raw `decode-budget.md` appendix in if it ever needs the 80 rows verbatim).
2. **Stage A — norms fusion** (`IK2_FUSE_NORM=1` then default): fuse `emb_norm` + `input_norm` per
   visit into one kernel that also applies the residual, and fold `moe_norm` into the router's
   prologue. Bit-exact, so the gate is `quality.py diff` = identical. Acceptance: norms ≤ 0.6 ms at
   64 tokens, ≥ 130 tok/s at 64 tokens.
3. **Stage B — attention tile kernel** (`IK2_ATTN_TILE=1`): a block owns a key slice **and all eight
   KV heads**, so each position's 512-byte K row is read once, fully coalesced; K/V codes and scales
   stage in LDS as int4; the existing `[qi][H][P][130]` + `attn_combine_gate_kernel` contract is kept;
   the split count comes from a `slice_count`-style policy instead of the fixed 128. Kill criterion:
   if the first variant cannot reach ≤ 6.5 ms at 131 072, stop and report the ceiling. Acceptance:
   attn ≤ 4.0 ms and ≥ 90 tok/s at 131 072; numerics change stated and priced.
4. **Stage C — proj and expert overlap**: K-stage pipelining + ≥ 2 blocks/SM, and issue the next
   visit's expert reads during the current visit's attention. Acceptance: proj ≤ 0.85, experts ≤ 2.5.
5. **Stage D — prefill**: feed the resident-INT4 path (`ik2_engine.cu:3058-3088`) through the
   already-present WMMA entry points (`:3103-3119` → `ik2_kernels.cu:6179`/`:6210`) with an
   IQ4_XS/IQ3_XXS codec dispatch, decoding each weight fragment once for the routed rows (Basalt's v2
   shape). Acceptance: ≥ 3 200 tok/s at a 44 288-token prompt with chunk 7 168.
6. **Stage E — verify and ship**: 39 serve tests, `quality.py` 11/11 plus `diff` per stage, the 4-turn
   probe, `/health`, both launchers parse-checked, docs updated, one commit per stage with `[Engine]` /
   `[Docs]` prefixes, pushed to `liedwardtw/Strata` `main`.

Not to be revisited without new evidence: speculative decoding, `IK2_FULL_WINDOW`, tensor-core decode
attention, and the dead `attn_decode_mma_kernel`.

---

## 15. Code map — the anchors that matter

**Serving loop** (`engine/src/ik2/ik2_engine.cu`)

| line | what |
|---|---|
| 7492-7494 | the eos set: the GGUF `eos_token_id` plus 199999 |
| 7900-7956 | the batched scheduler (not used at `g_parallel = 1`) |
| 7986-8045 | `GEN` parsing, the `ids.empty() || ids.size() + max_new > ctx` guard |
| 8072-8111 | the conversation-cache LCP + snapshot selection (rewritten: content-addressed) |
| 8117-8156 | the two prefill paths (T_sup super-chunk when `n_pass == 1`; otherwise the chunked loop, both now print `PP`) |
| 8174-8187 | park after prefill |
| 8208-8262 | the decode loop (AR) and the speculative branch |
| 8263-8277 | the `DONE` line |
| 8389-8405 | the per-request decode profile print (stderr) |

**Conversation cache**

| line | what |
|---|---|
| 7241-7247 | `struct Snap` (now with `toks`/`sigs` and pinned vectors) |
| 7266-7307 | the budget, `n_snaps`, the lazy `alloc_snap` |
| 7309-7349 | `snap_copy` (grows the full-attention buffers on save) |
| 7350-7363 | `reset` (no longer clears every snapshot) |
| ~7438 | `park_state` with `IK2_CONV_CACHE_PARK_MIB` |

**Prefill MoE** — `run_prefill_moe` at `:2938`; the resident-INT4 branch `:3058-3088`; the NVFP4-WMMA
branch `:3103-3119`; kernels `ik2_kernels.cu:6179` (`experts_prefill_gate_up_wmma_kernel`) and `:6210`
(`_down_`).

**Decode attention** — `attn_split_int_gqa_kernel` `ik2_kernels.cu:7436-7539`, launch `:8216`
(`grid(Hkv, P)`, 128 threads, `P_full` default 128, `P_sl = min(128, (window+63)/64)` = 16), combine
`attn_combine_gate_kernel`, the dead `attn_decode_mma_kernel` `:1804`.

**Dispatch gates worth knowing** — the attention MMA gate `ik2_engine.cu:3538`; the flash-int4 gate
`:2708-2715`; `matmul`'s INT4/f16 dispatch `:1050-1083`; the batch-MoE gate `:4327-4384`.

**Server** — `terminal/serve/server.py`: `_progress()` ~:5304, `_live_read()` next to it, the PP parse
sites ~:1475 and ~:2552, the finish backstop just before `if cancel.is_set()`, the record state
(`reading` → `generating`) around `trace["first_token_s"]`, and `end_tokens.py:9-25`.

**Launchers** — `D:\Inkling-data\deploy\start-daily.ps1` (`param([int]$Ctx = 655360, [int]$Chunk =
7168)`, the env map, the config write, `--host 0.0.0.0`) and `scripts/native-serve/run-native-serve.ps1`
(the portable pair).

---

## 16. Operational traps

- **`start-daily.ps1 > file 2>&1` hangs forever** — the detached serve inherits the redirected
  handle. Use `Start-Process powershell -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File',
  'D:\Inkling-data\deploy\start-daily.ps1' -WindowStyle Hidden`, then poll `/health` for ~75 s.
- **Killing the job that started the serve kills the serve.** Restart afterwards.
- **A leftover CLI engine holds VRAM** and makes the serve's engine fail to load (`/health` reports
  `loaded: false` while a stale `strata-ik2` pid lives). Kill every `strata-ik2` before restarting.
- **Two engines do not fit in VRAM.** Stop the 8099 serve before any measurement on 8098.
- **`Get-NetTCPConnection -LocalPort 8099` can lie.** Trust an HTTP request.
- **PowerShell has no heredoc** — write commit messages with `[IO.File]::WriteAllText` and use
  `git commit -F <file>`. `git add -u` stages only tracked modifications.
- **Push needs the non-interactive credential form**, or Git Credential Manager opens a GUI and hangs:
  `GIT_TERMINAL_PROMPT=0 GCM_INTERACTIVE=never git -c credential.interactive=false -c
  credential.username=liedwardtw push liedwardtw fix/ik2-prefix-cache:main`.
- **A `-D` value with a dot splits** (§4.3).
- **A Debug build looks like a hang** (§4.2).
- **The GEN id list is comma-separated** (§5).

---

## 17. Commit history (25 commits, `15fe4296` … `f1eda445`)

| commit | what |
|---|---|
| `15fe4296` | reuse a parked conversation after an unrelated request (the cache fix) |
| `8f7a9b0a` | size the INT4 expert cache from the budget; report the decode split; 7168-token chunks |
| `2ee471da` | seed the drafter per prefill chunk; report the accept rate |
| `c2db8667` | cap the conversation park; full layers read a window |
| `88d64edc` | 16-byte loads in the INT4 prefill gather |
| `9f582341` | docs: the measured prefill ceiling and the long-context levers |
| `422e6280` | the window bounds the prompt pass too |
| `3e92ccdb`, `1e09dd52` | the 8 192-token chunk cliff; `-Ctx`/`-Chunk` parameters |
| `a85ea356` | the launcher takes the chunk as a parameter |
| `6c6e8464` | separate the decode profile's launch cost from its real work |
| `15667fac` | park the finished reply after `DONE`, not inside the decode timer |
| `311feb95` | the prefill ceiling, and why 4 000 tok/s is out of reach |
| `c6b7500f` | a 16 K chunk buys 7.3 % if the context is not 640 K |
| `18e15704` | ring the drafter's FP8 KV cache (it crashed at 2048 positions) |
| `74fd8f4b` | print what the conversation cache costs |
| `8d05f651` | pin the conversation cache's host buffers |
| `9f005773`, `ebd507b9`, `f3e59682` | the per-chunk floor; eight causes ruled out; three more; the masked GEMM reverted |
| `0da970f5` | time a chunk per visit — the floor is per visit |
| `30017d88` | offer DSpark as an opt-in `-Draft` switch (later removed) |
| `d369211a` | the prefill knob space is exhausted at both chunk sizes |
| `9f74c254` | remove the drafter wiring and the full-attention window |
| `f1eda445` | the ILP restructure of the key loop loses |

After that table was written: `c9e31c18` (this handover), then the per-phase timer and the
`IK2_ABLATE` ablation (`pf_fast` capture snapshot, `timed_total`, the `IK2_ABLATE` enum — env-gated
and default off), then the tooling move to `tools/ik2-bench/`, the upstream report at the repo
root, `notes/`, and `XTX-7900XTX-LINUX.md`.

Documents: `XTX-7900XTX-SETUP.md` (install/build), `BENCHMARKS.md` (the original numbers),
`OPTIMIZATIONS.md` (what was tried), `VRAM.md` (the budget), `LIMITS.md` (the long one — every
negative result and the current ceilings), `QUALITY.md` (the quality set), `DSPARK.md` (the drafter).

---

## 18. The current problems, in one list

Everything known to be wrong, unfinished or unexplained, with where it lives. "Latent" means the
default configuration never reaches it but a future change can.

### Defects

| # | Problem | State | Where |
|---|---|---|---|
| 1 | `attn_decode_mma_kernel` **hangs** — with `IK2_KV=f16 IK2_ATTN_MMA=1` the engine never prints a `DONE`, at any context (600 s timeout at 131 072, no `DONE` at 8 192) | open; the path is dead code. Do not revive it as-is: no `__syncthreads`, bounded loops, so it is a bad access, and the scratch contract is `n_split*kWaNW*H*(kFaD+2)` floats | `engine/src/ik2/ik2_kernels.cu:1804`, launch `:6762` |
| 2 | The F32 draft KV cache has **no ring** — only the FP8 path was ringed (`18e15704`); `IK2_DRAFT_CTX_CAP` with the F32 path would walk off the buffer the same way the FP8 path used to | latent (no drafter in the shipped config) | `engine/src/ik2/ik2_draft.cu:688-691` |
| 3 | The expert cache's `pmin = E` floor is never clamped to the budget — at `IK2_INT4_LAYERS=24` the clean `--cache-gb too small` refusal is gone, so an over-long context allocates past the budget and dies hard instead of refusing | latent; my clamp only covers the int4-budget case | EC sizing in `engine/src/ik2/ik2_engine.cu` (~`:1403`) |
| 4 | A stray `</think>` sometimes precedes the content of a reply | open, pre-existing, not touched by this work | server marker handling |
| 5 | The model wraps **string tool arguments in extra quotes** (`{"name":"\"Ada\""}`), so a path-taking tool receives a quoted path and fails; this is why the first DSH subagent could not read a file | open; it is the model's own output habit, not a regression — `terminal/serve/frontend.py` passes the parsed value through unchanged | model behaviour |
| 6 | The LAN serve has **no API key** | deliberate (a trusted network); revisit if it ever leaves the house | `--host 0.0.0.0` in the launcher |

### Measured ceilings (not defects — the numbers to beat)

- **Prompt read**: 2,954 tok/s at 16 384 tokens, 2,613 at 44 288, 2,483 at 600 000. The
  environment space is exhausted at both chunk sizes; 4 000 needs a different GEMM stack.
- **The per-visit floor**: 4.36 ms a visit × 48 visits = 209 ms, 8.5 % of a 7 168-token read;
  ~540 launches a visit from the per-expert MoE loop. The masked-GEMM attempt removed the
  launches and lost the long read (2 458 → 6 399 ms), so a fix must keep per-expert row locality.
- **The chunk cliffs**: chunk > 16 384 collapses at any context; chunk 8 192 collapses at a 640K
  context (VRAM paging — `loop_gates` 0.545 → 5.755 s while the MoE phases get faster); a
  context above 131 072 with a 16 K chunk pages.
- **Decode**: 117.5 tok/s at 64 tokens, 96.4 at 8 192, 81.2 at 48 000, 65.3 at 131 072. At 131 072
  the token moves 4.09 GB at **267 GB/s = 28 % of the 960 GB/s peak**; attention reaches 14 % of
  its own roofline. Both are kernel-efficiency problems.
- **`norms`**: 1.66 ms of a 64-token token for ~0.5 MB, 96 launches at 11-17 µs each. Unexplained
  and the cheapest-looking remaining win (§13.2).
- **The conversation park**: 3.75 GB/s (park) and 10.98 GB/s (restore) at 48 422 tokens on
  Windows; PCIe 4.0 x16 allows 25 GB/s. This is the one place a Linux port is expected to pay
  (`XTX-7900XTX-LINUX.md`).
- **A 600 000-token prompt cannot be read** since `IK2_FULL_WINDOW` was removed: 413 GB of KV
  reads, no `DONE` at 600 s.
- **The quality gate is 11 prompts, not perplexity.** No logits are exposed through the OpenAI
  API, so a `--kl` mode in the engine (the upstream `ink_tail_kl.h` design) is the way to make
  lossy levers measurable on real text.
- **Noise**: ±12 % run-to-run for a prompt read, ±7 % for decode across processes. Nothing below
  15 % is resolvable from a single sample.

### Housekeeping

- The upstream investigation `MERGE-REPORT-ik2-upstream.md` is now committed at the repo root
  (37.5 KB, 295 lines) — it is the long form of §11.
- `notes/` (the previous session's logs and reports) is committed too, ~5 MB; the two
  `exact-build-engine*.log` files are 1.3 MB each and are build logs, not measurements.
- The measurement tools live in `tools/ik2-bench/` with a README, a Linux-shaped example config
  and the raw ablation data (`data/decode-budget.json`, 80 rows).

### Open questions

1. **Does the attention tile kernel actually reach 4 ms?** The design is sound (position-major
   loads, LDS staging, keep the combine contract) but the ILP experiment shows register pressure
   bites; the kill criterion is in §14.
2. **Where does the 11-17 µs per norm launch come from?** Too big for the kernel's work; measure
   one launch in isolation before designing the fuse.
3. **Can the experts beat 62 % of peak?** They are byte-bound on 1.6 GB per token; only prefetch
   overlap or fewer bytes will help.
4. **Is the per-visit prefill floor really launch-bound?** 540 launches at ~8 µs; the masked-GEMM
   attempt removed them and lost the long read.
5. **Would a `--kl` harness change any decision?** It would replace 11 prompts with real text.
6. **Is the 8 192-chunk collapse at 64 K/131 K the same mechanism as the 640 K paging?** Both look
   like VRAM pressure, but the 64 K case has plenty of room.
7. **Does the Linux port reach the numbers in `XTX-7900XTX-LINUX.md` §7?** Unmeasured; that table
   is the acceptance test.

---

## 19. Moving to Linux

`XTX-7900XTX-LINUX.md` answers it with numbers: what is expected to get faster and why (the host
↔ VRAM copies, the VRAM-budget cliff, the graph replay), what cannot get faster (the kernels),
the machine it needs (one fast core, ~2.5 GB of RAM for the processes, 24 GB of VRAM), what has
to be rewritten (only the PowerShell launcher), and an acceptance table to run on the new box.

The short version of the port: the engine needs **no code change** — six `_WIN32` sites, all
`#ifdef`-guarded — the target is already in `engine/cmake/strata_gpu_engine.cmake:579-594`, and
`hip_backend.cmake` lists gfx1100 as validated. `python -m serve.server --engine strata --config
CFG --host 0.0.0.0 --port 8099 --api-monitor` is the whole launch, and `tools/ik2-bench/` has
every measurement script with its two hard-coded paths replaced by `IK2_CFG` / `IK2_PY`.
