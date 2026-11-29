# The ik2 measurement tools

Everything in this folder produced a number that appears in `docs/XTX-7900XTX-*`. They are
small, dependency-free Python scripts (standard library only) that talk to the engine
either directly over its stdin/stdout protocol or through the Strata server.

They were written on Windows and are path-portable: two environment variables replace the
two places that used to be hard-coded.

```sh
export IK2_CFG=/srv/inkling/ik2-native-640k.json   # default: ./ik2-native-640k.json beside the script
export IK2_PY=$(command -v python3)                # default: the interpreter running the script
```

`ik2-native-640k.example.json` is the shape the launcher writes, with Linux paths. Copy it,
fix the paths, and point `IK2_CFG` at it.

## What each one answers

| Script | Question | Typical run |
|---|---|---|
| `ik2bench.py` | How fast is a prompt read? (one full read per repetition, cache defeated by a different first token) | `python3 ik2bench.py --tokens 44288 --reps 2` |
| `ik2dec.py` | How fast is decode, and where does the token go? | `python3 ik2dec.py --tokens 48000 --gen 24 --env IK2_PROF_FAST=1 --env IK2_GRAPH=0` |
| `ik2cache.py` | What does the conversation cache cost, and what is the per-chunk floor? | `python3 ik2cache.py --tokens 8000 --extra 17 --env IK2_VPROF4=1` |
| `ik2prof.py` | The prefill phase split (CLI mode, `IK2_PROF=1`) | `python3 ik2prof.py 4096` |
| `ik2budget.py` | The per-phase decode budget by ablation, four lengths | `python3 ik2budget.py` |
| `ik2report.py` | Renders `data/decode-budget.json` into the markdown tables | `python3 ik2report.py` |
| `ik2spec.py` | DSpark: accept rate, drafting and verifying milliseconds (CLI mode, where `SpecStats` prints) | `python3 ik2spec.py --ctx 20000 --gen 96 --draft /srv/inkling/mtp.safetensors` |
| `ik2probe3.py` | Four chat turns through the server: does the cache reuse, and is `finish_reason` right? | `python3 ik2probe3.py` |
| `ik2probe45k.py` | The same at 48k tokens | `python3 ik2probe45k.py` |
| `quality.py` | The 11-case quality gate | `python3 quality.py run mychange` / `python3 quality.py diff before mychange` |
| `evalenv.py` | Starts a candidate config on port 8098, then runs the quality gate | `python3 evalenv.py cand IK2_INT4_DENSE_MULTI=1` |
| `needle.py` / `needleenv.py` | Buried-needle recall at long context | see the note below |
| `ggufmeta.py` | A GGUF's metadata (architecture, eos, sliding-window pattern) without loading it | `python3 ggufmeta.py MODEL.gguf` |

`data/decode-budget.json` holds the 80 ablation rows behind `docs/XTX-7900XTX-HANDOVER.md` §10;
`data/decode-budget.md` is the rendered form.

## The traps that cost real time

- **The `GEN` line takes the ids as ONE whitespace-delimited token.** They must be
  comma-separated (`",".join(ids)`). Space-separated ids silently give a one-token prompt and
  a `PP 1 1 ...` line that looks like a working measurement.
- **One engine at a time.** The model needs ~19 GiB of a 24 GiB card; a second engine either
  refuses to start or evicts the first one's expert sidecars and every number afterwards is
  wrong. Stop the daily serve before a CLI run (`stop-daily.ps1` / `stop-daily.sh`), restart
  it after.
- **A running engine holds the binary open**, so the link step fails with
  `lld-link: error: failed to write output 'strata-ik2.exe': permission denied` (Windows) or
  `Text file busy` (Linux). Stop the serve before `ninja`.
- **`IK2_PROF_FAST` cannot time a captured graph.** HIP drops the event nodes: every phase
  reads 0.000 with `IK2_GRAPH=1`. Use `IK2_ABLATE` (`ik2budget.py`) for the budget, or
  `IK2_GRAPH=0` for the phase profile — but graph-off adds ~5-8 µs of host time per launch,
  so it overstates the small phases by 10-20x.
- **`IK2_PROF=1` costs 19% of the prefill and 3-4x on a short chunk** (it synchronises twice a
  visit). Read its shares, never its absolute times.
- **Two servers do not fit in VRAM.** `evalenv.py` and `needleenv.py` start one on 8098, so the
  8099 serve must be stopped first.
- **Run-to-run noise is ±12% for a prompt read and ±7% for decode across processes** (within
  one process, repetitions agree to 0.3%). Interleave the configurations, repeat twice, and do
  not believe a difference below 15% on a single sample.

## `needle.py` is historical

It measured `IK2_FULL_WINDOW`, which has since been removed (see
`docs/XTX-7900XTX-HANDOVER.md` §8). The script is kept because the *method* — put a code at the
very start of a long prompt, then ask for it — is the gate any future context-window or
KV-compression feature has to pass. As measured: PASS at a 32,768 window on a 22,251-token
prompt, FAIL at 16,384 and 4,096.
