"""Two requests through the running serve: the second continues the first, so it must be a cache hit."""
import json, sys, time, urllib.request

BASE = "http://127.0.0.1:8099"

def post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read()), time.time() - t0

FILLER = " ".join(f"Sentence {i} of the filler text that only exists to make the prompt long." for i in range(2600))
print("filler chars", len(FILLER))

def turn(messages, max_tokens=512, tag=""):
    body = {"model": "inkling-2-mini", "messages": messages, "max_tokens": max_tokens}
    out, wall = post("/v1/chat/completions", body)
    u, t = out.get("usage", {}), out.get("timings", {})
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    print(f"{tag}: finish={out['choices'][0].get('finish_reason')!r} prompt={u.get('prompt_tokens')} "
          f"cached={cached} completion={u.get('completion_tokens')} prompt_ms={t.get('prompt_ms')} "
          f"wall={wall:.1f}s text={out['choices'][0]['message'].get('content')!r}"[:400])
    return out

msgs = [{"role": "user", "content": FILLER + "\n\nReply with the single word OK."}]
r1 = turn(msgs, tag="T1")
msgs = msgs + [{"role": "assistant", "content": (r1["choices"][0]["message"].get("content") or "OK").strip()},
               {"role": "user", "content": "Now Reply with the single word TWO."}]
r2 = turn(msgs, tag="T2")
msgs = msgs + [{"role": "assistant", "content": (r2["choices"][0]["message"].get("content") or "TWO").strip()},
               {"role": "user", "content": "Now Reply with the single word THREE."}]
r3 = turn(msgs, tag="T3")
# A short unrelated request in between (what an agent's title call does), then continue the long thread.
turn([{"role": "user", "content": "Summarise this in three words: the cat sat on the mat."}], max_tokens=16, tag="SIDE")
msgs = msgs + [{"role": "assistant", "content": (r3["choices"][0]["message"].get("content") or "THREE").strip()},
               {"role": "user", "content": "Now Reply with the single word FOUR."}]
turn(msgs, tag="T4")
