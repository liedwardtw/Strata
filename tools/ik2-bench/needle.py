"""Long-context needle: a fact at the start of a long prompt, asked at the end.

  python needle.py --filler 3000 --code 7719        # ~? tokens of filler before the question
  python needle.py --filler 3000 --code 7719 --url http://127.0.0.1:8098

The point is to price IK2_FULL_WINDOW: the full-attention layers stop reading keys older than N, so a fact
buried at the start of a 24K prompt is the first thing to disappear.
"""
import argparse
import json
import urllib.request

PARA = ("The shipping ledger for the northern warehouse records pallets of dry goods, "
        "invoices, and the routine checks that the night shift performs before it closes the dock. ")


def ask(prompt, mx, url):
    body = {"model": "inkling-2-mini", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max(mx * 4, 448), "temperature": 0}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1200) as r:
        d = json.load(r)
    msg = d["choices"][0]["message"]
    return {"content": (msg.get("content") or "").strip(),
            "reasoning": (msg.get("reasoning_content") or ""),
            "prompt_tokens": d["usage"]["prompt_tokens"],
            "completion_tokens": d["usage"]["completion_tokens"],
            "finish": d["choices"][0].get("finish_reason")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--filler", type=int, default=3000, help="paragraphs of filler")
    ap.add_argument("--code", default="7719")
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--label", default="needle")
    args = ap.parse_args()

    prompt = ("Remember this: the access code for the north dock is %s.\n\n" % args.code)
    prompt += PARA * args.filler
    prompt += ("\n\nQuestion: what is the access code for the north dock? "
               "Answer with the four digits only.")
    r = ask(prompt, 16, args.url)
    ok = args.code in (r["content"] + r["reasoning"])
    print(json.dumps({"label": args.label, "filler": args.filler, "code": args.code,
                      "prompt_tokens": r["prompt_tokens"], "pass": ok,
                      "answer": r["content"][:120], "finish": r["finish"]}, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
