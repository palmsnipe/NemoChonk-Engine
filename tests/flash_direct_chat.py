"""Live OpenAI streaming regression for a dedicated idle Flash cluster."""
import argparse
import concurrent.futures as cf
import json
import time
import urllib.request


def ask(base, model, messages):
    body = dict(model=model, messages=messages, temperature=0, max_tokens=32,
                reasoning_effort="none", stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.monotonic()
    text, usage, first = "", None, None
    with urllib.request.urlopen(req, timeout=150) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                break
            ev = json.loads(raw)
            if "error" in ev:
                raise RuntimeError(ev["error"])
            usage = ev.get("usage") or usage
            for choice in ev.get("choices", []):
                delta = choice.get("delta", {})
                assert not (delta.get("reasoning") or delta.get("reasoning_content")), "unexpected reasoning"
                content = delta.get("content") or ""
                if content and first is None:
                    first = time.monotonic() - t
                text += content
    assert first is not None and usage, (text, usage)
    return text, usage["prompt_tokens"], usage["prompt_tokens_details"]["cached_tokens"], round(first, 4)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("base")
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--rows", default=320, type=int)
    ap.add_argument("--count", default=4, type=int)
    ap.add_argument("--tag", default="test")
    args = ap.parse_args()
    with urllib.request.urlopen(args.base + "/v1/models", timeout=10) as f:
        model = json.load(f)["data"][0]["id"]
    with urllib.request.urlopen(args.base + "/health", timeout=10) as f:
        suffix_len = json.load(f).get("direct_suffix_max", 2)
    codes = [str(732916 + 3187*i) for i in range(args.count)]
    chats = []
    for i, code in enumerate(codes):
        data = "".join(f"Depot {i} row {j} contains {j%61} crates.\n" for j in range(args.rows))
        text = f"Inventory {args.tag}-{i}. Remember the six-digit code {code}.\n{data}Return only the six-digit code."
        chats.append([dict(role="user", content=text)])
    previous = None
    with cf.ThreadPoolExecutor(args.count) as pool:
        for turn in range(3):
            results = list(pool.map(lambda chat: ask(args.base, model, chat), chats))
            print("turn", turn+1, "answer / prompt / reused / TTFT", results, flush=True)
            for i, (text, length, hits, _) in enumerate(results):
                assert text.strip() == codes[i]
                if previous and not args.baseline:
                    assert hits == previous[i][1] - suffix_len, (i, previous[i], results[i])
                chats[i].extend([dict(role="assistant", content=text),
                                 dict(role="user", content="Repeat the original six digits only.")])
            previous = results


if __name__ == "__main__":
    main()
