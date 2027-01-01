#!/usr/bin/env python3
"""Parity / benchmark helper for NemoChonk-Nano TP=2.

Usage:
  python3 tests/nano_tp2_check.py --url http://127.0.0.1:8888 --out ref.json
  python3 tests/nano_tp2_check.py --compare ref.json --url http://127.0.0.1:8888
"""
import argparse, concurrent.futures, json, sys, time, urllib.request

PROMPTS = [
    ("france", "Quina és la capital de França? Respon en una sola frase.", 32, "none"),
    ("primes", "How many primes are there below 100? Answer with the number and a short list.", 64, "none"),
    ("code", "Write a Python function that returns the nth Fibonacci number. Output only code.", 96, "none"),
    ("math", "A train travels 120 km in 1.5 hours. What is its average speed in km/h? Explain briefly.", 48, "none"),
    ("catalan", "Explica en dues frases per què el cel és blau.", 64, "none"),
    ("needle", ("The secret passphrase is BLUE-HERON-7429. " * 400) + "What is the secret passphrase?", 24, "none"),
]

def request(url, model, prompt, max_tokens, effort, temperature=0.0, timeout=600):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if effort:
        payload["reasoning_effort"] = effort
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as f:
        d = json.loads(f.read())
    dt = time.time() - t0
    msg = (d.get("choices") or [{}])[0].get("message") or {}
    return {
        "text": msg.get("content") or "",
        "usage": d.get("usage", {}),
        "metrics": d.get("nemochonk_metrics", {}),
        "wall_s": dt,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8888")
    ap.add_argument("--model", default="NemoChonk-Nano")
    ap.add_argument("--out")
    ap.add_argument("--compare")
    ap.add_argument("--concurrency", default="1,2,4,8,16")
    ap.add_argument("--bench-tokens", type=int, default=128)
    ap.add_argument("--skip-bench", action="store_true")
    args = ap.parse_args()

    ref = None
    if args.compare:
        ref = json.load(open(args.compare))
    results = {"outputs": {}, "bench": {}}
    ok = True
    for name, prompt, mt, eff in PROMPTS:
        r = request(args.url, args.model, prompt, mt, eff)
        results["outputs"][name] = {"text": r["text"], "completion_tokens": r["usage"].get("completion_tokens")}
        status = ""
        if ref and name in ref.get("outputs", {}):
            same = ref["outputs"][name]["text"] == r["text"]
            status = " MATCH" if same else " DIFF"
            if not same:
                ok = False
                status += f"\n    ref: {ref['outputs'][name]['text']!r}\n    got: {r['text']!r}"
        print(f"[{name}] tokens={r['usage'].get('completion_tokens')} wall={r['wall_s']:.2f}s decode={r['metrics'].get('decode_tok_s',0):.1f} prefill={r['metrics'].get('prefill_tok_s',0):.0f}{status}")

    if not args.skip_bench:
        for C in [int(x) for x in args.concurrency.split(",")]:
            def one(i):
                return request(args.url, args.model, f"Write a short paragraph #{i+1} about the history of astronomy.", args.bench_tokens, "none")
            with concurrent.futures.ThreadPoolExecutor(max_workers=C) as ex:
                t0 = time.time()
                rs = list(ex.map(one, range(C)))
                wall = time.time() - t0
            tot = sum(x["usage"].get("completion_tokens", 0) for x in rs)
            per = [x["metrics"].get("decode_tok_s", 0) for x in rs]
            results["bench"][str(C)] = {"wall_s": wall, "agg_tok_s": tot / wall, "streams_tok_s": per}
            print(f"[bench C={C:2d}] wall={wall:.2f}s agg={tot/wall:.1f} tok/s streams={[round(x,1) for x in per]}")
    if args.out:
        json.dump(results, open(args.out, "w"), indent=2)
        print(f"wrote {args.out}")
    if ref is not None:
        print("PARITY:", "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
