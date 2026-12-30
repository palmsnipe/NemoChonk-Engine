"""Replay the synthetic Flash TP2 cold batches on an idle server, emitting JSONL."""
import argparse
import concurrent.futures
import hashlib
import json
import random
import statistics
import threading
import time
import urllib.request


def direct_format(reply):
    """Check the start of source-only answers without storing generated text."""
    msg = reply["choices"][0]["message"]
    details = reply["usage"].get("completion_tokens_details") or {}
    content = (msg.get("content") or "").strip()
    return {
        "source": content.startswith(("from ", "import ", "#", '"""', "'" * 3, "class ", "def ", "```")),
        "reason": bool(msg.get("reasoning") or msg.get("reasoning_content") or details.get("reasoning_tokens")),
    }


TASKS = (
    "merge timestamped event queues while deduplicating IDs",
    "parse a CSV file incrementally with quoted newlines and escaped quotes",
    "implement a capacity-limited LRU cache with optional expiration",
    "sort a directed graph in topological order and explain cycles",
    "implement radix tree prefix completion and removal",
    "find the shortest route on a weighted grid avoiding obstacles",
    "schedule jobs on a pool of workers with deadlines and backpressure",
    "combine sorted streams with lookahead and cancellation by source",
)
# Record counts measured with the checkpoint tokenizer. Keeping them fixed
# makes the workload independent of the installed tokenizer package.
COUNTS = {
    111010: 332, 111020: 331, 111021: 333, 111040: 332, 111041: 333, 111042: 332, 111043: 332,
    121010: 1315, 121020: 1317, 121021: 1316, 121040: 1317, 121041: 1316, 121042: 1315, 121043: 1315,
}


def ledger(seed, target, records=None):
    rng = random.Random(seed)
    prefix = f"{rng.getrandbits(64):016x} - Distribution centre audit. Read these independent records.\n"
    suffix = "\nReport only the six digits of the priority code on the single flagged line, without commentary."
    count = target // 15
    items = ["books", "coffee", "apples", "pine", "oats", "bolts"]
    lines = [
        f"{i} {rng.choice(items)}: {rng.randrange(100, 900)} cartons for depot {rng.randrange(11, 81)}.\n"
        for i in range(count * 2)
    ]
    key = str(rng.randrange(100000, 999999))
    lines[count // 3] = f"Flagged line. Priority code {key}.\n"
    size = COUNTS[seed] if records is None else records
    return prefix + "".join(lines[:size]) + suffix, key


def fixture(kind, width, trial, lane, extended=False):
    records = None
    if extended and kind == "boundary":
        seed, records = 1920198, 13333
    elif extended and kind.endswith("K"):
        k = int(kind[:-1])
        seed = 700000 + k * 1000 + width * 10 + lane + trial * 100000
        records = {4: 332, 16: 1316, 64: 5085, 128: 10053}[k]
    else:
        seed = {"warmup": 81000, "code": 101000, "4K": 111000, "16K": 121000}[kind]
        seed += trial * 1000 + width * 10 + lane
    expected = None
    if kind == "warmup":
        text = f"Warmup {lane}. Explain the water cycle in detail."
        temp, limit = 1.0, 48
    elif kind == "code":
        task = TASKS[(lane + 2 * trial + width) % len(TASKS)]
        text = (f"Job {seed}. Write a complete Python 3 module to {task}. "
                "Include type hints, docstrings and six unit tests. Return only Python source.")
        temp, limit = 0.7, 400
    else:
        target = (records + 5) * 15 if records else (4096 if kind == "4K" else 16384)
        text, expected = ledger(seed, target, records)
        temp, limit = 0.0, 24
    return dict(messages=[dict(role="user", content=text)], max_tokens=limit, seed=seed,
                stream=True, stream_options=dict(include_usage=True), temperature=temp,
                top_p=1.0, min_p=0.005, reasoning_effort="high" if kind == "warmup" else "none",
                enable_thinking=kind == "warmup"), expected


def request(base, model, barrier, item, *, allow_reasoning_only=False):
    body, expected = item
    signature = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    req = urllib.request.Request(base + "/v1/chat/completions",
                                 json.dumps(dict(body, model=model)).encode(),
                                 {"Content-Type": "application/json"})
    first, last, usage, finish = None, None, None, None
    text = []
    reason = False
    barrier.wait(timeout=10)
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=720) as response:
        for raw in response:
            now = time.perf_counter()
            if not raw.startswith(b"data:"):
                continue
            if raw[5:].strip() == b"[DONE]":
                break
            ev = json.loads(raw[5:])
            if ev.get("error"):
                raise RuntimeError(ev["error"])
            usage = ev.get("usage") or usage
            for choice in ev.get("choices", []):
                d = choice.get("delta") or {}
                reason |= bool(d.get("reasoning_content") or d.get("reasoning"))
                if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                    first = first or now
                    last = now
                text.append(d.get("content") or "")
                finish = choice.get("finish_reason") or finish
        else:
            raise RuntimeError("Truncated stream")
    end = time.perf_counter()
    if not first or not usage or finish not in ("stop", "length"):
        raise RuntimeError("Incomplete response")
    answer = "".join(text).strip()
    if expected is not None and answer != expected:
        raise ValueError(f"Retrieval mismatch for {signature}")
    has_output = bool(answer) or (allow_reasoning_only and reason)
    if body["max_tokens"] == 400 and (not has_output or usage["completion_tokens"] != 400):
        raise ValueError(f"Incomplete coding workload {signature}: {finish=}, "
                         f"tokens={usage['completion_tokens']}, visible={bool(answer)}")
    if body["max_tokens"] == 400 and end - last > 1:
        raise RuntimeError(f"Silent stream tail of {end - last:.3f}s for {signature}")
    reason |= bool((usage.get("completion_tokens_details") or {}).get("reasoning_tokens"))
    return dict(start=start, first=first, end=end, sha=signature, output=usage["completion_tokens"], reason=reason,
                output_digest=hashlib.sha256("".join(text).encode()).hexdigest()[:16],
                prompt=usage["prompt_tokens"], hits=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"))


def health(base):
    with urllib.request.urlopen(base + "/health", timeout=10) as response:
        return json.load(response)


def single_stream(base, model):
    """Measure draft acceptance separately for cold, warm and greedy runs."""
    for index, trial in enumerate((0, 1, 2, 3, 4, 5, 0, 1, 2, 6, 7, 8, 9)):
        body, expected = fixture("code", 1, trial, 0)
        if trial >= 6:
            body["temperature"] = 0
        before = health(base)
        if before["active_sessions"] or before["pending_requests"]:
            raise RuntimeError("Use an idle server")
        row = request(base, model, threading.Barrier(1), (body, expected))
        after = health(base)
        if after["generation_tokens_total"] - before["generation_tokens_total"] != row["output"]:
            raise RuntimeError("Unexpected concurrent generation")
        hits = after["cached_tokens_total"] - before["cached_tokens_total"]
        repeat = 6 <= index < 9
        if hits != (row["prompt"] if repeat else 0):
            raise RuntimeError("Unexpected cache state. Start with a fresh server.")
        yield dict(trial=trial, hit=hits, temperature=body["temperature"],
                   tps=(row["output"] - 1) / (row["end"] - row["first"]),
                   ms=1000 * (row["first"] - row["start"]), sha=row["output_digest"],
                   draft=after["mtp_drafted_total"] - before["mtp_drafted_total"],
                   accept=after["mtp_accepted_total"] - before["mtp_accepted_total"],
                   copy=after["copy_draft_accepted_total"] - before["copy_draft_accepted_total"])
        time.sleep(0.3)


def run(base, model, kind, width, trial, extended=False):
    before = health(base)
    if before["active_sessions"] or before["pending_requests"]:
        raise RuntimeError("Use an idle server")
    barrier = threading.Barrier(width)
    items = [fixture(kind, width, trial, i, extended) for i in range(width)]
    with concurrent.futures.ThreadPoolExecutor(width) as pool:
        rows = list(pool.map(lambda x: request(base, model, barrier, x), items))
    out = sum(r["output"] for r in rows)
    after = health(base)
    if after["generation_tokens_total"] - before["generation_tokens_total"] != out:
        raise RuntimeError("Generation count mismatch")
    if kind != "warmup" and any(r["hits"] != 0 for r in rows):
        raise RuntimeError("Cold batch requires zero cached tokens")
    firsts = [r["first"] for r in rows]
    batch = dict(prompts=[r["prompt"] for r in rows], kind=kind, width=width, trial=trial,
                sha=[r["sha"] for r in rows],
                median_ttft_ms=1000 * statistics.median(r["first"] - r["start"] for r in rows),
                first_spread_ms=1000 * (max(firsts) - min(firsts)),
                prefill=sum(r["prompt"] for r in rows) / (max(firsts) - min(r["start"] for r in rows)),
                decode=(out - width) / (max(r["end"] for r in rows) - min(firsts)))

    if kind == "code" and width > 1:
        ends = sorted(r["end"] - min(firsts) for r in rows)
        if after["cached_tokens_total"] != before["cached_tokens_total"]:
            raise RuntimeError("Unexpected prompt reuse or competing request")
        batch.update(last_end=ends[-1], finish_gap=ends[-1] - ends[0],
                     single_tail=ends[-1] - ends[-2],
                     drafts=after["mtp_drafted_total"] - before["mtp_drafted_total"],
                     accepted=after["mtp_accepted_total"] - before["mtp_accepted_total"],
                     copies=after["copy_draft_accepted_total"] - before["copy_draft_accepted_total"],
                     outputs=[r["output_digest"] for r in rows])
    return batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="HTTP root without /v1")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--multi", action="store_true",
                      help="Six cold coding trials each at two and four streams, alternating order")
    mode.add_argument("--single", action="store_true", help="Check single-stream sampled and greedy decode")
    mode.add_argument("--extended", action="store_true",
                      help="TP2 v0.3.0 cold 4K to 128K suite, archived 16K comparison and mirror boundary")
    args = parser.parse_args()
    base = args.base.rstrip("/")
    with urllib.request.urlopen(base + "/v1/models", timeout=10) as response:
        model = json.load(response)["data"][0]["id"]
    if args.single:
        for row in single_stream(base, model):
            print(json.dumps(row), flush=True)
        return
    if args.extended or args.multi:
        h = health(base)
        if (h["max_slots"], h["kv_capacity_tokens"], h["max_seq_len"]) != (4, 4194304, 1048576):
            raise RuntimeError("Expected the four-slot 4M sharded profile")
    if args.multi:
        for trial in range(6):
            for width in ((4, 2) if trial % 2 else (2, 4)):
                print(json.dumps(run(base, model, "code", width, trial)), flush=True)
                time.sleep(0.35)
        return
    if args.extended:
        plan = [("warmup", n, 0) for n in (1, 4)]
        plan += [(kind, n, 0) for kind in ("4K", "16K", "code", "64K", "128K") for n in (1, 2, 4)]
    else:
        plan = [("warmup", n, 0) for n in (1, 2, 4)]
        plan += [(kind, n, 0) for n in (1, 2, 4) for kind in ("code", "4K", "16K")]
    plan += [("code", n, j) for j, order in enumerate(((2, 4, 1), (4, 1, 2)), 1) for n in order]
    for item in plan:
        print(json.dumps(run(base, model, *item, extended=args.extended)), flush=True)
        time.sleep(0.35 if args.extended else 0.2)
    if args.extended:
        row = run(base, model, "16K", 4, 0)
        row["kind"] = "16K-reference"
        print(json.dumps(row), flush=True)
        boundary = run(base, model, "boundary", 1, 0, extended=True)
        if boundary["prompts"][0] <= 152320:
            raise RuntimeError("Expected a prompt beyond the 96 MiB mirror")
        print(json.dumps(boundary), flush=True)


if __name__ == "__main__":
    main()
