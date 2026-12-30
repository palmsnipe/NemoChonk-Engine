"""Replay the four-slot Flash TP2 comparison or verify the recorded request hashes offline."""
import argparse
import concurrent.futures
import csv
import hashlib
import json
from pathlib import Path
import statistics
import threading
import time

import replay

MODEL = "NemoChonk-Flash-422B-A24B-Preview"
RECORDS = {
    112010: 332, 112020: 332, 112021: 332, 112040: 333, 112041: 332, 112042: 332, 112043: 332,
    113010: 332, 113020: 333, 113021: 332, 113040: 332, 113041: 330, 113042: 332, 113043: 333,
    122010: 1316, 122020: 1315, 122021: 1315, 122040: 1314, 122041: 1315, 122042: 1317, 122043: 1315,
    123010: 1318, 123020: 1316, 123021: 1316, 123040: 1316, 123041: 1316, 123042: 1315, 123043: 1317,
}


def direct(text, seed, limit, temp=0, expected=None):
    return dict(messages=[dict(role="user", content=text)], temperature=temp, seed=seed,
                max_tokens=limit, stream=True, stream_options=dict(include_usage=True),
                top_p=1.0, min_p=0.005, reasoning_effort="none", enable_thinking=False), expected


def short(kind, width, trial, lane):
    if kind == "prose":
        body, _ = replay.fixture("warmup", width, trial, lane)
        prefix = f"Request ID: decode-{lane + 1}\n" if width > 1 else ""
        body["messages"][0]["content"] = (
            prefix + "Write a detailed step-by-step explanation of how a hash map works, "
            "including collision handling, resizing, and time complexity. Be thorough."
        )
        body.update(max_tokens=400, seed=body["seed"] + 10000)
        return body, None
    if trial and kind in ("4K", "16K"):
        seed = (111000 if kind == "4K" else 121000) + trial * 1000 + width * 10 + lane
        text, answer = replay.ledger(seed, 4096 if kind == "4K" else 16384, RECORDS[seed])
        return direct(text, seed, 24, 0., expected=answer)
    return replay.fixture(kind, width, trial, lane)


def mixed(trial, lane):
    seed = 26000 + trial * 10 + lane
    if lane % 2:
        task = replay.TASKS[trial + lane]
        return direct(f"Job {seed}. Write a complete Python module to {task}. "
                      "Include docstrings and six unit tests. Return only source code.", seed, 230, 0.7)
    text = "\n".join(f"record_{seed}_{i:02d} = {(i+10)*seed % 2027}" for i in range(12))
    return direct("Copy the exact 12 lines below. No code fence, no comments. "
                  "Start with record_ and end after the last line.\n" + text, seed, 230, expected=text)


def plan(section):
    if section != "long":
        for width in (1, 2, 4):
            yield "warmup", 0, [short("warmup", width, 0, lane) for lane in range(width)]
        order = ("prose", "code", "4K", "16K")
        for trial, widths in enumerate(((1, 2, 4), (2, 4, 1), (4, 1, 2))):
            for width in widths:
                for kind in (order[::-1] if trial == 1 else order):
                    yield kind, trial, [short(kind, width, trial, lane) for lane in range(width)]
        for trial in range(3):
            yield "copy", trial, [mixed(trial, lane) for lane in range(4)]
    if section == "short":
        return
    cold, follow = [], []
    for lane in range(4):
        seed = 2718120 + lane
        text, key = replay.ledger(seed, 10058 * 15, 10053)
        cold.append(direct(text, seed, 24, expected=key))
        body, _ = direct(text, 42 + lane, 220, 0.)
        body["messages"].extend([
            dict(role="assistant", content=key),
            dict(role="user", content=f"Now write a complete Python 3 module to {replay.TASKS[lane]}. "
                 "Include type hints, docstrings and six unit tests. Return only Python source."),
        ])
        follow.append((body, None))
    yield "128K", 0, cold
    yield "greedy128", 0, follow
    for trial in range(3):
        yield "cached128", trial, [(dict(body, temperature=0.7), None) for body, _ in follow]


def verify():
    hashes = {}
    for kind, trial, items in plan("all"):
        if kind != "warmup":
            for lane, (body, _) in enumerate(items):
                data = json.dumps(body, sort_keys=True).encode()
                hashes[kind, len(items), trial, lane] = hashlib.sha256(data).hexdigest()
    with Path(__file__).with_name("upstream-64").joinpath("requests.csv").open() as f:
        seen = set()
        for row in csv.DictReader(f):
            key = row["kind"], int(row["width"]), int(row["trial"]), int(row["lane"])
            if hashes[key] != row["sha256_request"]:
                raise ValueError(f"Request changed for {key}")
            seen.add(key)
    if seen != hashes.keys():
        raise ValueError(f"Missing measurements for {hashes.keys() - seen}")
    print(f"Verified {len(seen)} request positions across profiles")


def batch(base, kind, trial, items):
    h = replay.health(base)
    if (h["max_slots"], h["max_seq_len"]) != (4, 1048576) or h["kv_capacity_tokens"] not in (1638400, 4194304):
        raise RuntimeError("Unexpected server geometry")
    if h["active_sessions"] or h["pending_requests"]:
        raise RuntimeError("Use an idle server")
    n = len(items)
    gate = threading.Barrier(n)

    def send(item):
        return replay.request(base, MODEL, gate, item, allow_reasoning_only=kind == "prose")

    with concurrent.futures.ThreadPoolExecutor(n) as pool:
        rows = list(pool.map(send, items))
    total = sum(r["output"] for r in rows)
    if replay.health(base)["generation_tokens_total"] - h["generation_tokens_total"] != total:
        raise RuntimeError("Concurrent traffic detected")
    if kind in ("4K", "16K", "128K") and any(r["hits"] != 0 for r in rows):
        raise RuntimeError("Cache hit in cold retrieval")
    first = max(r["first"] for r in rows) - min(r["start"] for r in rows)
    decode = max(r["end"] for r in rows) - min(r["first"] for r in rows)
    return dict(kind=kind, width=n, trial=trial, rows=rows, first_window=first, decode_window=decode,
                ttft=statistics.median(r["first"] - r["start"] for r in rows), decode=(total-n)/decode,
                prefill=sum(r["prompt"] - r["hits"] for r in rows) / first)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--base", help="Isolated server URL without /v1")
    parser.add_argument("--section", choices=("short", "long", "all"), default="short")
    args = parser.parse_args()
    if args.verify:
        verify()
    else:
        for name, index, requests in plan(args.section):
            print(json.dumps(batch(args.base.rstrip("/"), name, index, requests)), flush=True)
            time.sleep(0.4 if name in ("copy", "128K", "greedy128", "cached128") else 0.25)
