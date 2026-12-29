"""Cold retrieval followed by cached coding with synchronized request launch."""

import argparse
import hashlib
import json
import statistics
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import replay


def digest(data):
    return hashlib.sha256(data).hexdigest()


def cohort(base, model, k, width, phase, *, allow_cached_retrieval=False):
    gate = threading.Barrier(width)

    def worker(lane):
        seed = 6030000 + 100 * k + 10 * width + lane
        n = {4: 332, 64: 5085, 128: 10053, 356: 27580}[k]
        text, expected = replay.ledger(seed, (n + 5) * 15, n)
        history = [{"role": "user", "content": text}]
        if phase == "retrieve":
            body = {
                "messages": history,
                "max_tokens": 24,
                "seed": seed,
                "temperature": 0.0,
                "top_p": 1.0,
                "min_p": 0.005,
                "reasoning_effort": "none",
                "enable_thinking": False,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            row = replay.request(base, model, gate, (body, expected))
            if row["hits"] != 0 and not allow_cached_retrieval:
                raise RuntimeError("Expected cold retrieval")
            return row
        task = replay.TASKS[(lane + 2 * width) % len(replay.TASKS)]
        prompt = (
            "Now write a complete Python 3 module to "
            + task
            + ". Include type hints, docstrings and six unit tests. Return only Python source."
        )
        history.extend(
            [
                {"role": "assistant", "content": expected},
                {"role": "user", "content": prompt},
            ]
        )
        body = {
            "model": model,
            "messages": history,
            "temperature": 0.0 if phase == "greedy" else 0.7,
            "seed": 42 + lane,
            "max_tokens": 220,
            "reasoning_effort": "none",
            "enable_thinking": False,
            "stream": False,
            "top_p": 1.0,
            "min_p": 0.005,
        }
        data = json.dumps(body, sort_keys=True).encode()
        req = urllib.request.Request(
            base + "/v1/chat/completions", data, {"Content-Type": "application/json"}
        )
        gate.wait(timeout=20)
        start = time.monotonic()
        with urllib.request.urlopen(req, timeout=1200) as f:
            reply = json.load(f)
        elapsed = time.monotonic() - start
        m = reply["nemochonk_metrics"]
        u = reply["usage"]
        answer = reply["choices"][0]["message"]["content"] or ""
        if not answer.strip() or u["completion_tokens"] != 220 or not m["mtp_cycles"]:
            raise RuntimeError(f"Invalid output {lane} {u} {len(answer)}")
        return {
            **replay.direct_format(reply),
            "sha": digest(data),
            "output_digest": digest(answer.encode())[:16],
            "prompt": u["prompt_tokens"],
            "hits": m["cached_tokens"],
            "output": u["completion_tokens"],
            "tps": m["decode_tok_s"],
            "cycles": m["mtp_cycles"],
            "decode_ms": m["decode_ms"],
            "prefill_ms": m["prefill_ms"],
            "accepted": m["mtp_accepted"],
            "drafted": m["mtp_drafted"],
            "wall_s": elapsed,
        }

    h = replay.health(base)
    if (
        h["active_sessions"],
        h["pending_requests"],
        h["max_slots"],
        h["max_seq_len"],
        h["kv_capacity_tokens"],
    ) != (0, 0, 4, 1048576, 4194304):
        raise RuntimeError(
            "Require idle Flash TP2 with 4 slots, 1M ceiling and 4M pool"
        )
    with ThreadPoolExecutor(width) as pool:
        rows = list(pool.map(worker, range(width)))
    generated = (
        replay.health(base)["generation_tokens_total"] - h["generation_tokens_total"]
    )
    if generated != sum(r["output"] for r in rows):
        raise RuntimeError("Competing traffic")
    result = {"k": k, "width": width, "phase": phase, "rows": rows}
    if phase == "retrieve":
        firsts = [r["first"] for r in rows]
        result.update(
            spread=max(firsts) - min(firsts),
            median_ttft=statistics.median(r["first"] - r["start"] for r in rows),
            prefill=sum(r["prompt"] for r in rows)
            / (max(firsts) - min(r["start"] for r in rows)),
        )
    else:
        if any(r["hits"] < 0.98 * r["prompt"] for r in rows):
            raise RuntimeError("Cold follow-up would skew the decode comparison")
        result.update(
            step_ms=sum(r["decode_ms"] for r in rows) / sum(r["cycles"] for r in rows),
            engine_rate=1000
            * sum(r["output"] for r in rows)
            / sum(r["decode_ms"] for r in rows),
            wall_rate=220 * width / max(r["wall_s"] for r in rows),
            reuse=sum(r["hits"] for r in rows) / sum(r["prompt"] for r in rows),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--skip-short", action="store_true", help="Skip 4K after short_dsa.py"
    )
    args = parser.parse_args()
    base = args.base.rstrip("/")
    with urllib.request.urlopen(base + "/v1/models", timeout=5) as f:
        model = json.load(f)["data"][0]["id"]
    if model != "NemoChonk-Flash-422B-A24B-Preview":
        raise RuntimeError("Wrong model")
    cases = [
        (k, w, p)
        for k, w in [(4, 1), (64, 1), (128, 1), (128, 2), (128, 4), (356, 1)]
        if k != 4 or not args.skip_short
        for p in ("retrieve", "greedy", "sampled")
    ]
    with args.output.open("x") as out:
        for k, w, p in cases:
            print(time.ctime(), k, w, p, flush=True)
            r = cohort(base, model, k, w, p)
            print(json.dumps(r), file=out, flush=True)
            print(
                {a: round(b, 4) for a, b in r.items() if isinstance(b, float)},
                flush=True,
            )
            time.sleep(0.4)


if __name__ == "__main__":
    main()
