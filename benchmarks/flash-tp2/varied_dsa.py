"""Single-session comparison with eight independently primed 4K coding tasks."""

import argparse
import hashlib
import json
import threading
import time
import urllib.request
from pathlib import Path

import replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    base = args.base.rstrip("/")
    model = "NemoChonk-Flash-422B-A24B-Preview"
    with args.out.open("x") as out:
        for i, task in enumerate(replay.TASKS):
            h = replay.health(base)
            if h["active_sessions"] or h["pending_requests"]:
                raise RuntimeError("Server busy")
            ledger, code = replay.ledger(930170 + i, 5055, 332)
            history = [{"role": "user", "content": ledger}]
            body = {
                "messages": history,
                "temperature": 0.0,
                "reasoning_effort": "none",
                "enable_thinking": False,
                "max_tokens": 24,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            cold = replay.request(base, model, threading.Barrier(1), (body, code))
            if cold["hits"]:
                raise RuntimeError("Use an idle server with fresh prompts")
            history.extend(
                [
                    {"role": "assistant", "content": code},
                    {
                        "role": "user",
                        "content": f"Now write a complete Python 3 module to {task}. Include type hints, docstrings and six unit tests. Return only Python source.",
                    },
                ]
            )
            body.update(
                model=model,
                max_tokens=220,
                stream=False,
                seed=42 + i,
                temperature=0.7,
                top_p=1.0,
                min_p=0.005,
            )
            del body["stream_options"]
            data = json.dumps(body, sort_keys=True).encode()
            req = urllib.request.Request(
                base + "/v1/chat/completions",
                data,
                {"Content-Type": "application/json"},
            )
            start = time.monotonic()
            with urllib.request.urlopen(req, timeout=120) as response:
                reply = json.load(response)
            elapsed = time.monotonic() - start
            m = reply["nemochonk_metrics"]
            u = reply["usage"]
            n = u["completion_tokens"]
            answer = reply["choices"][0]["message"]["content"] or ""
            if (
                not answer.strip()
                or m["cached_tokens"] < 0.98 * u["prompt_tokens"]
                or n + cold["output"]
                != replay.health(base)["generation_tokens_total"]
                - h["generation_tokens_total"]
            ):
                raise RuntimeError(
                    "Missing reply, unexpected cache state or unrelated traffic"
                )
            row = {
                **replay.direct_format(reply),
                "task": i,
                "sha": hashlib.sha256(data).hexdigest(),
                "prompt": u["prompt_tokens"],
                "cached": m["cached_tokens"],
                "tokens": n,
                "finish": reply["choices"][0]["finish_reason"],
                "wall_s": elapsed,
                "cycles": m["mtp_cycles"],
                "decode_ms": m["decode_ms"],
                "drafted": m["mtp_drafted"],
                "accepted": m["mtp_accepted"],
            }
            print(json.dumps(row), file=out, flush=True)
            print(i, n, round(n / elapsed, 2), row["finish"], flush=True)


if __name__ == "__main__":
    main()
