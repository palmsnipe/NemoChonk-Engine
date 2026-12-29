"""Paired JSON and SSE checks of direct answers on an idle Flash TP2 server."""

import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import replay


OPTIONS = (
    {"reasoning_effort": "none", "enable_thinking": False},
    {"reasoning_effort": "none"},
    {"chat_template_kwargs": {"enable_thinking": False}},
    {"thinking": {"type": "disabled"}},
    {"enable_thinking": False},
    {"reasoning": {"effort": "none"}},
    {"chat_template_kwargs": {"thinking_mode": "off"}},
    {"thinking": False},
)


def read_stream(response, start):
    parts = []
    reasoning = False
    first = usage = None
    for line in response:
        if not line.startswith(b"data: "):
            continue
        if line.strip() == b"data: [DONE]":
            break
        event = json.loads(line[5:])
        if "error" in event:
            raise RuntimeError(event["error"])
        usage = event.get("usage") or usage
        for choice in event.get("choices", []):
            delta = choice.get("delta", {})
            reasoning |= bool(delta.get("reasoning") or delta.get("reasoning_content"))
            if delta.get("content"):
                if first is None:
                    first = time.monotonic() - start
                parts.append(delta["content"])
    else:
        raise RuntimeError("SSE response missing DONE")
    if first is None or not usage:
        raise RuntimeError("Missing content or final usage")
    message = {"content": "".join(parts), "reasoning": reasoning}
    return {"choices": [{"message": message}], "usage": usage}, first


def run(base, i, history, stream):
    body = dict(
        model="NemoChonk-Flash-422B-A24B-Preview",
        messages=history,
        temperature=0 if i == 9 else 0.7,
        seed=42,
        max_tokens=80,
        top_p=1.0,
        min_p=0.005,
        stream=stream,
        **OPTIONS[i % len(OPTIONS)],
    )
    if stream:
        body["stream_options"] = {"include_usage": True}
    h = replay.health(base)
    if h["active_sessions"] or h["pending_requests"]:
        raise RuntimeError("Server busy")
    data = json.dumps(body, sort_keys=True).encode()
    request = urllib.request.Request(
        base + "/v1/chat/completions", data, {"Content-Type": "application/json"}
    )
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=120) as response:
        reply, first = read_stream(response, start) if stream else (json.load(response), None)
    elapsed = time.monotonic() - start
    usage = reply["usage"]
    return dict(
        i=i,
        stream=stream,
        sha=hashlib.sha256(data).hexdigest(),
        **replay.direct_format(reply),
        wall=elapsed,
        ttft=first,
        cached=usage["prompt_tokens_details"]["cached_tokens"],
        prompt=usage["prompt_tokens"],
        n=usage["completion_tokens"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    base = args.base.rstrip("/")
    text, answer = replay.ledger(6030410, 5055, 332)
    with args.out.open("x") as out:
        for i in range(10):
            history = []
            if i >= 8:
                history.extend([dict(role="user", content=text), dict(role="assistant", content=answer)])
            else:
                if i % 2:
                    history.append(dict(role="system", content="You are a coding assistant. Work on the user's task."))
                if i >= 4:
                    history.extend([dict(role="user", content="Return one word, ready."), dict(role="assistant", content="Ready")])
            task = replay.TASKS[i if i < 8 else 2]
            history.append(dict(
                role="user",
                content=f"Now write a complete Python 3 module to {task}. Include type hints, docstrings and six unit tests. Return only Python source.",
            ))
            for stream in (False, True):
                row = run(base, i, history, stream)
                print(json.dumps(row), file=out, flush=True)
                print(i, stream, row["source"], row["reason"], row["prompt"], row["cached"], flush=True)
                time.sleep(0.15)


if __name__ == "__main__":
    main()
