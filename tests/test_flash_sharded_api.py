"""Live integrity test for an idle, sharded Flash pair. Uses only synthetic prompts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from random import Random
from time import monotonic
import urllib.request


def request(url, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("endpoint", help="HTTP base URL without /v1")
    parser.add_argument("pages", type=int, choices=[12288, 16384])
    parser.add_argument("--records", type=int, default=1800)
    args = parser.parse_args()
    base = args.endpoint.rstrip("/")
    health = request(base + "/health")
    assert health["max_slots"] == 4 and health["max_seq_len"] == 1048576
    assert health["active_sessions"] == health["pending_requests"] == 0
    assert health["kv_capacity_tokens"] == 256 * args.pages
    model = request(base + "/v1/models")["data"][0]["id"]

    def run(i):
        rng = Random(23117 + i)
        code = str(rng.randint(100000, 999999))
        lines = [f"Depot {i} inventory. Find the single FLAGGED record."]
        for j in range(args.records):
            lines.append(f"Row {j} has {rng.randrange(1000)} crates for depot {rng.randrange(50)}.")
            if j == args.records * (i+1) // 5:
                lines.append(f"FLAGGED record. Your priority code is {code}.")
        lines.append("Return the six digits of the priority code only.")
        body = dict(model=model, temperature=0, max_tokens=24, enable_thinking=False,
                    reasoning_effort="none", messages=[dict(role="user", content="\n".join(lines))])
        result = request(base + "/v1/chat/completions", body)
        answer = result["choices"][0]["message"]["content"].strip()
        assert answer == code, (i, code, answer)
        return result["usage"]["prompt_tokens"]

    start = monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        counts = list(pool.map(run, range(4)))
    print("PASS independent histories", counts, "elapsed seconds", round(monotonic() - start, 2))


if __name__ == "__main__":
    main()
