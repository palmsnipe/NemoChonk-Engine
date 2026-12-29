"""Regression against an isolated NemoChonk paged-KV daemon with the direct-answer cache fix.
This script submits synthetic inputs only. It does not read any chat, tools or model files.
"""
import argparse
import concurrent.futures as futures
import json
import random
import socket
import threading

def infer(path, ids, hint=0, limit=1):
    body = dict(prompt_ids=ids, temperature=0.0, seed=2304, max_tokens=limit, stop_ids=[])
    if hint == 3:
        body["think_ids"] = [34, 35]
    if hint:
        body["cache_before_suffix"] = hint
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(90)
        client.connect(path)
        client.sendall((json.dumps(body) + "\n").encode())
        tokens = []
        with client.makefile("rb") as stream:
            for row in stream:
                item = json.loads(row)
                if "token" in item:
                    tokens.append(item["token"])
                if item.get("done"):
                    assert 1 <= len(tokens) == item["generated_tokens"] <= limit, item
                    # A real end-of-sequence is legal even with no additional stop IDs.
                    assert len(tokens) == limit or tokens[-1] == 2, (tokens, item)
                    assert item["prompt_tokens"] == len(ids), item
                    return item
    raise RuntimeError("Engine closed without final usage")

def test(path, mtp):
    rng = random.SystemRandom()
    # A new session tag avoids matching an earlier test in a warm cache.
    def fresh(size):
        return [1] + [rng.randrange(1200, 99000) for _ in range(size-1)]
    marker = [34, 35]
    passed = []
    verified_mtp = 0
    def check(cache, ids, hint=0, limit=1):
        stats = infer(path, ids, hint, limit)
        assert stats["cached_tokens"] == cache, (len(ids), cache, stats)
        return stats

    # Do not infer from IDs. An unmarked prompt must still miss on the changed suffix.
    for hint in (0, 1, 3, -2):
        base = fresh(91)
        check(0, base+marker, hint)
        check(0, base+[9, 4521, 1124]+marker, 2)
    passed.append("no hint or unsupported hint")
    # Flash TP2 also accepts a blank line between the control IDs.
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(10)
        client.connect(path)
        client.sendall(b'{"health":true}\n')
        health = json.loads(client.makefile("rb").readline())
    if health.get("direct_suffix_max", 2) >= 3:
        blank = [34, 1010, 35]
        for size in (3, 254, 255, 256, 257, 4095, 4096, 4097):
            base = fresh(size)
            check(0, base+blank, 3, 7)
            check(size+3, base+blank, 3)
            check(size, base+[9, 2005, 10, 7522, 2, 7, 5008, 8]+blank, 3, 24)
        passed.append("blank THINK: 8 prefix lengths, exact repeats and continuations")
    for size in (3, 63, 255, 256, 257, 511, 512, 1023, 1024, 1025, 2051, 4095, 4096, 4097):
        base = fresh(size)
        check(0, base+marker, 2, 7)
        check(size+2, base+marker, 2)
        follow = base+[9, 2005, 10, 7522, 2, 7, 5008, 8]
        stats = check(size, follow+marker, 2, 24)
        # First-token EOS ends the request before any speculative cycle.
        if mtp and stats["generated_tokens"] > 1:
            assert stats["mtp_drafted"] > 0, stats
            verified_mtp += 1
        check(len(follow), follow+[3141]+marker, 2)
        # An earlier divergence cannot match either the old state or the suffix.
        changed = base.copy()
        changed[1] += 1
        check(0, changed+marker, 2)
    passed.append("14 prefix lengths, exact repeats, 2 continuations, changed history")

    # An earlier user-turn boundary must not displace the stable assistant prefix.
    base = fresh(302) + [3] + fresh(813)[1:] + [4]
    check(0, base + marker, 2)
    check(len(base), base + [4100, 2, 3, 4200, 4] + marker, 2)
    passed.append("stable prefix past the user turn boundary")
    # Ordinary and Off prompts are allowed to share only the identical part.
    base = fresh(133)
    check(0, base)
    check(len(base), base+marker, 2)
    longer = base+[5432, 7654, 9876]
    check(len(base), longer+marker, 2)
    check(len(longer), longer+[4252])
    passed.append("native to direct and direct to native")
    base = fresh(120)
    check(0, base, limit=12)
    check(len(base), base)
    check(len(base), base+[8111, 9222], limit=4)
    passed.append("ordinary request control")
    # Two simultaneous short, disjoint histories should both remain reusable.
    starts = [fresh(64), fresh(97)]
    for rnd in range(3):
        gate = threading.Barrier(2)
        def task(i):
            gate.wait(timeout=15)
            prefix = starts[i] + [3543+i] * (8*rnd)
            expected = len(prefix)-8 if rnd else 0
            return check(expected, prefix+marker, 2, 9)
        with futures.ThreadPoolExecutor(2) as pool:
            list(pool.map(task, range(2)))
    passed.append("two concurrent three-turn sessions")
    if mtp:
        assert verified_mtp > 0
        print("MTP checks",verified_mtp)
    print("PASS", *passed, sep="\n  ")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--expect-mtp", action="store_true")
    args = parser.parse_args()
    test(args.socket, args.expect_mtp)
