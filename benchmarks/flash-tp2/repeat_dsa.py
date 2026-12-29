"""Repeat the longest greedy and sampled trials immediately after the first pair."""

import argparse
import json
import time
from pathlib import Path

import dsa_bench as bench


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    path = args.directory
    r = list(map(json.loads, (path / "long.jsonl").read_text().splitlines()))
    if len(r) not in (15, 18) or [(b["k"], b["phase"]) for b in r[-2:]] != [
        (356, "greedy"),
        (356, "sampled"),
    ]:
        raise RuntimeError("Run the full suite first")
    model = "NemoChonk-Flash-422B-A24B-Preview"
    with (path / "confirm.jsonl").open("x") as f:
        for idx in [0, 1, 1, 0]:
            old = r[-2 + idx]
            result = bench.cohort(args.base.rstrip("/"), model, 356, 1, old["phase"])
            if (
                result["rows"][0]["sha"] != old["rows"][0]["sha"]
                or result["reuse"] < 0.999
            ):
                raise RuntimeError("Mismatched prompt or cache state")
            print(json.dumps(result), file=f, flush=True)
            print(old["phase"], result["step_ms"], result["engine_rate"], flush=True)
            time.sleep(0.35)
    print("REPEATED")


if __name__ == "__main__":
    main()
