"""Replay the 4K sampled result repeatedly, with a greedy control."""

import argparse
import json
import time
from pathlib import Path

import dsa_bench


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--warm",
        action="store_true",
        help="Allow the untimed retrieval primer to hit cache on repeat runs",
    )
    args = parser.parse_args()
    base = args.base.rstrip("/")
    model = "NemoChonk-Flash-422B-A24B-Preview"
    with args.out.open("x") as out:

        def run(phase, group, index):
            row = dsa_bench.cohort(base, model, 4, 1, phase)
            row.update(group=group, index=index)
            print(json.dumps(row), file=out, flush=True)
            r = row["rows"][0]
            print(
                group,
                index,
                phase,
                r["prompt"],
                r["hits"],
                round(row.get("wall_rate", 0), 2),
                round(row.get("step_ms", 0), 2),
                r.get("cycles"),
                flush=True,
            )
            time.sleep(0.2)

        dsa_bench.cohort(
            base, model, 4, 1, "retrieve", allow_cached_retrieval=args.warm
        )
        # Prime the identical follow-up before timing the warm sampled runs.
        run("greedy", "prime", 0)
        for i in range(12):
            run("sampled", "repeat", i)
        for i in range(4):
            run("greedy", "control", i)


if __name__ == "__main__":
    main()
