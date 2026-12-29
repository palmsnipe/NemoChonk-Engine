"""Compare paired long.jsonl and confirm.jsonl files in stable/ and wide/."""

import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path


def data(d):
    return [
        json.loads(x)
        for name in ("long", "confirm")
        if (p := Path(d, name + ".jsonl")).exists()
        for x in p.read_text().splitlines()
    ]


def main():
    s = data("stable")
    w = data("wide")
    if len(s) != 22 or len(w) != 22:
        raise ValueError("Need both complete suites with confirmation runs")
    results = defaultdict(list)
    samples = []
    for a, b in zip(s, w):
        if (
            (a["k"], a["width"], a["phase"]) != (b["k"], b["width"], b["phase"])
            or len(a["rows"]) != a["width"]
            or len(b["rows"]) != b["width"]
        ):
            raise ValueError("Unpaired batches")
        common = {"size": a["k"], "streams": a["width"], "phase": a["phase"]}
        key = tuple(common.values())
        trial = len(results[key])
        results[key].append((a, b))
        for i, (x, y) in enumerate(zip(a["rows"], b["rows"])):
            if (x["sha"], x["prompt"], x["hits"], x["output"]) != (
                y["sha"],
                y["prompt"],
                y["hits"],
                y["output"],
            ):
                raise ValueError(f"Unmatched requests at {key} trial {trial} lane {i}")
            h = dict(
                **common,
                trial=trial,
                lane=i,
                sha256=x["sha"],
                prompt=x["prompt"],
                cached=x["hits"],
                output=x["output"],
            )
            if a["phase"] == "retrieve" and x["output_digest"] != y["output_digest"]:
                raise ValueError("Retrieval answers differ")
            for k, r in [("stable", x), ("wide", y)]:
                for f in [
                    "output_digest",
                    "decode_ms",
                    "cycles",
                    "accepted",
                    "drafted",
                    "prefill_ms",
                    "wall_s",
                ]:
                    h[k + "_" + f] = r.get(f, "")
            samples.append(h)

    def save(n, av):
        if not av:
            return
        with open("summary/" + n + ".csv", "w") as f:
            wr = csv.DictWriter(f, fieldnames=list(av[0]), lineterminator="\n")
            wr.writeheader()
            wr.writerows(av)

    table = []
    cold = []
    for (k, n, phase), trials in results.items():
        z = {"size": k, "streams": n, "phase": phase, "trials": len(trials)}
        for name, part in zip(["stable", "wide"], zip(*trials)):
            if phase == "retrieve":
                for key in ["median_ttft", "spread", "prefill"]:
                    z[name + "_" + key] = round(part[0][key], 4)
            else:
                rr = [r for a in part for r in a["rows"]]
                z[name + "_engine_per_stream"] = round(
                    sum(r["output"] for r in rr)
                    * 1000
                    / sum(r["decode_ms"] for r in rr),
                    3,
                )
                z[name + "_group_wall"] = round(
                    st.harmonic_mean(a["wall_rate"] for a in part), 3
                )
                z[name + "_step_ms"] = round(
                    sum(r["decode_ms"] for r in rr) / sum(r["cycles"] for r in rr), 3
                )
                z[name + "_accept_pct"] = round(
                    100
                    * sum(r["accepted"] for r in rr)
                    / sum(r["drafted"] for r in rr),
                    3,
                )
        if phase == "retrieve":
            cold.append(z)
        else:
            for met in ["group_wall", "engine_per_stream", "step_ms"]:
                z[met + "_pct"] = round(
                    100 * (z["wide_" + met] / z["stable_" + met] - 1), 2
                )
            table.append(z)
    Path("summary").mkdir(exist_ok=True)
    save("decode", table)
    save("retrieval", cold)
    save("samples", samples)
    print("checked", len(samples), "requests in", len(w), "batches")
    for z in table:
        print(
            *(
                z[x]
                for x in [
                    "size",
                    "streams",
                    "phase",
                    "trials",
                    "stable_engine_per_stream",
                    "wide_engine_per_stream",
                    "engine_per_stream_pct",
                    "stable_group_wall",
                    "wide_group_wall",
                    "group_wall_pct",
                    "step_ms_pct",
                ]
            )
        )


if __name__ == "__main__":
    main()
