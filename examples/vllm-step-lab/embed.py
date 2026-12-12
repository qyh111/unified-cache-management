"""Verify lesson captures, summarize Ascend Hardware events, then embed the data."""

import gzip
import json
from collections import Counter
from math import isclose
from pathlib import Path

base = Path(__file__).resolve().parent
records = {}
for mode in ("sync", "async", "graph"):
    run = json.loads((base / f"{mode}.json").read_text())
    assert run["mode"] == mode and run["async_scheduling"] == (mode == "async")
    assert run["runner"] == "NPUModelRunner" and run["block_size"] == 128
    steps = [s for s in run["steps"] if s["plan"]]
    assert [len(s["ids"]) for s in steps] == [5, 15, 2, 2, 1]
    request_ids = list(steps[1]["reqs"])
    results = dict(zip(request_ids, run["results"]))
    generated = {rid: [] for rid in request_ids}
    for s in steps:
        assert s["starts"][0] == 0 and s["starts"][-1] == len(s["ids"])
        assert s["indices"] == [end - 1 for end in s["starts"][1:]]
        assert s["hidden"] == [s["padded"], 1024]
        assert s["logits"] == [len(s["reqs"]), 151936]
        assert s["sampled"] == [top[0] for top in s["top"]]
        for i, rid in enumerate(s["reqs"]):
            lo, hi = s["starts"][i : i + 2]
            assert hi - lo == s["plan"][rid]
            tokens = results[rid]["inputs"] + generated[rid]
            pos = list(range(len(tokens) - (hi - lo), len(tokens)))
            assert s["positions"][lo:hi] == pos
            assert s["ids"][lo:hi] == tokens[pos[0] :]
            assert s["slots"][lo:hi] == [s["blocks"][i] * 128 + p for p in pos]
            generated[rid].append(s["sampled"][i])
    assert all(generated[rid] == results[rid]["outputs"] for rid in results)
    if mode != "sync":
        assert run["results"] == records["sync"]["results"]
    print(mode, len(steps), [s["mode"] for s in steps], list(generated.values()))
    records[mode] = run

for mode in [
    "batch",
    "attention",
    "quant",
    "profile",
    "mtp",
    "reference",
    "mtp_story",
    "reference_story",
    "tp2",
]:
    records[mode] = json.loads((base / f"{mode}.json").read_text())

batch = records["batch"]
ids = sorted(batch["steps"][0]["before"])
# Layer instrumentation runs one extra request after the three-request experiment.
batch["steps"] = [s for s in batch["steps"] if set(ids).intersection(s["plan"])]
assert [s["plan"].get(ids[1]) for s in batch["steps"][:3]] == [123, 127, 35]
assert all(sum(s["plan"].values()) <= batch["budget"] for s in batch["steps"])
for rid, result in zip(ids, batch["results"]):
    assert [t for s in batch["steps"] for t in s["emitted"].get(rid, [])] == result[
        "outputs"
    ]
assert len(records["attention"]["weights"]) == 16
for head in records["attention"]["weights"]:
    for i, row in enumerate(head):
        assert isclose(sum(row), 1, abs_tol=1e-5)
        assert all(w == 0 for w in row[i + 1 :])
assert records["attention"]["tokens"] == records["sync"]["results"][0]["inputs"]
assert records["quant"]["weight"] == [4096, 1024]

for suffix in ["", "_story"]:
    mtp, ref = records["mtp" + suffix], records["reference" + suffix]
    assert ref["results"][0]["ids"] == mtp["results"][0]["ids"]
    assert len(mtp["results"][0]["outputs"]) == len(ref["results"][0]["outputs"]) == 32
    print(
        "MTP",
        suffix,
        len(mtp["steps"]),
        "steps, same output",
        mtp["results"] == ref["results"],
    )
    for s in mtp["steps"][:-1]:
        rid = next(iter(s["plan"]))
        assert s["held"][rid] == s["before"][rid] + s["plan"][rid]
        if suffix:
            assert s["held"][rid] - s["rejected"] == s["after"][rid]
            assert len(s["emitted"][rid]) == s["count"]
assert sorted(
    (r["rank"], r["heads"], r["kv_heads"]) for r in records["tp2"]["ranks"]
) == [(0, 8, 4), (1, 8, 4)]

profile = records["profile"]
if (base / "device_trace.json.gz").is_file():
    with gzip.open(base / "device_trace.json.gz") as stream:
        trace = json.load(stream)
    events = trace["traceEvents"] if isinstance(trace, dict) else trace
    hardware = {
        e["pid"]
        for e in events
        if e["ph"] == "M"
        and e["name"] == "process_name"
        and e["args"]["name"] == "Ascend Hardware"
    }
    counts, costs = Counter(), Counter()
    for event in events:
        if event["ph"] != "X" or event["pid"] not in hardware:
            continue
        if event["args"]["Task Type"].startswith("KERNEL_"):
            counts[event["name"]] += 1
            costs[event["name"]] += event["dur"]
    assert costs and len(profile["samples"]) == 5
    assert all(len(s) == 6 for s in profile["samples"])
    profile["total_kernel_us"] = sum(costs.values())
    profile["kernels"] = [
        dict(name=name, us=us, calls=counts[name]) for name, us in costs.most_common()
    ]
    (base / "kernels.json").write_text(json.dumps(profile["kernels"], indent=2) + "\n")
else:
    profile["kernels"] = json.loads((base / "kernels.json").read_text())
    profile["total_kernel_us"] = sum(k["us"] for k in profile["kernels"])
print("Kernel events", sum(k["calls"] for k in profile["kernels"]))
page = base / "index.html"
text = page.read_text()
start = text.index('type="application/json">') + len('type="application/json">')
end = text.index("</script>", start)
content = json.dumps(records, ensure_ascii=False, separators=(",", ":")).replace(
    "<", r"\u003c"
)
page.write_text(text[:start] + content + text[end:])
