"""Validate raw measurement records and summarize paired timing ratios."""
from collections import Counter
from pathlib import Path
import hashlib
import json

import numpy as np

def read(key):
    return json.loads((Path("results") / (key+".json")).read_text())

def isolated():
    names = ["base-stock","base-before","base-tiled","vocos","v2-tiled","v2-before","v2-stock"]
    measurements = {}
    for name in names:
        batch = read(name)
        p = batch["provenance"]
        cfg = batch["settings"]
        dirty = name.endswith("tiled")
        assert p["benchmark_git_commit"] == "bd04a1d927dd2f4c8f57856c6f320abd65371fbf"
        assert p["benchmark_git_dirty"] == dirty
        assert cfg["runs"] == 10 and cfg["warmup_per_input"] == 2 and cfg["prefetch"]
        assert cfg["fused_activations"] == name.endswith(("tiled","before"))
        assert len(batch["rows"]) == 3
        mod = "drifting_tts.mlx.bigvgan"
        source = Path("pinned" if dirty else "drift","drifting_tts/mlx/bigvgan.py")
        digest = p["imported_sources"][mod]["sha256"]
        if source.exists():
            assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
        measurements[name] = {}
        for text, row in batch["rows"].items():
            assert [r["seed"] for r in row["runs"]] == list(range(10))
            assert all(r["first_audio_s"] == .256 for r in row["runs"])
            numbers = {}
            for metric in ("ttfa_ms","total_ms","playback_deficit_ms","rtf"):
                x = [r[metric] for r in row["runs"]]
                for percentile in (50,95):
                    key = metric + "_p" + str(percentile)
                    assert np.isclose(row["summary"][key], np.percentile(x,percentile))
                    numbers[key] = row["summary"][key]
            numbers["deficits"] = sum(r["playback_deficit_ms"]>0 for r in row["runs"])
            measurements[name][text] = numbers
    return measurements

def paired(model):
    rows = read(model+"-paired")["rows"]
    assert len(rows) == 3
    output = {}
    stats = Counter()
    geometry = {}
    all_pairs = []
    for prompt, obj in rows.items():
        p = obj["pairs"]
        assert len(p) == 10 and [r["seed"] for r in p] == list(range(10))
        assert sum(r["order"][0]=="tiled" for r in p) == 5
        for row in p:
            a,b = row['upstream'],row['tiled']
            assert a["chunks"] == b["chunks"] and sum(a["chunks"]) == a["samples"] == b["samples"]
            stats["samples"] += a["samples"]
            stats["matches"] += int(a["sha256"]==b["sha256"])
            stats["pairs"] += 1
        geometry[prompt] = dict(max_abs=max(r["difference"]["max_abs"] for r in p),
                                vs_polyphase_seed_zero=p[0]['vs_polyphase'])
        all_pairs.extend(p)
    sets = {name: obj['pairs'] for name,obj in rows.items()}
    sets["all"] = all_pairs
    for prompt,p in sets.items():
        output[prompt] = {}
        for metric in ["ttfa_ms","total_ms","continuous_ms"]:
            def measure(record):
                return (record["ttfa_ms"] + record["playback_deficit_ms"]
                        if metric=="continuous_ms" else record[metric])
            a,b = (np.array([measure(r[x]) for r in p]) for x in ('upstream','tiled'))
            ratio = a/b
            output[prompt][metric] = dict(median_upstream_ms=float(np.median(a)),
                 median_tiled_ms=float(np.median(b)), median_speedup=float(np.median(ratio)),
                 median_fraction_saved=float(np.median(1-b/a)), faster=int(sum(a>b)),
                 wins_by_first={v:int(sum(a[i]>b[i] for i,r in enumerate(p) if r["order"][0]==v))
                                for v in ('upstream','tiled')})
        output[prompt]["deficit_counts"] = {v: sum(r[v]["playback_deficit_ms"] > 0 for r in p)
                                             for v in ("upstream","tiled")}
    return dict(stats=stats,geometry=geometry,timings=output)

if __name__ == "__main__":
    data = {"isolated":isolated(),"paired":{m:paired(m) for m in ("base","v2")}}
    print(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False))

