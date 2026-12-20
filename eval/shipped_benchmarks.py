"""Houses of the shipped sim benchmarks, read from the benchmark.json files under the assets tree.

Standard library only: importing molmo_spaces sets up its resource manager, which fetches an index from a host that
offline jobs cannot reach, so tools that only need the exclusion set import this module.
"""

import json
import os
import subprocess

BENCHMARKS = os.path.join(os.environ.get("MLSPACES_ASSETS_DIR", "molmospaces/assets"), "benchmarks")


def benchmark_files() -> list[str]:
    """Every benchmark.json under BENCHMARKS, through symlinks."""
    return subprocess.check_output(["find", "-L", BENCHMARKS, "-name", "benchmark.json"], text=True).split()


def benchmark_houses() -> set[tuple[str, str, int]]:
    """(scene dataset, split, house index) of every episode in every benchmark.json under the benchmarks tree.

    The split is part of the key: each split has its own scene files (`<split>_<index>.xml`), so val house 5 and
    train house 5 are different houses, and every benchmark samples val. An entry with no split (a benchmark stub
    keeps only dataset and house index) excludes that index in both splits.
    """
    files = benchmark_files()
    houses = set()
    for path in files:
        with open(path) as f:
            for e in json.load(f):
                splits = (e["data_split"],) if "data_split" in e else ("val", "train")
                houses |= {(e["scene_dataset"], s, e["house_index"]) for s in splits}
    print(f"benchmark files: {len(files)}; exclusion set size: {len(houses)} (dataset, split, house) keys", flush=True)
    return houses
