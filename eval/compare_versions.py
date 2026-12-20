"""Recompute the leaderboard comparisons in the post from eval/results/task_results.csv.

Each task's success rate is averaged over a version's runs, then subtracted. The four groups
(standard and lab tasks in each simulator) get equal weight. Intervals resample tasks within groups.
The frame comparison also resamples whole submissions, with the matched tasks held fixed.
Usage: python3 eval/compare_versions.py [--draws 20000] [--by-simulator]
"""

import argparse
import csv
import random
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parent / "results"
RELEASE_030 = "1 2 3 5a 6b 6c 7a 8b".split()
RELEASE_015 = "4 5b 6a 7b 7c 8a".split()
EIGHT = "5a 6b 6c 7a 8b 8c 9c".split()
ORIGINAL = "8d 9a 10a 10b 11a".split()
SPACED = [*ORIGINAL, "13a"]
COMPARISONS = [
    ("Let go sooner, first 6 runs", RELEASE_030[:4], RELEASE_015[:2]),
    ("Let go sooner, first 12 runs", RELEASE_030[:7], "4 5b 6a 7b 7c".split()),
    ("Let go sooner, all 14 runs", RELEASE_030, RELEASE_015),
    ("Four spaced frames vs eight", SPACED, EIGHT),
    ("300 extra steps vs none", "10c 10d 12a 12b 12c 12d".split(), ORIGINAL),
    ("900 extra steps vs none", "11b 11c 11d".split(), ORIGINAL),
]
SIMULATOR_GROUPS = {
    "MolmoSpaces": ("molmo.stage_2", "molmo.lab_v5"),
    "RoboLab": ("robolab.stage_2", "robolab.lab_v5"),
}


def summarize(groups, draws):
    rng = random.Random(0)
    boot = sorted(
        sum(sum(rng.choices(g, k=len(g))) / len(g) for g in groups) / len(groups) for _ in range(draws)
    )
    estimate = mean(mean(g) for g in groups)
    low, high = boot[int(0.025 * draws)], boot[int(0.975 * draws) - 1]
    return f"{estimate * 100:+.2f} [{low * 100:+.2f}, {high * 100:+.2f}]"


def frame_run_interval(groups, draws):
    # Reproduce the original paired comparison's seed and sampling by whole submission.
    run_rates = {
        run: mean(mean(int(row[run]) for row in group) for group in groups)
        for run in SPACED + EIGHT
    }
    rng = random.Random(0)
    boot = sorted(
        mean(run_rates[rng.choice(SPACED)] for _ in SPACED)
        - mean(run_rates[rng.choice(EIGHT)] for _ in EIGHT)
        for _ in range(draws)
    )
    low, high = boot[int(0.025 * draws)], boot[int(0.975 * draws) - 1]
    return f"[{low * 100:+.2f}, {high * 100:+.2f}]"


def same_model_runs(rows):
    with open(DATA / "runs.csv", newline="") as f:
        scores = {row["run"]: float(row["leaderboard_score"]) for row in csv.DictReader(f)}
    runs = sorted(EIGHT, key=scores.__getitem__)
    low, high = min(zip(runs, runs[1:]), key=lambda pair: scores[pair[1]] - scores[pair[0]])
    changes = [int(row[high]) - int(row[low]) for row in rows]
    print(f"Same model, {len(runs)} submissions: Total {scores[runs[0]]:.3f}–{scores[runs[-1]]:.3f}")
    print(
        f"Closest Totals {low} ({scores[low]:.4f}) and {high} ({scores[high]:.4f}): "
        f"{changes.count(1) + changes.count(-1)}/{len(rows)} tasks changed "
        f"({changes.count(1)} gains, {changes.count(-1)} losses)"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--draws", type=int, default=20000)
    parser.add_argument("--by-simulator", action="store_true", help="also report each simulator separately")
    args = parser.parse_args()
    with open(DATA / "task_results.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    task_groups = {}
    for row in rows:
        task_groups.setdefault(row["group"], []).append(row)
    for name, new, old in COMPARISONS:
        groups = {
            group: [
                mean(int(row[r]) for r in new) - mean(int(row[r]) for r in old)
                for row in group_rows
            ]
            for group, group_rows in task_groups.items()
        }
        print(f"{name:30} {len(new)} vs {len(old)} runs  {summarize(tuple(groups.values()), args.draws)}")
        if args.by_simulator:
            for simulator, names in SIMULATOR_GROUPS.items():
                split = tuple(groups[group] for group in names)
                print(f"  {simulator:28} {sum(map(len, split))} tasks     {summarize(split, args.draws)}")
    run_draws = max(1, args.draws // 10)
    interval = frame_run_interval(tuple(task_groups.values()), run_draws)
    print(f"Four spaced frames vs eight: run-resampled 95% interval {interval} ({run_draws} draws)")
    same_model_runs(rows)


if __name__ == "__main__":
    main()
