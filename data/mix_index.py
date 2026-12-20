"""Combine a DROID index and a sim index into one index whose episode entries are about half sim.

Usage: [SIM_SHARE=0.2] [SIM_LINK=sim_b] mix_index.py DROID_INDEX SIM_INDEX OUT_INDEX
(SIM_SHARE: target sim fraction, default 0.5; SIM_LINK: name of the sim link under the DROID root, default sim)
EXCLUDE_EPISODES_FILE names a JSON selector with an `episodes` list of DROID index IDs.
SIM_WINDOW_STARTS=N lists each sim episode round(n_valid_starts / N) times (at least once), so a draw is about uniform over sim windows, not over sim episodes.
SIM_PACK_PREFIX=molmo/expert_ with SIM_PACK_SHARE=0.5 repeats the sim episodes with that id prefix until they are that share of the sim entries.
SIM_SUBSET_N selects a seeded, family-proportional subset of a sim manifest.
SIM_MANIFEST_SHA256 pins the input sim manifest when set.
FINALE_REPEAT=K lists each DROID episode whose caption matches a finale tabletop task (`finale_family`) K times; the
sim share then applies to the enlarged DROID list. `mix_index.py finale MANIFEST [N]` prints per-family counts and a
seeded sample of N matched captions.
The trainer draws one window per episode visit and takes a single index, so repeating the sim episodes
(each repeat with its own episode_index, which keys the window RNG) gives equal window counts per source.
For each sim episode, look up its id without the `molmo/` prefix in `<SIM_INDEX>/../dataset/meta.json`.
The optional `repeat` count sets how many times the episode is listed before mixing and thus how many
window draws it gets per sim pass. It defaults to one.
Sim videos and data files live under `<SIM_LINK>/` of the DROID root; sim rows follow the DROID rows.
"""

import json
import math
import re
import os
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from random import Random
from pathlib import Path

import numpy as np

SIM_DIR = "sim"

# Nouns and verbs of the finale's tabletop tasks (pick/place/insert/remove/wipe/move left-right of small objects).
# Plurals only where they cannot mean another object ("glasses" are usually eyeglasses).
FINALE_NOUNS = re.compile(
    r"\b(markers?|pens?|blocks?|bags?|toys?|cloths?|cups?|bowls?|books?|box|boxes|glass|plates?)\b"
)
# A caption naming any of these is a drawer, sink, cabinet or appliance scene, not a tabletop one.
NON_TABLETOP = re.compile(
    r"\b(drawers?|sinks?|cabinets?|cupboards?|shel(f|ves)|fridge|refrigerator|oven|microwave|"
    r"dishwasher|stove|faucet|tap|doors?|closet|racks?|trash|bins?|beds?|couch|sofa|floor|chairs?)\b"
)
FINALE_FAMILIES = (  # first match wins
    ("wipe", re.compile(r"\b(wipe|clean|scrub)")),
    ("remove", re.compile(r"\b(remove|take\b.*\b(out|off|from))\b")),
    ("move_lr", re.compile(r"\b(move|push|slide|shift)\b.*\b(left|right)\b")),
    ("put_in", re.compile(r"\b(put|place|drop|insert)\b.*\b(in|into|inside)\b")),
    ("put_on", re.compile(r"\b(put|place|stack|set)\b.*\b(on|onto|on top of)\b")),
)


def finale_family(caption: str) -> str | None:
    """The finale task family of a DROID caption (' | '-separated alternatives), or None.

    No alternative may name a non-tabletop receptacle. One alternative must match a family verb and mention finale
    nouns twice, or be a move-left/right mentioning one.
    """
    alts = [a.strip().lower() for a in caption.split("|")]
    if any(NON_TABLETOP.search(a) for a in alts):
        return None
    for alt in alts:
        nouns = FINALE_NOUNS.findall(alt)  # mentions, not distinct nouns: "the orange block on the green block" counts
        family = next((f for f, rx in FINALE_FAMILIES if rx.search(alt)), None)
        if family and (len(nouns) >= 2 or (family == "move_lr" and nouns)):
            return family
    return None


def finale_repeats(droid: dict, times: int, exclude: set[int] = frozenset()) -> dict:
    """The DROID manifest with each finale-matched episode listed `times` times; repeats get fresh episode_index values.

    Excluded episodes are never repeated: a repeat's fresh index would pass the mix's exclusion check.
    """
    if times < 1:
        raise ValueError(f"FINALE_REPEAT must be >= 1, got {times}")
    # Checked here, before repeats exist: their fresh indices would otherwise satisfy the mix's exclusion check.
    missing = set(exclude) - {e["episode_index"] for e in droid["episodes"]}
    if missing:
        raise ValueError(f"exclusion list references missing DROID episodes: {sorted(missing)}")
    base = max(e["episode_index"] for e in droid["episodes"]) + 1
    matched = [
        e for e in droid["episodes"] if e["episode_index"] not in exclude and finale_family(e.get("caption", ""))
    ]
    extra = [
        dict(e, episode_index=base + rep * len(matched) + i) for rep in range(times - 1) for i, e in enumerate(matched)
    ]
    return with_episodes(droid, droid["episodes"] + extra)


def with_episodes(manifest: dict, episodes: list[dict]) -> dict:
    # Keep the original row arrays and offsets. Only episode eligibility changes.
    counts = dict(
        manifest["counts"], eligible=len(episodes), valid_starts_total=sum(e["n_valid_starts"] for e in episodes)
    )
    return dict(manifest, episodes=episodes, counts=counts)


def repeat_episodes(sim: dict, meta: dict) -> dict:
    """The sim manifest with each episode listed `meta[id]['repeat']` times (default 1); the mix assigns fresh episode_index values."""
    reps = [int(meta.get(e["episode_id"].partition("/")[2], {}).get("repeat", 1)) for e in sim["episodes"]]
    return with_episodes(sim, [e for e, n in zip(sim["episodes"], reps) for _ in range(n)])


def window_repeats(sim: dict, per: int) -> dict:
    """The sim manifest with each episode listed max(1, round(n_valid_starts / per)) times, so draws weight windows, not episodes."""
    reps = [max(1, round(e["n_valid_starts"] / per)) for e in sim["episodes"]]
    return with_episodes(sim, [e for e, n in zip(sim["episodes"], reps) for _ in range(n)])


def pack_repeats(sim: dict, prefix: str, share: float) -> dict:
    """The sim manifest with the episodes whose id starts with `prefix` repeated so they fill `share` of the sim entries
    (whole repeats plus a seeded remainder); other sim episodes stay once."""
    pack = [i for i, e in enumerate(sim["episodes"]) if e["episode_id"].startswith(prefix)]
    if not pack or not 0 < share < 1:
        raise ValueError(f"SIM_PACK_PREFIX {prefix!r} matches {len(pack)} sim episodes, share {share}")
    slots = round(share / (1 - share) * (len(sim["episodes"]) - len(pack)))
    reps, extra = divmod(max(slots, len(pack)), len(pack))
    times = dict.fromkeys(pack, reps)
    for i in Random(f"pack:{len(pack)}:{extra}").sample(pack, extra):
        times[i] += 1
    return with_episodes(sim, [e for i, e in enumerate(sim["episodes"]) for _ in range(times.get(i, 1))])


def sim_subset(sim: dict, n: int) -> dict:
    episodes = sim["episodes"]
    if not 0 < n <= len(episodes):
        raise ValueError(f"SIM_SUBSET_N must be in [1, {len(episodes)}], got {n}")
    families = defaultdict(list)
    for i, e in enumerate(episodes):
        # Molmo converter IDs look like molmo/place_on-22r1ia-round_1__house_... .
        source, _, slug = e["episode_id"].partition("/")
        family, sep, _ = slug.partition("-")
        if source != "molmo" or not family or not sep:
            raise ValueError(f"cannot determine Molmo family of {e['episode_id']!r}")
        families[family].append(i)
    quotas, remainders = {}, {}
    for family, members in families.items():
        quotas[family], remainders[family] = divmod(n * len(members), len(episodes))
    # Largest remainders fill the remaining slots, with family name breaking ties.
    remaining = n - sum(quotas.values())
    for family in sorted(families, key=lambda f: (-remainders[f], f))[:remaining]:
        quotas[family] += 1
    rng = Random(42)
    picks = sorted(i for f in sorted(families) for i in rng.sample(families[f], quotas[f]))
    return with_episodes(sim, [episodes[i] for i in picks])


def mix(
    droid: dict, sim: dict, share: float = 0.5, sim_link: str = SIM_DIR, *, exclude: set[int] | None = None
) -> dict:
    keys = ("format_version", "fps", "chunk_size", "camera_order")
    if any(droid[k] != sim[k] for k in keys):
        raise ValueError(f"indexes disagree on {keys}")
    original_droid = droid["episodes"]
    if exclude is not None:
        droid_ids = {e["episode_index"] for e in original_droid}
        if not exclude or not exclude <= droid_ids:
            raise ValueError(
                f"exclusion list is empty or references missing DROID episodes: {sorted(exclude - droid_ids)}"
            )
        droid = with_episodes(droid, [e for e in droid["episodes"] if e["episode_index"] not in exclude])
        if not droid["episodes"]:
            raise ValueError("exclusion list removes every DROID episode")
    n_droid, n_sim = len(droid["episodes"]), len(sim["episodes"])
    if not n_sim:
        raise ValueError("empty sim index")
    # Whole repeats plus a seeded subset for the remainder, so the share is exact at any set size: whole repeats
    # alone swing it (9,093 sim to 15,260 DROID: 2 repeats is 0.54, 1 is 0.37), and the pilot design needs DROID
    # >= 50% of visits. Floor, never round, so the share never exceeds the target. Every sim episode appears once.
    slots = max(n_sim, int(share / (1 - share) * n_droid))
    repeats, extra = divmod(slots, n_sim)
    picks = [(rep, i) for rep in range(repeats) for i in range(n_sim)]
    picks += [(repeats, i) for i in sorted(Random(f"mix:{n_sim}:{extra}").sample(range(n_sim), extra))]
    shift = droid["total_frames"]
    base = max(e["episode_index"] for e in original_droid) + 1
    episodes = [dict(e, source="droid") for e in droid["episodes"]]
    for rep, i in picks:
        e = sim["episodes"][i]
        e = dict(
            e,
            source="sim",
            episode_index=base + rep * n_sim + i,
            from_index=e["from_index"] + shift,
            data_file=f"{sim_link}/{e['data_file']}",
        )
        e["videos"] = {c: dict(v, file=f"{sim_link}/{v['file']}") for c, v in e["videos"].items()}
        episodes.append(e)
    # A sim set larger than the share allows keeps every sim episode once and repeats DROID instead (whole repeats plus
    # a seeded remainder, ceil so the sim share never exceeds the target); repeats get fresh episode_index values,
    # which key the window RNG. Below the target nothing here runs, so earlier mixes are unchanged.
    droid_slots = math.ceil(n_sim * (1 - share) / share - 1e-9)
    if droid_slots > n_droid:
        d_repeats, d_extra = divmod(droid_slots, n_droid)
        d_picks = [(rep, i) for rep in range(1, d_repeats) for i in range(n_droid)]
        d_picks += [
            (d_repeats, i) for i in sorted(Random(f"mix-droid:{n_droid}:{d_extra}").sample(range(n_droid), d_extra))
        ]
        d_base = base + (repeats + 1) * n_sim
        episodes += [
            dict(droid["episodes"][i], source="droid", episode_index=d_base + (rep - 1) * n_droid + i)
            for rep, i in d_picks
        ]
    if exclude is not None:
        overlap = sorted(exclude.intersection(e["episode_index"] for e in episodes))
        print(f"excluded episode intersection: {overlap} ({len(exclude)} excluded)")
        if overlap:
            raise ValueError("excluded episodes remain in the mixed index")
    # Informational only (the trainer prints them); a partial repeat counts as a fraction of the sim totals.
    counts = {
        k: v + round(sim["counts"].get(k, 0) * slots / n_sim) if isinstance(v, int) else v
        for k, v in droid["counts"].items()
    }
    files = {**droid["files"], **{f"{sim_link}/{k}": v for k, v in sim["files"].items()}}
    return dict(droid, episodes=episodes, files=files, counts=counts, total_frames=shift + sim["total_frames"])


def first_visits(manifest: dict, n: int, seed: int = 42, visits: int = 2) -> list[str]:
    """Sources of the first `n` episode visits of epoch 0 (the trainer's `epoch_order`, all ranks together)."""
    eps = manifest["episodes"]
    order = list(range(len(eps) * visits))
    Random(f"{seed}:0").shuffle(order)
    return [eps[p % len(eps)]["source"] for p in order[:n]]


def main(droid_dir: str, sim_dir: str, out_dir: str) -> None:
    d, s, out = Path(droid_dir), Path(sim_dir), Path(out_dir)
    share = float(os.environ.get("SIM_SHARE", "0.5"))
    if not 0 < share < 1:
        sys.exit(f"SIM_SHARE must be in (0, 1), got {share}")
    link = os.environ.get("SIM_LINK") or SIM_DIR
    sim_bytes = (s / "manifest.json").read_bytes()
    expected_sha = os.environ.get("SIM_MANIFEST_SHA256")
    if expected_sha and sha256(sim_bytes).hexdigest() != expected_sha:
        raise ValueError("SIM_MANIFEST_SHA256 does not match the input sim manifest")
    sim = json.loads(sim_bytes)
    subset_n = os.environ.get("SIM_SUBSET_N")
    if subset_n:
        sim = sim_subset(sim, int(subset_n))
    meta_file = s.parent / "dataset/meta.json"
    if meta_file.exists():
        sim = repeat_episodes(sim, json.loads(meta_file.read_text()))
    if os.environ.get("SIM_WINDOW_STARTS"):
        sim = window_repeats(sim, int(os.environ["SIM_WINDOW_STARTS"]))
    if os.environ.get("SIM_PACK_PREFIX"):
        sim = pack_repeats(sim, os.environ["SIM_PACK_PREFIX"], float(os.environ.get("SIM_PACK_SHARE", "0.5")))
    exclude_file = os.environ.get("EXCLUDE_EPISODES_FILE")
    exclude = set(json.loads(Path(exclude_file).read_text())["episodes"]) if exclude_file else None
    droid = json.loads((d / "manifest.json").read_text())
    if os.environ.get("FINALE_REPEAT"):
        droid = finale_repeats(droid, int(os.environ["FINALE_REPEAT"]), exclude or set())
        print(f"mix: {len(droid['episodes'])} DROID entries after FINALE_REPEAT={os.environ['FINALE_REPEAT']}")
    manifest = mix(droid, sim, share, link, exclude=exclude)
    out.mkdir(parents=True, exist_ok=True)
    rows = np.concatenate([np.load(d / "rows.f32.npy", mmap_mode="r"), np.load(s / "rows.f32.npy", mmap_mode="r")])
    np.save(out / "rows.f32.npy", rows)
    manifest["rows"] = dict(manifest["rows"], sha256=None)
    (out / "manifest.json").write_text(json.dumps(manifest))
    n_sim = sum(e["source"] == "sim" for e in manifest["episodes"])
    print(
        f"mix: {len(manifest['episodes'])} episodes, sim share {n_sim / len(manifest['episodes']):.3f}, rows {rows.shape}"
    )
    if exclude_file or subset_n:
        print(f"mix: real {len(manifest['episodes']) - n_sim}, sim {n_sim}")


if __name__ == "__main__":
    if sys.argv[1] == "counts":  # counts MANIFEST N: per-source split of the first N visits and of the epoch
        m = json.loads(Path(sys.argv[2]).read_text())
        for label, n in (("first", int(sys.argv[3])), ("epoch", 10**9)):
            v = first_visits(m, n)
            print(f"{label} {len(v)} visits: sim {v.count('sim')} droid {v.count('droid')}")
    elif sys.argv[1] == "finale":  # finale MANIFEST [N]: per-family match counts and N sampled captions
        eps = json.loads(Path(sys.argv[2]).read_text())["episodes"]
        hits = [(f, e) for e in eps if (f := finale_family(e.get("caption", "")))]
        print(f"finale matches: {len(hits)} of {len(eps)} episodes;", dict(sorted(Counter(f for f, _ in hits).items())))
        for f, e in Random(0).sample(hits, min(int(sys.argv[3]) if len(sys.argv) > 3 else 30, len(hits))):
            print(f"{f}\t{e['episode_id']}\t{e['caption'].split(' | ')[0]}")
    else:
        main(*sys.argv[1:4])
