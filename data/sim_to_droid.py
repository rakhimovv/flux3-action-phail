"""Convert sim expert episodes (data/datagen_droid.py) into flux-action's compact Cosmos3-DROID layout.

Two stages, because no single interpreter has both the sim readers and the writer's AV1 encoder:

  read   (sim venv: h5py, decord, PIL)  episodes -> one npz each, frames already 360x640
  read-eval (sim venv)  positronic eval episode directories (the policy's own rollouts) -> the same npz files,
                                failed rollouts included (`success` flag, `family`), for later filtering by outcome
  write  (flux-action venv: pyarrow, av)         npz files -> success/{meta,data,videos} plus keep_ranges.json

  SIM=$MOLMOSPACES_SRC/.venv/bin/python
  FLUX=$FLUX_ACTION_DIR/.venv/bin/python
  $SIM data/sim_to_droid.py read --datagen outputs/datagen --stage outputs/droid_sim/stage
  $FLUX  data/sim_to_droid.py write --stage outputs/droid_sim/stage --out outputs/droid_sim/dataset

Layout mirrors flux-action tests/synthetic_droid.py build_compact_dataset. Semantics follow the positronic eval:
state = 7 arm joints + gripper closure (first finger qpos / 0.824033 clipped to [0, 1], mapping.normalize_grip_qpos);
action = the next absolute joint targets + actuator command / 255 (mapping.grip_command_to_actuator, inverted);
frames are resized like policy/codecs/image.py image_observation (ResizeMode.PAD, bilinear).
"""

import argparse
import functools
import hashlib
import json
import re
import shutil
from fractions import Fraction
from pathlib import Path

import numpy as np

FPS = 15
FRAME_HW = (360, 640)
GRIPPER_QPOS_CLOSED = 0.824033
ROBOTIQ_CLOSED = 255.0
# flux-action camera name -> sim camera (datagen_droid.py: wrist, left shoulder, mirrored right shoulder)
CAMERAS = {
    "wrist": "wrist_camera_zed_mini",
    "left": "droid_shoulder_light_randomization",
    "right": "right_shoulder_camera",
}
FEATURES = {  # flux_action.data.droid.cosmos.CAMERA_FEATURES
    "wrist": "observation.image.wrist_image_left",
    "left": "observation.image.exterior_image_1_left",
    "right": "observation.image.exterior_image_2_left",
}
FILTER_PREFIX = "gs://xembodiment_data/r2d2/r2d2-data-full/"


def decode_json(row) -> dict:
    raw = row.tobytes() if hasattr(row, "tobytes") else row
    return json.loads(raw.decode("utf-8").rstrip("\x00"))


def key_hash(key: str, salt: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{salt}/{key}".encode()).digest()[:8], "big")


@functools.cache
def spaced_names() -> dict[str, str]:
    """Glued object name ("chestofdrawers") -> WordNet lemma with spaces, from the lexicon sim draws names from."""
    # Raises outside the sim venv: an empty table would leave every name glued without a word.
    from molmo_spaces.utils.synset_utils import get_wordnet

    names = set(get_wordnet().all_lemma_names("n"))
    lemmas = sorted(l for l in names if "_" in l)
    # A glued form that is itself a word stays as it is ("dishwasher", not "dish washer").
    return {
        l.replace("_", "").lower(): l.replace("_", " ").lower()
        for l in reversed(lemmas)
        if l.replace("_", "").lower() not in names
    }


# Index 0 is the benchmark's own sentence; the others are paraphrases in the same register, and the lowercase forms
# ending in a period are the board's own wording of pick, place-on, open and close.
TEMPLATES = [
    (
        r"Pick up the (.+) and place it in or on the (.+)",
        [
            "Pick up the {} and place it in or on the {}",
            "Put the {} in or on the {}",
            "Pick the {} up and set it in or on the {}",
            "pick up the {} and place it on the {}.",
        ],
    ),
    (
        r"Pick up the (.+) and place it next to the (.+)",
        [
            "Pick up the {} and place it next to the {}",
            "Put the {} next to the {}",
            "Pick the {} up and set it next to the {}",
        ],
    ),
    (r"Pick up the (.+)", ["Pick up the {}", "Grab the {}", "Pick the {} up", "pick up the {}."]),
    (r"Open the (.+)", ["Open the {}", "Open up the {}", "Pull the {} open", "open the {}."]),
    (r"Close the (.+)", ["Close the {}", "Shut the {}", "Push the {} closed", "close the {}."]),
]
_PHRASING_FORMS = [
    (i, re.compile(re.escape(p).replace(r"\{\}", "(.+?)").rstrip(".\\") + r"\.?", re.I))
    for i, (_, phrasings) in enumerate(TEMPLATES)
    for p in phrasings
]


def parse_caption(text: str) -> tuple[int, list[str]] | None:
    """(template index, object names) of a sentence in any phrasing of TEMPLATES, in any case, period or not."""
    return next(((i, list(m.groups())) for i, form in _PHRASING_FORMS if (m := form.fullmatch(text.strip()))), None)


@functools.cache
def object_aliases() -> dict[str, list[str]]:
    """Glued object name -> other names for the same thing, from the WordNet synsets of MolmoSpaces' object assets.

    An alias is a lemma of an asset's synset whose most frequent noun sense is that synset: "toilet" for "crapper" but
    never "can" or "pot". The asset metadata is the objathor annotation sim draws object synsets from.
    """
    import gzip
    from nltk.corpus.reader.wordnet import WordNetError
    from molmo_spaces.utils.lemma_utils import best_lemma_via_specificity
    from molmo_spaces.utils.synset_utils import get_wordnet

    path = next(Path.home().glob(".cache/molmo-spaces-resources/objects/objathor_metadata/*/objects_metadata.json.gz"))
    with gzip.open(path) as f:
        synsets = {asset["synset"] for asset in json.load(f).values()}
    wn, table = get_wordnet(), {}
    for name in sorted(synsets):
        try:
            synset = wn.synset(name)
            best = best_lemma_via_specificity(name)  # the name the sim's task sentence carries for this synset
        except (WordNetError, AssertionError):
            continue
        glued = best.replace("_", "").lower()
        # A glued alias ("airgun" for air_gun) brings back the token spaced_names() exists to split.
        aliases = [
            l
            for l in synset.lemma_names()
            if l != best
            and l.replace("_", "").lower() != glued
            and re.fullmatch(r"[a-z]+(_[a-z]+)*", l)
            and wn.synsets(l, "n")[0] == synset
        ]
        # A name shared by two synsets ("bowl": dish and ball) could pick the other one's lemmas.
        table[glued] = None if glued in table else [a.replace("_", " ") for a in aliases]
    return {k: v for k, v in table.items() if v}


def pick_name(name: str, key: str, slot: int, aliases: dict | None) -> str:
    """The name itself for half of the episodes, else one alias, chosen from the key (slot: which object of the sentence).

    Aliases are opt-in: WordNet lemmas include odd senses ("pry" for crowbar), so a caller passes the table on purpose.
    """
    options = (aliases or {}).get(name.replace(" ", "").lower())
    h = key_hash(key, f"name{slot}")
    return options[(h >> 1) % len(options)] if options and h % 2 else name


def close_task_text(text: str, spaced: dict | None = None) -> str:
    """A close task's text as the shipped close benchmarks phrase it ("close the X."), from the sim's "Open the X"."""
    if not text.startswith("Open the "):
        return text
    name = text.removeprefix("Open the ").rstrip(".")
    return f"close the {(spaced_names() if spaced is None else spaced).get(name, name)}."


def task_caption(scene: dict, key: str = "", spaced: dict | None = None, aliases: dict | None = None) -> str:
    """The sim's sentence with glued names split into words, as one of the phrasings and object names chosen from the key.

    The sim describes a close task as "Open the X" (opening_tasks.py get_task_description); say what the arm does.
    """
    caption = scene["task_description"]
    if scene["task_type"] == "close":
        caption = caption.replace("Open", "Close", 1)
    if (parsed := parse_caption(caption)) is None:
        raise ValueError(f"unrecognised task text: {caption!r}")
    return rewrite_caption(parsed, key, spaced, aliases)


def rewrite_caption(
    parsed: tuple[int, list[str]], key: str, spaced: dict | None = None, aliases: dict | None = None
) -> str:
    spaced = spaced_names() if spaced is None else spaced
    phrasings = TEMPLATES[parsed[0]][1]
    names = [pick_name(spaced.get(n, n), key, slot, aliases) for slot, n in enumerate(parsed[1])]
    return phrasings[key_hash(key, "caption") % len(phrasings)].format(*names)


def episode_name(h5_path: Path, key: str) -> str:
    return f"{h5_path.parts[-4]}__{h5_path.parent.name}__{key}"


def swaps_exteriors(name: str) -> bool:
    """DROID assigns its two exterior cameras to exterior_1/2 per scene; flip a deterministic coin per episode."""
    return key_hash(name, "exterior") % 2 == 1


def resize_pad(frame: np.ndarray, hw=FRAME_HW) -> np.ndarray:
    """positronic.dataset.transforms.image.transform_frame(mode=PAD, resample=BILINEAR) for uint8 RGB."""
    from PIL import Image

    height, width = hw
    h, w = frame.shape[:2]
    ratio = max(w / width, h / height)
    tw, th = int(w / ratio), int(h / ratio)
    if (tw, th) == (w, h) and (w, h) == (width, height):
        return frame
    resized = np.array(Image.fromarray(frame).resize((tw, th), resample=Image.Resampling.BILINEAR))
    out = np.zeros((height, width, 3), np.uint8)
    y, x = (height - th) // 2, (width - tw) // 2
    out[y : y + th, x : x + tw] = resized
    return out


def read_trajectory(h5_path: Path, key: str):
    """(state (n, 8), action (n, 8), caption, frames {camera: (n, H, W, 3)}) or None for an unsuccessful trajectory.

    As in MolmoSpaces' mlspaces_to_lerobot.py: action row 0 is a dummy, the last action row a done sentinel, and the
    last two states are dropped, so state[j] pairs with actions[j + 1]. Checked against the sim's
    own tracking (state[j + 1] moves toward actions[j + 1]).
    """
    import h5py
    from decord import VideoReader

    with h5py.File(h5_path, "r") as f:
        tg = f[key]
        if not bool(tg["success"][-1]):
            return None
        n = len(tg["success"]) - 2
        caption = task_caption(decode_json(tg["obs_scene"][()]), episode_name(h5_path, key))
        qpos = [decode_json(tg["obs/agent/qpos"][i]) for i in range(n)]
        act = [decode_json(tg["actions/joint_pos"][i + 1]) for i in range(n)]
        # The datagen's strict hold re-applies the last target after the native end without recording it, so an
        # episode may end in a run of empty commands. Only that trailing run is filled; an empty row before it still fails.
        last = max((i for i in range(n) if act[i]), default=-1)
        for i in range(last + 1, n):
            if last >= 0:
                act[i] = act[last]
        state = np.array([[*q["arm"], np.clip(q["gripper"][0] / GRIPPER_QPOS_CLOSED, 0, 1)] for q in qpos], np.float32)
        action = np.array([[*a["arm"], np.clip(a["gripper"][0] / ROBOTIQ_CLOSED, 0, 1)] for a in act], np.float32)
        frames = {}
        for camera, cam in CAMERAS.items():
            # obs/sensor_data is empty in datagen output; the videos sit beside the h5 as episode_<traj>_<camera>_batch_*.mp4
            video = next(h5_path.parent.glob(f"episode_{int(key.split('_')[1]):08d}_{cam}_batch_*.mp4"))
            reader = VideoReader(str(video))
            # One video frame per h5 step: a shorter or longer video would shift frames against states.
            assert len(reader) == n + 2, f"{video.name}: {len(reader)} frames for {n + 2} h5 steps"
            batch = reader.get_batch(list(range(n))).asnumpy()
            frames[camera] = np.stack([resize_pad(x) for x in batch])
    return state, action, caption, frames


def read_stage(datagen: Path, stage: Path) -> None:
    import h5py

    stage.mkdir(parents=True, exist_ok=True)
    count, meta = 0, {}
    for h5_path in sorted(datagen.rglob("round_*/house_*/trajectories_batch_*.h5")):
        with h5py.File(h5_path, "r") as f:
            keys = sorted(f.keys())
        for key in keys:
            try:
                out = read_trajectory(h5_path, key)
            except ValueError as error:  # an unrecognised task text: skip the episode, keep converting the rest
                meta[episode_name(h5_path, key)] = {"skipped": str(error)}
                print("skipped", episode_name(h5_path, key), error, flush=True)
                continue
            if out is None:
                continue
            state, action, caption, frames = out
            name = episode_name(h5_path, key)
            swapped = swaps_exteriors(name)
            if swapped:
                frames["left"], frames["right"] = frames["right"], frames["left"]
            meta[name] = {"exteriors_swapped": swapped, "caption": caption}
            np.savez(stage / f"{name}.npz", state=state, action=action, caption=caption, id=f"molmo/{name}", **frames)
            count += 1
            print(name, len(state), caption, "swapped" if swapped else "", flush=True)
    (stage / "meta.json").write_text(json.dumps(meta, indent=1))
    print("episodes staged:", count)


EVAL_CAMERAS = {
    "wrist": "wrist",
    "left": "exterior",
    "right": "exterior_2",
}  # serving: wrist, exterior_image_1, exterior_image_2


def eval_signal(run: Path, name: str):
    """(emission world timestamps in ns, values) of one positronic signal parquet."""
    import pyarrow.parquet as pq

    table = pq.read_table(run / f"{name}.parquet").to_pydict()
    return np.array(table["ts.emitted.world"], np.int64), table.get("value")


def hold_at(ticks: np.ndarray, stamps: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Zero-order hold of a signal onto `ticks`: the latest sample emitted at or before each tick, and which ticks have one."""
    index = np.searchsorted(stamps, ticks, side="right") - 1
    return values[np.maximum(index, 0)], index >= 0


def read_eval_episode(run: Path, decode: bool = True):
    """(state (n, 8), action (n, 8), caption, frames {camera: (n, H, W, 3)}) of one positronic eval episode.

    Ticks are the robot-state emission times (15 Hz, 66 ms). Observation streams must carry exactly these timestamps;
    the command stream is emitted on the same grid but skips ticks during inference, so action[j] is the command in effect
    at tick j (it answers the observation of tick j). Ticks before the first command are dropped.
    """
    ticks, joints = eval_signal(run, "robot_state.q")
    for name in ("grip", *(f"image.{c}.frames" for c in EVAL_CAMERAS.values())):
        assert np.array_equal(eval_signal(run, name)[0], ticks), (
            f"{run.name}/{name}: timestamps differ from robot_state.q"
        )
    grip = np.array(eval_signal(run, "grip")[1], np.float32)
    cmd_ts, cmd_joints = eval_signal(run, "robot_command.joints")
    cmd_grip = np.array(eval_signal(run, "target_grip")[1], np.float32)
    assert np.array_equal(eval_signal(run, "target_grip")[0], cmd_ts), f"{run.name}: command streams differ"
    held_joints, valid = hold_at(ticks, cmd_ts, np.array(cmd_joints, np.float32))
    held_grip, _ = hold_at(ticks, cmd_ts, cmd_grip)
    keep = np.flatnonzero(valid)
    state = np.concatenate([np.array(joints, np.float32), np.clip(grip, 0, 1)[:, None]], axis=1)[keep]
    action = np.concatenate([held_joints, np.clip(held_grip, 0, 1)[:, None]], axis=1)[keep].astype(np.float32)
    caption = eval_signal(run, "eval.instruction")[1][0]
    frames = {}
    if decode:
        from decord import VideoReader

        for camera, stream in EVAL_CAMERAS.items():
            reader = VideoReader(str(run / f"image.{stream}.mp4"))
            assert len(reader) == len(ticks), f"{run.name}/{stream}: {len(reader)} video frames for {len(ticks)} ticks"
            frames[camera] = np.stack([resize_pad(x) for x in reader.get_batch(keep.tolist()).asnumpy()])
    return state, action, caption, frames


def read_eval_stage(eval_root: Path, stage: Path) -> None:
    """Every `episodes.json` under eval_root lists one entry per episode, in the order of the sorted episode directories
    `<run>/<block>/<episode>` of its run (entry["run"], taken relative to the file's own directory)."""
    stage.mkdir(parents=True, exist_ok=True)
    count, meta = 0, {}
    for listing in sorted(eval_root.rglob("episodes.json")):
        entries = json.loads(listing.read_text())
        runs = {}
        for entry in entries:
            runs.setdefault(entry["run"], []).append(entry)
        for run_path, group in runs.items():
            parts = Path(run_path).parts
            run = next(
                listing.parent / Path(*parts[i:])
                for i in range(len(parts))
                if (listing.parent / Path(*parts[i:])).is_dir()
            )
            dirs = sorted(d for d in run.glob("*/*") if (d / "robot_state.q.parquet").exists())
            assert len(dirs) == len(group), f"{run}: {len(dirs)} episode directories for {len(group)} listed episodes"
            for directory, entry in zip(dirs, group):
                name = f"{listing.parent.name}__{run.parent.name}__{directory.parent.name}_{directory.name}"
                state, action, caption, frames = read_eval_episode(directory)
                if "Close" in entry["family"]:
                    # Rollouts built before the benchmark text fix asked for "Open"; a success still shows a close.
                    caption = close_task_text(caption)
                meta[name] = {
                    "success": entry["success"],
                    "family": entry["family"],
                    "episode": entry["episode"],
                    "caption": caption,
                    **({"repeat": entry["repeat"]} if "repeat" in entry else {}),
                }
                np.savez(
                    stage / f"{name}.npz",
                    state=state,
                    action=action,
                    caption=caption,
                    id=f"molmo-eval/{name}",
                    success=bool(entry["success"]),
                    family=entry["family"],
                    **frames,
                )
                count += 1
                print(name, len(state), caption, "success" if entry["success"] else "failed", flush=True)
    (stage / "meta.json").write_text(json.dumps(meta, indent=1))
    print("episodes staged:", count, "successful:", sum(m["success"] for m in meta.values()))


def filter_key(episode_id: str) -> str:
    """flux_action.data.droid.cosmos.filter_key."""
    base = FILTER_PREFIX + episode_id.strip("/")
    return f"{base}/recordings/MP4--{base}/trajectory.h5"


def lead_gripper(state_grip: np.ndarray, lead: int) -> np.ndarray:
    """Gripper action as the normalized gripper state `lead` ticks later (real DROID: action[t] ~ state[t + 4])."""
    return state_grip[np.minimum(np.arange(len(state_grip)) + lead, len(state_grip) - 1)]


def ramp_gripper(target: np.ndarray, ticks: int) -> np.ndarray:
    """Causal linear ramp of a stepwise gripper command: after each change of target the value covers the distance in
    `ticks` equal steps (the first one on the tick of the change); a change in mid-ramp restarts from the current value."""
    out, value, goal, step = np.empty(len(target), np.float32), float(target[0]), float(target[0]), 0.0
    for i, t in enumerate(target):
        if t != goal:
            goal, step = float(t), (float(t) - value) / ticks
        value = goal if abs(goal - value) <= abs(step) * (1 + 1e-6) else value + step
        out[i] = value
    return np.clip(out, 0, 1)


def luma_mean(frames: np.ndarray) -> float:
    """Mean BT.601 luma on the 0-255 scale."""
    return float((frames[..., :3] @ np.array([0.299, 0.587, 0.114], np.float32)).mean())


def luma_gains(files: list[Path], reference: dict[str, float], every: int = 5) -> dict[str, float]:
    """Per camera, the gain that moves the mean luma of every `every`-th frame of the set onto the reference mean."""
    sums = {cam: [0.0, 0] for cam in CAMERAS}
    for path in files:
        with np.load(path) as ep:
            for cam in CAMERAS:
                frames = ep[cam][::every]
                sums[cam][0] += luma_mean(frames) * len(frames)
                sums[cam][1] += len(frames)
    return {cam: reference[cam] / (total / count) for cam, (total, count) in sums.items()}


def write_stage(
    stage: Path,
    out: Path,
    gripper_lead: int | None = None,
    gripper_ramp: int | None = None,
    luma_gain: str | None = None,
    luma_ref: Path | None = None,
    include_failed: bool = False,
) -> None:
    import av
    import pyarrow as pa
    import pyarrow.parquet as pq

    files = sorted(stage.glob("*.npz"))
    assert files, f"no staged episodes under {stage}"
    # read-eval stages failed rollouts too (a critic needs them); imitation data must not contain them by accident
    failed = [f for f in files if "success" in (z := np.load(f)) and not bool(z["success"])]
    if failed and not include_failed:
        files = [f for f in files if f not in set(failed)]
        print(f"skipping {len(failed)} failed rollouts (--include-failed keeps them)", flush=True)
        assert files, f"every staged episode under {stage} is a failed rollout"
    root = out / "success"
    shutil.rmtree(out, ignore_errors=True)
    for sub in ("meta/episodes/chunk-000", "data/chunk-000"):
        (root / sub).mkdir(parents=True)
    captions = sorted({str(np.load(p)["caption"]) for p in files})  # frames stay on disk until their episode is written
    gains = dict.fromkeys(CAMERAS, 1.0)
    if luma_gain == "auto":
        gains = luma_gains(files, json.loads(luma_ref.read_text()))
    elif luma_gain is not None:
        gains = dict.fromkeys(CAMERAS, float(luma_gain))
    containers, streams = {}, {}
    for cam, feature in FEATURES.items():
        path = root / f"videos/{feature}/chunk-000/file-000.mp4"
        path.parent.mkdir(parents=True)
        containers[cam] = av.open(str(path), "w")
        stream = containers[cam].add_stream("libsvtav1", rate=FPS)
        stream.width, stream.height, stream.pix_fmt = FRAME_HW[1], FRAME_HW[0], "yuv420p"
        stream.options = {"g": "15", "preset": "8", "crf": "20"}
        streams[cam] = stream
    episode_rows, data_rows, keep, cursor = [], [], {}, 0
    for e, path in enumerate(files):
        ep = dict(np.load(path))
        n = len(ep["state"])
        if gripper_lead is not None:
            ep["action"][:, 7] = lead_gripper(ep["state"][:, 7], gripper_lead)
        if gripper_ramp is not None:
            ep["action"][:, 7] = ramp_gripper(ep["action"][:, 7], gripper_ramp)
        episode_id = str(ep["id"])
        row = {
            "episode_index": e,
            "episode_id": episode_id,
            "tasks": [str(ep["caption"])],
            "length": n,
            "data/chunk_index": 0,
            "data/file_index": 0,
            "dataset_from_index": cursor,
            "dataset_to_index": cursor + n,
        }
        for feature in FEATURES.values():
            row[f"videos/{feature}/chunk_index"] = 0
            row[f"videos/{feature}/file_index"] = 0
            row[f"videos/{feature}/from_timestamp"] = cursor / FPS
            row[f"videos/{feature}/to_timestamp"] = (cursor + n) / FPS
        episode_rows.append(row)
        task_index = captions.index(str(ep["caption"]))
        for i in range(n):
            data_rows.append(
                {
                    "episode_index": e,
                    "frame_index": i,
                    "index": cursor + i,
                    "timestamp": np.float32(i) / np.float32(FPS),
                    "task_index": task_index,
                    "action.joint_position": ep["action"][i, :7].tolist(),
                    "action.gripper_position": [float(ep["action"][i, 7])],
                    "observation.state.joint_positions": ep["state"][i, :7].tolist(),
                    "observation.state.gripper_position": [float(ep["state"][i, 7])],
                }
            )
        for cam in CAMERAS:
            for i, image in enumerate(ep[cam]):
                if gains[cam] != 1.0:
                    image = np.clip(image * np.float32(gains[cam]), 0, 255).astype(np.uint8)
                frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format="rgb24").reformat(
                    format="yuv420p"
                )
                frame.pts, frame.time_base = cursor + i, Fraction(1, FPS)
                for packet in streams[cam].encode(frame):
                    containers[cam].mux(packet)
        keep[filter_key(episode_id)] = [[0, n]]  # every frame is expert data; a missing key means no valid window
        cursor += n
    for cam in CAMERAS:
        for packet in streams[cam].encode(None):
            containers[cam].mux(packet)
        containers[cam].close()
    info = {
        "codebase_version": "v3.0",
        "fps": FPS,
        "total_episodes": len(files),
        "total_frames": cursor,
        "chunks_size": 1000,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
    }
    (root / "meta/info.json").write_text(json.dumps(info))
    pq.write_table(
        pa.Table.from_pylist([{"task_index": i, "task": c} for i, c in enumerate(captions)]),
        root / "meta/tasks.parquet",
    )
    pq.write_table(pa.Table.from_pylist(episode_rows), root / "meta/episodes/chunk-000/file-000.parquet")
    table = pa.Table.from_pylist(data_rows)
    table = table.set_column(
        table.schema.get_field_index("timestamp"), "timestamp", pa.array(table["timestamp"].to_numpy(), pa.float32())
    )
    pq.write_table(table, root / "data/chunk-000/file-000.parquet")
    (out / "keep_ranges.json").write_text(json.dumps(keep))
    (out / "luma_gain.json").write_text(json.dumps(gains))
    print(f"wrote {len(files)} episodes, {cursor} frames to {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage_name", required=True)
    r = sub.add_parser("read")
    r.add_argument("--datagen", type=Path, required=True)
    r.add_argument("--stage", type=Path, required=True)
    e = sub.add_parser("read-eval")
    e.add_argument(
        "--eval", type=Path, required=True, help="a directory holding positronic eval cells with episodes.json"
    )
    e.add_argument("--stage", type=Path, required=True)
    w = sub.add_parser("write")
    w.add_argument("--stage", type=Path, required=True)
    w.add_argument("--out", type=Path, required=True)
    w.add_argument(
        "--gripper-lead", type=int, help="write the gripper action as the gripper state this many ticks later"
    )
    w.add_argument(
        "--gripper-ramp",
        type=lambda v: int(v) if int(v) >= 1 else ap.error("--gripper-ramp needs >= 1 tick"),
        help="turn the stepwise gripper action into a linear ramp over this many ticks",
    )
    w.add_argument(
        "--luma-gain", help="frame gain per camera: a number for all cameras, or auto to match --luma-ref means"
    )
    w.add_argument(
        "--include-failed", action="store_true", help="also write read-eval episodes whose success flag is false"
    )
    w.add_argument(
        "--luma-ref",
        type=Path,
        help="json {camera: mean luma on the 0-255 scale} of the real cameras, for --luma-gain auto",
    )
    args = ap.parse_args()
    if args.stage_name == "write" and args.luma_gain == "auto" and args.luma_ref is None:
        ap.error("--luma-gain auto needs --luma-ref")
    if args.stage_name == "read":
        read_stage(args.datagen, args.stage)
    elif args.stage_name == "read-eval":
        read_eval_stage(args.eval, args.stage)
    else:
        write_stage(
            args.stage,
            args.out,
            args.gripper_lead,
            args.gripper_ramp,
            args.luma_gain,
            args.luma_ref,
            args.include_failed,
        )


if __name__ == "__main__":
    main()
