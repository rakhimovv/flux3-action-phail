"""Run MolmoSpaces' planner experts on train houses and keep their native h5 + video output.

One family per call, in rounds of houses until --target successful episodes exist. Cameras: the Omni system's wrist and
left shoulder plus a right shoulder that mirrors the left (the eval's construction). Every house is checked against the
houses of all benchmark.json files. Run from the release root with the sim venv:

  PYTHONPATH=eval MLSPACES_ASSETS_DIR=$HOME/molmospaces/assets MLSPACES_CACHE_DIR=$HOME/molmospaces/cache MUJOCO_GL=egl \
  PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 $MOLMOSPACES_SRC/.venv/bin/python \
  data/datagen_droid.py --family pick --target 10 --workers 4
"""

import argparse
import copy
import json
import os
import random
import re
import time
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

import shipped_benchmarks
import success_profile as sp
from shipped_benchmarks import benchmark_houses

from molmo_spaces.configs.camera_configs import FrankaOmniPurposeCameraSystem, RobotMountedCameraConfig
from molmo_spaces.data_generation.config.object_manipulation_datagen_configs import (
    FrankaCloseDataGenConfig,
    FrankaOpenDataGenConfig,
    FrankaPickAndPlaceNextToOmniCamConfig,
    FrankaPickAndPlaceOmniCamConfig,
    FrankaPickOmniCamConfig,
)
from molmo_spaces.data_generation.pipeline import ParallelRolloutRunner
from molmo_spaces.tasks import pick_and_place_task_sampler as pnp_sampler
from molmo_spaces.tasks.pick_and_place_next_to_task import PickAndPlaceNextToTask
from molmo_spaces.tasks.pick_and_place_task import PickAndPlaceTask
from molmo_spaces.tasks.pick_task import PickTask
from molmo_spaces.tasks.pick_and_place_task_sampler import PickAndPlaceTaskSampler
from molmo_spaces.tasks.pick_task_sampler import PickTaskSampler

UID_RE = re.compile(r"[0-9a-f]{32}")
RIGHT_SHOULDER = "right_shoulder_camera"  # positronic mapping.RIGHT_SHOULDER_CAMERA
LEFT_SHOULDER = "droid_shoulder_light_randomization"
RESOLUTION = (624, 352)  # img_resolution of every Franka episode in the benchmark.json files
FAMILIES = {
    "pick": FrankaPickOmniCamConfig,
    "place_on": FrankaPickAndPlaceOmniCamConfig,
    "next_to": FrankaPickAndPlaceNextToOmniCamConfig,
    "open": FrankaOpenDataGenConfig,
    "close": FrankaCloseDataGenConfig,
}


# FR3 arm joint limits of franka_droid/model.xml and the arm start pose the samplers perturb around.
ARM_LIMITS = np.array(
    [
        [-2.7437, 2.7437],
        [-1.7837, 1.7837],
        [-2.9007, 2.9007],
        [-3.0421, -0.1518],
        [-2.8065, 2.8065],
        [0.5445, 4.5169],
        [-3.0159, 3.0159],
    ]
)


def start_joint_noise(amplitude: float, init_arm) -> list[float] | None:
    """Per-joint uniform half-range for the samplers' init_qpos_noise_range: amplitude, cut to the distance from the start
    pose to the nearer joint limit, so a perturbed start never leaves the limits (the samplers do not clip)."""
    if amplitude == 0:
        return None
    init = np.asarray(init_arm, dtype=float)
    margin = np.minimum(init - ARM_LIMITS[:, 0], ARM_LIMITS[:, 1] - init)
    return np.minimum(amplitude, margin).tolist()


def scale_noise(value, k: float):
    """Multiply a camera noise field (None, a number, or nested tuples of numbers) by k."""
    if value is None or k == 1:
        return value
    return type(value)(scale_noise(v, k) for v in value) if isinstance(value, tuple) else value * k


def house_pool(dataset: str, seed: int, exclude_houses: set[tuple[str, str, int]] | None = None):
    """Return the shuffled train house indices and their scene map."""
    from molmo_spaces.molmo_spaces_constants import get_scenes

    if exclude_houses is None:
        exclude_houses = benchmark_houses()
    scenes = get_scenes(dataset, "train")["train"]
    pool = sorted(k for k, v in scenes.items() if v is not None and (dataset, "train", k) not in exclude_houses)
    random.Random(seed).shuffle(pool)
    print(f"{dataset} train houses: {len(scenes)}; outside the exclusion set: {len(pool)}", flush=True)
    return pool, scenes


def board_uids() -> set[str]:
    """Asset uids of every pickup and receptacle in every benchmark.json (the uid is the 32-hex field of the object name)."""
    uids = set()
    for path in shipped_benchmarks.benchmark_files():
        with open(path) as f:
            for e in json.load(f):
                uids |= {
                    m.group()
                    for k in ("pickup_obj_name", "place_receptacle_name")
                    if (m := UID_RE.search(str(e["task"].get(k))))
                }
    return uids


class BoardFreePick(PickTaskSampler):
    """Pick sampler that skips every uid in $DATAGEN_BANNED_UIDS (a file, one per line). The static asset blacklist is no
    substitute: it deletes the bodies from the scene spec, and deleting 100 of them segfaults the worker."""

    def __init__(self, config) -> None:
        self.banned = set(Path(os.environ["DATAGEN_BANNED_UIDS"]).read_text().split())
        super().__init__(config)

    def is_asset_blacklisted(self, asset_uid: str) -> bool:
        return asset_uid in self.banned or super().is_asset_blacklisted(asset_uid)


class BoardFreePlace(BoardFreePick, PickAndPlaceTaskSampler):
    """Place-on sampler that also draws its receptacles outside the banned uids."""

    def __init__(self, config) -> None:
        base = pnp_sampler.filter_uids
        banned = set(Path(os.environ["DATAGEN_BANNED_UIDS"]).read_text().split())
        pnp_sampler.filter_uids = lambda uids, policy=None: [u for u in base(uids, policy) if u not in banned]
        super().__init__(config)


def episode_sidecar(round_dir: Path) -> list[dict]:
    """One row per episode of a round: the objects, the sentence and the expressions the sampler drew for it."""
    rows = []
    for path in sorted(round_dir.rglob("*.h5")):
        with h5py.File(path) as f:
            for traj in f:
                scene = json.loads(f[traj]["obs_scene"][()])
                uid = lambda name: m.group() if (m := UID_RE.search(str(name))) else None
                rows.append(
                    {
                        "h5": str(path.relative_to(round_dir)),
                        "traj": traj,
                        "task_description": scene["task_description"],
                        "pickup_uid": uid(scene["object_name"]),
                        "receptacle_uid": uid(scene.get("place_receptacle_name")),
                        "referral_expressions": scene["referral_expressions"],
                    }
                )
    return rows


def _mirror(offset, quat):
    """positronic mapping.mirror_camera_pose: reflect a robot-mounted camera pose across the base XZ plane (quat wxyz)."""
    reflect, flip_x = np.diag([1.0, -1.0, 1.0]), np.diag([-1.0, 1.0, 1.0])
    rot = Rotation.from_quat(np.asarray(quat, dtype=np.float64), scalar_first=True).as_matrix()
    return (reflect @ np.asarray(offset, dtype=np.float64)).tolist(), Rotation.from_matrix(
        reflect @ rot @ flip_x
    ).as_quat(scalar_first=True).tolist()


class EvalCameraSystem(FrankaOmniPurposeCameraSystem):
    """Wrist, left shoulder and the mirrored right shoulder; the pose noise of the left camera applies to the right."""

    img_resolution: tuple[int, int] = RESOLUTION
    cameras: list = []
    camera_noise_scale: float = 1.0  # multiplies both shoulder cameras' position and orientation noise

    def model_post_init(self, _context) -> None:
        super().model_post_init(_context)
        parent = {c.name: c for c in FrankaOmniPurposeCameraSystem().cameras}
        left = parent[LEFT_SHOULDER].model_copy()
        left.pos_noise_range = scale_noise(left.pos_noise_range, self.camera_noise_scale)
        left.orientation_noise_degrees = scale_noise(left.orientation_noise_degrees, self.camera_noise_scale)
        offset, quat = _mirror(left.camera_offset, left.camera_quaternion)
        right = RobotMountedCameraConfig(
            name=RIGHT_SHOULDER,
            reference_body_names=left.reference_body_names,
            camera_offset=offset,
            camera_quaternion=quat,
            fov=left.fov,
            pos_noise_range=left.pos_noise_range,
            orientation_noise_degrees=left.orientation_noise_degrees,
        )
        self.cameras = [parent["wrist_camera_zed_mini"], left, right]


def strict_check(task):
    """The strict_v1 check of a pick, place_on or next_to task, built as the eval's env.py does (None for other families).
    Build it right after reset: Pick takes the object's start height then."""
    cfg = task.config.task_config
    view = task.env.robots[0].robot_view
    data, robot = view.mj_data, view.root_body_id
    body = lambda name: data.model.body(name).id
    if isinstance(task, PickAndPlaceNextToTask):
        return sp.PlaceNextTo(data, body(cfg.pickup_obj_name), body(cfg.place_receptacle_name), robot)
    if isinstance(task, PickAndPlaceTask):
        return sp.Place(
            data,
            body(cfg.pickup_obj_name),
            body(cfg.place_receptacle_name),
            robot,
            cfg.max_place_receptacle_rot_displacement,
        )
    if isinstance(task, PickTask):
        return sp.Pick(data, body(cfg.pickup_obj_name), robot)
    return None


class HeldRun:
    """Counts consecutive steps on which the strict predicate holds, over the whole episode, as StrictJudge does."""

    def __init__(self, task, check):
        self.task, self.check, self.run, self.best = task, check, 0, 0

    def observe(self):
        self.run = self.run + 1 if self.check.facts({"success": bool(self.task.judge_success())}).holds else 0
        self.best = max(self.best, self.run)


def place_hold_env() -> dict:
    """The place_on/next_to hold from $STRICT_HOLD_STEPS_PLACE (control steps, wins) or $STRICT_HOLD_SEC_PLACE (seconds);
    empty means unset. Raises ValueError for a value that is not a positive number."""
    out = {}
    for key, kind, name in (("sec", float, "STRICT_HOLD_SEC_PLACE"), ("steps", int, "STRICT_HOLD_STEPS_PLACE")):
        raw = os.environ.get(name)
        if not raw:
            continue
        try:
            out[key] = kind(raw)
        except ValueError:
            raise ValueError(f"{name}={raw!r} is not a number") from None
        if not 0 < out[key] < float("inf"):
            raise ValueError(f"{name}={raw!r} must be positive")
    return out


def hold_steps(task) -> int:
    """Held control steps strict_v1 needs: the benchmark's HOLD_SEC, or the place override for place_on and next_to tasks."""
    override = place_hold_env() if isinstance(task, (PickAndPlaceTask, PickAndPlaceNextToTask)) else {}
    return override.get("steps") or sp._steps(override.get("sec", sp.HOLD_SEC), task.config.policy_dt_ms / 1000)


def hold_final_target(task, held: HeldRun) -> tuple[bool, int]:
    """Native success ended the episode. Keep stepping up to hold_steps(task) with the last target until the held run reaches
    that many steps (it may have started before the native end) and report the verdict and the longest run. The extra
    steps stay in the episode's history."""
    need = hold_steps(task)
    if task.last_action is None:
        return held.best >= need, held.best
    for _ in range(need):
        if held.best >= need:
            break
        task._apply_action(copy.deepcopy(task.last_action))
        task._observe_and_cache()
    return held.best >= need, held.best


class TimedRunner(ParallelRolloutRunner):
    """Appends one jsonl row per expert attempt to $DATAGEN_ATTEMPTS: wall seconds, the native verdict ('success') and the
    strict_v1 verdict of a native success ('strict': held for 'need' steps, 1 s unless a place override is set, counted over the episode plus
    the hold after the native end; None where the family has no strict check). With $DATAGEN_STRICT_ONLY set only strict passes count as
    successes, so only they are saved."""

    @staticmethod
    def run_single_rollout(*args, **kwargs) -> bool:
        start, task, held = time.time(), kwargs["task"], []
        reset, observe = task.reset, task._observe_and_cache

        def reset_and_arm_check():
            out = reset()
            check = strict_check(task)
            held[:] = [HeldRun(task, check)] if check else []
            return out

        def observe_and_count():
            out = observe()
            if held:
                held[0].observe()
            return out

        task.reset, task._observe_and_cache = reset_and_arm_check, observe_and_count
        native = bool(ParallelRolloutRunner.run_single_rollout(*args, **kwargs))
        strict, run = hold_final_target(task, held[0]) if native and held else (None, None)
        with open(os.environ["DATAGEN_ATTEMPTS"], "a") as f:
            f.write(
                json.dumps(
                    {
                        "pid": os.getpid(),
                        "seconds": time.time() - start,
                        "success": native,
                        "strict": strict,
                        "held_run": run,
                        "need": hold_steps(task) if run is not None else None,
                    }
                )
                + "\n"
            )
        return native and (strict is not False or not os.environ.get("DATAGEN_STRICT_ONLY"))


def run_round(
    family,
    out_dir,
    houses,
    dataset,
    workers,
    seed,
    camera_noise_scale=1.0,
    start_joint_noise_rad=0.0,
    long_tail=False,
    placement_visibility=True,
    open_pct=None,
):
    cfg = FAMILIES[family]()
    cfg.scene_dataset = dataset
    cfg.data_split = "train"
    cfg.seed = seed
    cfg.num_workers = workers
    cfg.camera_config = EvalCameraSystem(camera_noise_scale=camera_noise_scale)
    if start_joint_noise_rad:
        init_arm = cfg.robot_config.init_qpos["arm"]
        cfg.robot_config.init_qpos_noise_range = {"arm": start_joint_noise(start_joint_noise_rad, init_arm)}
    cfg.filter_for_successful_trajectories = True
    cfg.use_wandb = False
    cfg.task_sampler_config.house_inds = list(houses)
    cfg.task_sampler_config.samples_per_house = 1  # one successful episode per house, retried up to the sampler's cap
    # Close tasks start half open and base placement near the open handle failed in ~97% of sampled houses with the
    # camera-visibility requirement on; these knobs relax that without touching the success check.
    cfg.task_sampler_config.check_robot_placement_visibility = placement_visibility
    if open_pct is not None:
        cfg.task_sampler_config.target_initial_state_open_percentage = open_pct
    if long_tail:  # the board's object wording: CLIP-ranked descriptions instead of the category noun
        if family not in ("pick", "place_on"):
            raise ValueError(f"--long-tail has samplers for pick and place_on only, not {family}")
        cfg.task_sampler_config.referral_expression_clip_filter = True
        cfg.task_sampler_config.task_sampler_class = BoardFreePlace if family == "place_on" else BoardFreePick
    cfg.output_dir = out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_config()
    # Written before the round: a shard interrupted mid-round never reaches the h5 attrs below.
    (out_dir / "randomization.json").write_text(
        json.dumps({"camera_noise_scale": camera_noise_scale, "start_joint_noise_rad": start_joint_noise_rad})
    )
    result = TimedRunner(cfg).run()
    for path in out_dir.rglob("*.h5"):  # amplitudes applied to every episode in the file, for filtering
        with h5py.File(path, "a") as f:
            f.attrs.update(
                camera_noise_scale=camera_noise_scale,
                start_joint_noise_rad=start_joint_noise_rad,
                strict_hold_place=json.dumps(place_hold_env()),
            )
    (out_dir / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in episode_sidecar(out_dir)))
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=sorted(FAMILIES))
    ap.add_argument("--target", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dataset", default="procthor-10k")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-wall-s", type=float, default=3600)
    ap.add_argument("--camera-noise-scale", type=float, default=1.0)
    ap.add_argument("--start-joint-noise-rad", type=float, default=0.0)
    ap.add_argument(
        "--no-placement-visibility", action="store_true", help="robot placement need not keep the target in the cameras"
    )
    ap.add_argument("--open-pct", type=float, help="open and close families: initial open fraction of the articulation")
    ap.add_argument(
        "--long-tail",
        action="store_true",
        help="CLIP-ranked object wording, and no pickup or receptacle uid of any benchmark.json",
    )
    ap.add_argument(
        "--banned-uids", type=Path, help="with --long-tail: the uid list to use instead of reading the benchmark tree"
    )
    ap.add_argument("--exclude-houses", type=Path, help="file of house indices (one per line) to leave out as well")
    ap.add_argument(
        "--strict-only",
        action="store_true",
        help="keep only episodes whose strict_v1 predicate held for its hold: 1 s, or for place_on and next_to "
        "$STRICT_HOLD_STEPS_PLACE steps / $STRICT_HOLD_SEC_PLACE seconds",
    )
    ap.add_argument("--out", default="outputs/datagen")
    args = ap.parse_args()
    assert args.workers <= 8, "the GPU is shared; at most 8 rollout workers"

    excluded = benchmark_houses()
    if args.exclude_houses:
        excluded |= {(args.dataset, "train", int(h)) for h in args.exclude_houses.read_text().split()}
    pool, _ = house_pool(args.dataset, args.seed, excluded)

    family_dir = Path(args.out).resolve() / args.family
    os.environ["DATAGEN_ATTEMPTS"] = str(family_dir / "attempts.jsonl")
    family_dir.mkdir(parents=True, exist_ok=True)
    try:
        place_hold = place_hold_env()
    except ValueError as e:
        ap.error(str(e))
    hold = {
        "pick_sec": sp.HOLD_SEC,
        "place_sec": place_hold.get("sec", sp.HOLD_SEC),
        "place_steps": place_hold.get("steps"),
    }
    print(f"strict hold: {hold}", flush=True)
    if args.strict_only:
        assert args.family in ("pick", "place_on", "next_to"), "strict_v1 is implemented for pick, place_on and next_to"
        os.environ["DATAGEN_STRICT_ONLY"] = "1"
    if args.long_tail:
        banned = set(args.banned_uids.read_text().split()) if args.banned_uids else board_uids()
        (family_dir / "banned_uids.txt").write_text("\n".join(sorted(banned)) + "\n")
        os.environ["DATAGEN_BANNED_UIDS"] = str(family_dir / "banned_uids.txt")
        print(f"long-tail: {len(banned)} board uids excluded", flush=True)
    start, successes, used, checked, rnd = time.time(), 0, 0, 0, 0
    while successes < args.target and time.time() - start < args.max_wall_s:
        # Failures cost a house; take enough houses for the shortfall plus one spare per worker.
        take = max(args.workers, args.target - successes)
        houses, used = pool[used : used + take], used + take
        if not houses:
            print(f"house pool exhausted after {len(pool)} houses; stopping", flush=True)
            break
        assert not any((args.dataset, "train", h) in excluded for h in houses)
        rnd += 1
        round_dir = family_dir / f"round_{rnd}"
        ok, total = run_round(
            args.family,
            round_dir,
            houses,
            args.dataset,
            args.workers,
            args.seed + rnd,
            args.camera_noise_scale,
            args.start_joint_noise_rad,
            args.long_tail,
            not args.no_placement_visibility,
            args.open_pct,
        )
        made = sorted(int(p.name.split("_")[1]) for p in round_dir.glob("house_*"))
        assert not any((args.dataset, "train", h) in excluded for h in made), "a generated house is in a benchmark"
        checked += len(made)
        successes += ok
        print(f"round {rnd}: houses {houses} success {ok}/{total}; total successes {successes}", flush=True)
    wall = time.time() - start
    rows = (
        [json.loads(line) for line in open(os.environ["DATAGEN_ATTEMPTS"])]
        if os.path.exists(os.environ["DATAGEN_ATTEMPTS"])
        else []
    )
    native = [r for r in rows if r["success"]]
    summary = {
        "family": args.family,
        "successes": successes,
        "rounds": rnd,
        "wall_s": wall,
        "dataset": args.dataset,
        "native_successes": len(native),
        "strict_passes": sum(bool(r.get("strict")) for r in native),
        "strict_only": args.strict_only,
        "long_tail": args.long_tail,
        "strict_hold": hold,
        "exclusion_set_size": len(excluded),
        "generated_houses_checked": checked,
    }
    (family_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
