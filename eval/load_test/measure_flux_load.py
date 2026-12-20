"""Per-call latency of a served policy under the platform's load: concurrent sessions, a new task text on each call.

Run with the interpreter of the positronic environment, against a server that is already up:
    python eval/load_test/measure_flux_load.py --port 8100 --sessions 12 --calls 90 --out load.json
"""

import argparse
import contextlib
import itertools
import json
import random
import signal
import sys
import threading
import time

import numpy as np
from positronic_wire import registry
from positronic_wire.wire import SESSION_PATH, HostPortAddress

from positronic import keys
from positronic.offboard.client import InferenceClient

VIEW_HW = (360, 640)
# One chunk of 32 actions at 15 Hz: the time a session plays before it asks again.
CHUNK_PLAY_S = 32 / 15
# Connecting every session takes seconds; a longer wait means one of them is stuck.
START_GATE_TIMEOUT_S = 300

OBJECTS = [
    "bottle",
    "mug",
    "banana",
    "apple",
    "red block",
    "blue cube",
    "spoon",
    "bowl",
    "tennis ball",
    "marker",
    "sponge",
    "can of soda",
    "toy car",
    "orange",
    "cup",
    "stuffed animal",
    "pepper",
    "egg",
    "remote",
    "book",
]
PLACES = [
    "the bowl",
    "the plate",
    "the drawer",
    "the basket",
    "the box",
    "the tray",
    "the shelf",
    "the sink",
    "the left side of the table",
    "the green mat",
    "the pan",
    "the bin",
]
VERBS = ["pick up the {o} and place it in {p}", "put the {o} on {p}", "move the {o} to {p}", "pick the {o}"]
LONG_TAIL = (
    " Be careful not to knock over anything else on the table, approach slowly from above, and keep the gripper"
    " level while you carry it, then release it gently once it is resting there and move the arm back to its"
    " starting pose so that the next task can begin without any delay at all."
)


LONG_TAIL_REPEATS = (2, 3, 5)  # about 134, 193 and 310 tokens: the 160 and 240 buckets, then past a 240 cap


def prompts(long_every: int, seed: int):
    """Distinct task texts; every `long_every`-th one is long, cycling through `LONG_TAIL_REPEATS` tails."""
    rng = random.Random(seed)
    combos = [(v, o, p) for v in VERBS for o in OBJECTS for p in PLACES]
    rng.shuffle(combos)
    for index, (verb, obj, place) in enumerate(itertools.cycle(combos)):
        text = verb.format(o=obj, p=place) + "."
        if long_every and index % long_every == long_every - 1:
            text += LONG_TAIL * LONG_TAIL_REPEATS[(index // long_every) % len(LONG_TAIL_REPEATS)]
        yield text


def observation(rng, prompt):
    return {
        keys.WRIST_IMAGE: rng.integers(0, 255, (*VIEW_HW, 3), dtype=np.uint8),
        keys.EXTERIOR_IMAGE: rng.integers(0, 255, (*VIEW_HW, 3), dtype=np.uint8),
        keys.EXTERIOR_IMAGE_2: rng.integers(0, 255, (*VIEW_HW, 3), dtype=np.uint8),
        keys.JOINTS: rng.normal(0, 0.3, 7),
        keys.GRIP: 0.0,
        keys.TASK: prompt,
    }


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive integer")
    return value


def run_session(client, index, calls, think_s, texts, lock, records, failures, start_gate, stop, episode_calls=1):
    rng = np.random.default_rng(index)
    session = None
    try:
        session = client.new_session()
        start_gate.wait(timeout=START_GATE_TIMEOUT_S)
        for call in range(calls):
            if stop.is_set():
                break
            # A platform episode keeps its text, and the policy caches the encoded text, so a new text per call
            # charges a text encode the platform pays once per episode.
            if call % episode_calls == 0:
                with lock:
                    prompt = next(texts)
            obs = observation(rng, prompt)
            started = time.perf_counter()
            session.infer(obs)
            elapsed = time.perf_counter() - started
            with lock:
                records.append(
                    {
                        "session": index,
                        "call": call,
                        "s": elapsed,
                        "prompt_chars": len(prompt),
                        "at": started,
                        "served": getattr(session, "served_timing", {}),
                    }
                )
            time.sleep(think_s)
    except Exception as error:
        # A session that never reaches the gate would hold the others at it for good.
        start_gate.abort()
        with lock:
            failures.append({"session": index, "error": f"{type(error).__name__}: {error}"})
    finally:
        if session is not None:
            with contextlib.suppress(Exception):
                session.close()


def summary(values):
    """Percentiles of the latencies in seconds; None when there are none."""
    if not len(values):
        return None
    values = np.asarray(values)
    return {
        "n": int(values.size),
        **{f"p{q}_s": round(float(np.percentile(values, q)), 3) for q in (50, 90, 99, 99.9)},
        "max_s": round(float(values.max()), 3),
        "over_15s": int((values > 15).sum()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--sessions", type=int, default=12)
    parser.add_argument("--calls", type=int, default=90, help="calls per session")
    parser.add_argument("--think-s", type=float, default=CHUNK_PLAY_S)
    parser.add_argument("--long-every", type=int, default=0, help="every n-th text is long; 0 keeps all short")
    parser.add_argument(
        "--episode-calls", type=positive_int, default=1, help="calls that share one text, as in an episode"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    client = InferenceClient(
        registry.client_wire("websocket"), HostPortAddress(args.host, args.port, SESSION_PATH, ""), infer_timeout=120.0
    )
    texts = prompts(args.long_every, args.seed)
    lock, records, failures = threading.Lock(), [], []
    start_gate = threading.Barrier(args.sessions)
    # SIGTERM ends every session after its current call, and the summary is still written: background load.
    stop = threading.Event()

    def on_term(*_):
        stop.set()
        start_gate.abort()  # sessions still waiting at the gate would not see `stop`

    signal.signal(signal.SIGTERM, on_term)
    threads = [
        threading.Thread(
            target=run_session,
            args=(
                client,
                i,
                args.calls,
                args.think_s,
                texts,
                lock,
                records,
                failures,
                start_gate,
                stop,
                args.episode_calls,
            ),
            daemon=True,
        )
        for i in range(args.sessions)
    ]
    started = time.perf_counter()
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        wall = time.perf_counter() - started
        latencies = [r["s"] for r in records]
        long_calls = [r["s"] for r in records if r["prompt_chars"] > 200]
        result = {
            "sessions": args.sessions,
            "failed_sessions": failures,
            "think_s": args.think_s,
            "long_every": args.long_every,
            "wall_s": round(wall, 1),
            "calls_per_s": round(len(records) / wall, 3),
            "all": summary(latencies),
            "first_call_per_session_s": sorted(round(r["s"], 2) for r in records if r["call"] == 0),
            "after_first_round": summary([r["s"] for r in records if r["call"] > 0]),
            "long_prompt_calls": summary(long_calls),
            "slowest": sorted(records, key=lambda r: -r["s"])[:10],
        }
        with open(args.out, "w") as handle:
            json.dump({**result, "records": records}, handle, indent=1, default=str)
        print(json.dumps(result, indent=1, default=str), flush=True)
    if failures:
        sys.exit(f"{len(failures)} of {args.sessions} sessions failed")


if __name__ == "__main__":
    main()
