"""FLUX 3 Action DROID backend that never compiles on a request.

The DiT is compiled per text length, and lengths come in buckets of 80 tokens. BFL's backend warms only the
80-token bucket, so the first longer task text recompiled three graphs inside a request (116.8 s on an H100).
Here every bucket up to `--max-text-tokens` is warmed before the port binds, and a longer task text is cut to
fit the largest warm bucket.

Run with BFL's interpreter:
  python -P flux_backend.py --checkpoint black-forest-labs/flux-3-action-droid --revision <commit> \
      --subfolder variants/sd-fp8r [--port 9000] [--max-text-tokens 240]

Profile a served run (default off): FLUX_PROFILE_CALLS=40 FLUX_PROFILE_DIR=outputs/prof python -P flux_backend.py ...
traces calls 4..43 after warm-up; then `python experiments/profile_summary.py outputs/prof`.

Attention backend (default off): FLUX_SDPA=cudnn puts cuDNN attention first in torch's SDPA priority order (flash, memory-efficient
and math stay as fallbacks); FLUX_SDPA=efficient does the same with the memory-efficient kernel. The fp8r DiT calls
`F.scaled_dot_product_attention` directly, and the choice is made while the graphs compile, so it is set before the model loads.

Steps per task family (default off): FLUX_STEPS_BY_FAMILY=open:1,close:1 runs those families at that many sampler steps and
the rest at FLUX_STEPS. The step count only sets the solver's loop length over a DiT call whose captured graphs depend on the
text bucket, so no extra warm-up is needed.

Call-time floor (default off; a local-gate knob, never set in an image): FLUX_CALL_FLOOR_S=<s> makes every request take at
least that long. The platform serves about 12 sessions on one slice, where a gd call takes 3.7-7.8 s against 0.2 s on
an idle H100; a lever that depends on call delay is gated at the platform's delay by pinning it here. The pad is per call,
so it models that delay only with one session per server (the local gate's setup); queued sessions would add up.
"""

import argparse
import copy
import dataclasses
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from flux_action.models.text_encoder import TEXT_PAD_MULTIPLE, padded_text_token_count
from flux_action.serving import robolab

sys.path.insert(0, str(Path(__file__).resolve().parent))  # `python -P` leaves the script's directory off the path
from task_family import FAMILY_PATTERNS, task_family  # noqa: E402

log = logging.getLogger('flux_backend')


def _call_floor() -> float:
    raw = os.environ.get('FLUX_CALL_FLOOR_S', '')
    if not raw:
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        value = float('nan')
    if not np.isfinite(value) or value <= 0:
        raise SystemExit(f'FLUX_CALL_FLOOR_S={raw!r}: want a finite number of seconds > 0')
    return value


CALL_FLOOR_S = _call_floor()


class TextClipper:
    """Counts a task text's tokens as the encoder does (chat template included) and cuts it to a budget."""

    def __init__(self, processor, max_tokens: int):
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.max_tokens = max_tokens

    def tokens(self, text: str) -> int:
        formatted = self.processor.apply_chat_template(
            [{'role': 'user', 'content': text}], tokenize=False, add_generation_prompt=True
        )
        return len(self.tokenizer(formatted, padding=False)['input_ids'])

    def bucket(self, text: str) -> int:
        return padded_text_token_count(self.tokens(text), TEXT_PAD_MULTIPLE, 1 << 30)

    def clip(self, text: str) -> str:
        excess = self.tokens(text) - self.max_tokens
        if excess <= 0:
            return text
        ids = self.tokenizer(text, add_special_tokens=False)['input_ids']
        keep = max(0, len(ids) - excess)
        # Decoding and re-encoding can merge or split tokens at the cut, so shrink until it fits.
        while True:
            clipped = self.tokenizer.decode(ids[:keep], skip_special_tokens=True)
            if keep == 0 or self.tokens(clipped) <= self.max_tokens:
                return clipped
            keep -= 1

    def text_in_bucket(self, bucket: int) -> str:
        """A task text that pads to exactly `bucket` tokens."""
        words = 'pick up the red block and place it in the green bowl'.split()
        text = 'pick up the block.'
        while self.bucket(text) < bucket:
            text = f'{text[:-1]} {words[len(text.split()) % len(words)]}.'
        assert self.bucket(text) == bucket, f'no text lands in the {bucket}-token bucket'
        return text


SDPA_ORDERS = {
    'cudnn': ('CUDNN_ATTENTION', 'FLASH_ATTENTION', 'EFFICIENT_ATTENTION', 'MATH'),
    'efficient': ('EFFICIENT_ATTENTION', 'FLASH_ATTENTION', 'CUDNN_ATTENTION', 'MATH'),
}


def apply_sdpa(mode: str) -> None:
    """Make `mode` the first SDPA backend for the rest of the process; '' keeps torch's default order."""
    if not mode:
        return
    from torch.nn.attention import SDPBackend, sdpa_kernel

    order = [getattr(SDPBackend, name) for name in SDPA_ORDERS[mode]]
    sdpa_kernel(order, set_priority=True).__enter__()  # never exited: the order holds until the process ends
    log.info('SDPA priority order: %s', ' > '.join(SDPA_ORDERS[mode]))


STAGES = ('decode', 'vae_encode', 'text_encode', 'dit_sample')  # 'other' (pad, flip, copy to host) is the remainder


class CallProfiler:
    """Splits `infer` wall time by stage and traces `calls` consecutive calls with torch.profiler.

    flux-action is not edited: the stages are the module functions and policy methods that `infer` already calls, replaced
    on the instances. Inside the window each stage is bracketed by a device sync, because CUDA launches return at once and
    the wait would otherwise land in whichever stage syncs next; that sync serialises CPU and GPU a little, so stage means
    read as "no overlap" times. Outside the window the wrappers pass straight through.
    """

    def __init__(self, adapter, calls: int, out_dir: str, skip: int = 3):
        self.calls, self.out_dir, self.skip = (
            calls,
            Path(out_dir),
            skip,
        )  # skip: first calls still settle allocator/graphs
        self.seen, self.rows, self.cur, self.prof, self.last_end = 0, [], None, None, None
        policy = adapter.policy
        robolab.observation_image = self._timed('decode', robolab.observation_image)
        robolab.observation_state = self._timed('decode', robolab.observation_state)
        policy._encode_canvas = self._timed('vae_encode', policy._encode_canvas)
        policy._context = self._timed('text_encode', policy._context)
        policy._sample = self._timed('dit_sample', policy._sample)

    @staticmethod
    def _sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def _timed(self, stage, fn):
        def wrapper(*args, **kwargs):
            if self.cur is None:
                return fn(*args, **kwargs)
            self._sync()
            text_before, started = self.cur['text_encode'], time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                self._sync()
                spent = time.perf_counter() - started
                if stage == 'dit_sample':  # the caption context is fetched inside _sample
                    spent -= self.cur['text_encode'] - text_before
                self.cur[stage] += spent

        return wrapper

    def call(self, fn, *args, **kwargs):
        self.seen += 1
        if self.seen <= self.skip or len(self.rows) >= self.calls:
            result = fn(*args, **kwargs)
            if self.seen == self.skip:  # starting here keeps the profiler's own warm-up out of the first measured call
                self.prof = torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                    record_shapes=False,
                    with_stack=False,
                )
                self.prof.start()
            return result
        started = time.perf_counter()
        idle = None if self.last_end is None else started - self.last_end
        self.cur = dict.fromkeys(STAGES, 0.0)
        try:
            return fn(*args, **kwargs)
        finally:
            self._sync()
            total = time.perf_counter() - started
            row = {'idle': idle, 'total': total, **self.cur, 'other': total - sum(self.cur.values())}
            self.cur = None
            self.rows.append(row)
            self.last_end = time.perf_counter()
            if len(self.rows) == self.calls:
                self.finish()

    def finish(self):
        self.prof.stop()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.prof.export_chrome_trace(str(self.out_dir / 'trace.json'))
        events = self.prof.key_averages()
        tables = [events.table(sort_by=key, row_limit=40) for key in ('cuda_time_total', 'cpu_time_total')]
        (self.out_dir / 'tables.txt').write_text('\n\n'.join(tables))
        (self.out_dir / 'stages.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in self.rows))
        log.info('profiled %d calls into %s', len(self.rows), self.out_dir)


class StageTrace:
    """FLUX_TRACE=1: per-stage wall-time means, logged every 100 calls (default off, no cost when off)."""

    def __init__(self):
        self.sums, self.counts = {}, {}

    def add(self, name: str, seconds: float) -> None:
        self.sums[name] = self.sums.get(name, 0.0) + seconds
        self.counts[name] = self.counts.get(name, 0) + 1
        if name == 'backend_infer' and self.counts[name] % 100 == 0:
            log.info('trace ms/call: %s', {k: round(1000 * v / self.counts[k], 1) for k, v in self.sums.items()})


TRACE = StageTrace()


class ClippedPolicy(robolab.RoboLabPolicy):
    def __init__(
        self,
        policy,
        clipper: TextClipper,
        seed_base: int = 0,
        profiler_args: tuple | None = None,
        steps_by_family: dict[str, int] | None = None,
    ):
        super().__init__(policy, seed_base=seed_base)
        self.clipper = clipper
        self.profiler = CallProfiler(self, *profiler_args) if profiler_args else None
        self.steps_by_family = steps_by_family or {}
        # One adapter per other step count. Its policy is a shallow copy that shares the DiT, its captured graphs and the
        # caption caches and owns only its config, so a request never changes what a concurrent one reads.
        self.step_adapters, self._steps_logged = {}, set()
        for n in set(self.steps_by_family.values()) - {policy.config.num_inference_steps}:
            view = copy.copy(policy)
            view.config = dataclasses.replace(policy.config, num_inference_steps=n)
            self.step_adapters[n] = robolab.RoboLabPolicy(view, seed_base=seed_base)

    def infer(self, obs, *, seed=None):
        if CALL_FLOOR_S:
            started = time.perf_counter()
            out = self._traced_infer(obs, seed=seed)
            time.sleep(max(0.0, CALL_FLOOR_S - (time.perf_counter() - started)))
            return out
        return self._traced_infer(obs, seed=seed)

    def _traced_infer(self, obs, *, seed=None):
        if os.environ.get('FLUX_TRACE') != '1':
            return self._infer(obs, seed=seed)
        started = time.perf_counter()
        try:
            return self._infer(obs, seed=seed)
        finally:
            TRACE.add('backend_infer', time.perf_counter() - started)

    def _infer(self, obs, *, seed=None):
        if os.environ.get('FLUX_EXTERIOR_2') == 'left':
            obs = left_view_twice(obs)
        prompt = str(obs.get('prompt', '') or '')
        clipped = self.clipper.clip(prompt)
        if clipped != prompt:
            log.warning('task text cut from %d to %d tokens', self.clipper.tokens(prompt), self.clipper.tokens(clipped))
            obs = {**obs, 'prompt': clipped}
        call = super().infer
        if self.steps_by_family:
            family = task_family(prompt)
            adapter = self.step_adapters.get(self.steps_by_family.get(family))
            if adapter is not None:
                call = adapter.infer
                self.queries += 1  # the seed sequence is the same whichever adapter serves the call
                seed = self.seed_base + self.queries if seed is None else seed
            steps = (adapter or self).policy.config.num_inference_steps
            if (family, steps) not in self._steps_logged:
                self._steps_logged.add((family, steps))
                log.info('first request of family %s runs %d sampler steps', family, steps)
        out = self.profiler.call(call, obs, seed=seed) if self.profiler is not None else call(obs, seed=seed)
        snap = os.environ.get('FLUX_GRIP_SNAP')
        if snap:
            low, high = (float(x) for x in snap.split(','))
            grip = float(np.asarray(obs['observation/gripper_position'], dtype=np.float32).reshape(-1)[-1])
            out = {**out, 'action': snap_gripper(out['action'], grip, low, high)}
        return out


def parse_steps_by_family(spec: str) -> dict[str, int]:
    """FLUX_STEPS_BY_FAMILY=open:1,close:1: sampler steps per task family (default off; others keep FLUX_STEPS)."""
    steps = {}
    for item in filter(None, spec.split(',')):
        family, _, n = item.partition(':')
        assert family in FAMILY_PATTERNS and family not in steps and n.isascii() and n.isdigit() and int(n) >= 1, (
            f'FLUX_STEPS_BY_FAMILY={spec}: want family:steps pairs, a family once from {sorted(FAMILY_PATTERNS)}, steps >= 1'
        )
        steps[family] = int(n)
    return steps


def snap_gripper(actions: np.ndarray, observed: float, low: float, high: float) -> np.ndarray:
    """FLUX_GRIP_SNAP=low,high: the chunk's gripper column becomes 0 or 1 with hysteresis (default off).

    Failed local pick episodes held the commanded closure between 0.2 and 0.5 twice as long as successes, and some
    peaked at 0.45-0.56, so the fingers half-closed over the object. Starting from the observed gripper, a step closes
    once the command reaches `high` and opens once it falls to `low`.
    """
    closed = observed >= 0.5
    column = actions[:, -1].copy()
    for i, value in enumerate(column):
        closed = value >= high if not closed else value > low
        column[i] = 1.0 if closed else 0.0
    return np.concatenate([actions[:, :-1], column[:, None]], axis=1).astype(actions.dtype)


def left_view_twice(obs):
    """FLUX_EXTERIOR_2=left: the first exterior view also fills the second's slot (default off).

    Requests carry either the three views or the composite with the two exteriors side by side below the wrist view.
    """
    # The composite wins when both forms are present, as in robolab.observation_image.
    if robolab.IMAGE_KEY in obs:
        image = np.array(obs[robolab.IMAGE_KEY], copy=True)
        # The wrist view fills the top two thirds; the exteriors share the bottom third at half resolution.
        top, width = image.shape[0] - image.shape[0] // 3, image.shape[1] // 2
        image[top:, width:] = image[top:, :width]
        return {**obs, robolab.IMAGE_KEY: image}
    left, right = robolab.VIEW_KEYS[1], robolab.VIEW_KEYS[2]
    return {**obs, right: obs[left]}


def warm_buckets(policy, clipper: TextClipper) -> dict[int, float]:
    """One request per text bucket, through the path serving uses; seconds per bucket."""
    image = torch.zeros((*robolab.COMPOSITE_HW, 3), dtype=torch.uint8)
    state = torch.zeros(policy.config.action_dim, dtype=torch.float32)
    seconds = {}
    for bucket in range(TEXT_PAD_MULTIPLE, clipper.max_tokens + 1, TEXT_PAD_MULTIPLE):
        text = clipper.text_in_bucket(bucket)
        for _ in range(2):  # the second request runs the captured graphs once more after compilation
            started = time.perf_counter()
            policy.predict_from_composite(image, state, text, seed=0)
            torch.cuda.synchronize()
        # String keys: the session server's msgpack reader refuses integer map keys.
        seconds[str(bucket)] = round(time.perf_counter() - started, 3)
        log.info('text bucket %d warm, last request %.3f s', bucket, seconds[str(bucket)])
    policy.reset()
    return seconds


def load_policy(checkpoint: str, revision: str | None, subfolder: str | None):
    """Load the serving policy on the GPU; FLUX_TEXT_ENCODER picks where the 8.9 GB text encoder lives.

    gpu (default): resident on the card. offload: on the CPU, visiting the card to encode a caption that is not cached
    yet (a task text is fixed per episode, so that is once per episode; the card briefly holds the encoder).
    cpu: never on the card, captions encode on the CPU; the encoded context is cached per text as in the other modes.
    """
    mode = os.environ.get('FLUX_TEXT_ENCODER', 'gpu')
    assert mode in ('gpu', 'offload', 'cpu'), f'FLUX_TEXT_ENCODER={mode!r}: want gpu, offload or cpu'
    if mode == 'cpu':
        # The policy's visit to the card (including the package's own warm-up request) becomes a no-op, so the encoder
        # never reaches the card, not even at start; the encoded contexts move to the card as usual.
        from flux_action.models.text_encoder import Qwen3VLEmbedder

        Qwen3VLEmbedder.to = lambda self, *a, **k: self
    # The encoder waits on the CPU while the DiT packs: the packing peak would overflow a 24 GB slice.
    policy = robolab.load_serving_policy(
        checkpoint,
        revision=revision,
        subfolder=subfolder,
        device='cuda',
        dtype='bfloat16',
        offload_text_encoder=True,
    )
    if mode == 'gpu':
        policy.set_text_encoder_offload(False)
    return policy


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--checkpoint', required=True, help='a Hugging Face repository id or a local directory')
    parser.add_argument('--revision', help='the repository commit')
    parser.add_argument('--subfolder', help='the policy package in the repository, e.g. variants/sd-fp8r')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=9000)
    parser.add_argument('--max-text-tokens', type=int, default=3 * TEXT_PAD_MULTIPLE)
    args = parser.parse_args(argv)
    assert args.max_text_tokens % TEXT_PAD_MULTIPLE == 0, 'the budget must end on a bucket'
    # A malformed value would otherwise pass the warm-up and fail every request.
    if snap := os.environ.get('FLUX_GRIP_SNAP'):
        low, high = (float(x) for x in snap.split(','))
        assert 0 <= low <= high <= 1, f'FLUX_GRIP_SNAP={snap}: want low,high in [0, 1]'
    steps_by_family = parse_steps_by_family(os.environ.get('FLUX_STEPS_BY_FAMILY', ''))
    # The profiler and the trace wrap the one policy instance, which the per-family copies would bypass.
    assert not (steps_by_family and (os.environ.get('FLUX_TRACE') == '1' or int(os.environ.get('FLUX_PROFILE_CALLS', '0')))), (
        'FLUX_STEPS_BY_FAMILY cannot be combined with FLUX_TRACE or FLUX_PROFILE_CALLS'
    )
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(levelname)s %(message)s')

    apply_sdpa(os.environ.get('FLUX_SDPA', ''))
    if frames := os.environ.get('FLUX_VIDEO_FRAMES', ''):
        from video_frames import apply_video_frames

        apply_video_frames(
            int(frames),
            idx=[int(i) for i in os.environ['FLUX_VIDEO_FRAME_IDX'].split(',')] if os.environ.get('FLUX_VIDEO_FRAME_IDX') else None,
            pool=int(os.environ.get('FLUX_VIDEO_POOL', '1')),
        )
        log.info('predicted video latent frames: %s', frames)
    # Without a first capture, the warm-up fails on an inplace update as it captures the DiT's CUDA graph.
    first_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(first_graph):
        torch.zeros(1, device='cuda')

    policy = load_policy(args.checkpoint, args.revision, args.subfolder)
    # FLUX_GUIDANCE=g sets both guidance scales (1 = no CFG), FLUX_STEPS=n the sampler steps; unset keeps the package's own.
    if os.environ.get('FLUX_GUIDANCE') or os.environ.get('FLUX_STEPS'):
        g, n = os.environ.get('FLUX_GUIDANCE'), os.environ.get('FLUX_STEPS')
        policy.config = dataclasses.replace(
            policy.config,
            **({'guidance_scale': float(g), 'guidance_scale_action': float(g)} if g else {}),
            **({'num_inference_steps': int(n)} if n else {}),
        )
        log.info('sampling override: guidance %s, steps %s', g, n)
    if CALL_FLOOR_S:
        log.warning('call-time floor %.3f s: every request is padded to it (a local-gate knob)', CALL_FLOOR_S)
    clipper = TextClipper(policy.text_encoder.processor, args.max_text_tokens)
    if os.environ.get('FLUX_TRACE') == '1':
        predict = policy.predict_from_composite

        def traced_predict(*a, **k):
            started = time.perf_counter()
            result = predict(*a, **k)
            torch.cuda.current_stream().synchronize()
            TRACE.add('predict_from_composite', time.perf_counter() - started)
            return result

        policy.predict_from_composite = traced_predict
    warm = warm_buckets(policy, clipper)
    if os.environ.get('FLUX_EMPTY_CACHE') == '1':
        torch.cuda.empty_cache()  # returns the warm-up's cached blocks to the driver; graph pools stay
    # The allocator's peak leaves out the CUDA context and library workspaces; the card's used memory includes them.
    free, total = torch.cuda.mem_get_info()
    log.info(
        'after warm-up: allocator peak reserved %.0f MiB, card used %.0f MiB',
        torch.cuda.max_memory_reserved() / 2**20,
        (total - free) / 2**20,
    )
    metadata = {
        'checkpoint': args.checkpoint,
        'revision': args.revision,
        'subfolder': args.subfolder,
        'serving_setup': policy.serving_setup,
        'max_text_tokens': args.max_text_tokens,
        'warm_buckets_s': warm,
    }
    # An open port tells the session server that the model can serve, so it binds only after every warm-up.
    # Each call's noise seed is seed_base plus the server's call count, so another base gives another noise draw
    # for the same episodes (the noise-sensitivity study); the default keeps the stock sequence.
    seed_base = int(os.environ.get('FLUX_SEED_BASE', '0'))
    calls = int(os.environ.get('FLUX_PROFILE_CALLS', '0'))
    profiler_args = (calls, os.environ.get('FLUX_PROFILE_DIR', 'flux_profile')) if calls else None
    robolab.serve(
        ClippedPolicy(policy, clipper, seed_base, profiler_args, steps_by_family), host=args.host, port=args.port, metadata=metadata
    )


if __name__ == '__main__':
    main()
