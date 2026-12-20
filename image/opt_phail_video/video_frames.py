"""Fewer predicted-video latent frames in the DiT's joint sequence (default off; FLUX_VIDEO_FRAMES=k in flux_backend.py).

The DROID policy denoises 8 future latent frames of 340 tokens each (2720 tokens) next to the 340 observation tokens, the
32 action tokens and the task text, and only the action output is used. At one sampler step the video tokens are pure
noise plus a learned scratchpad, so the call's cost is mostly attention and GEMM rows spent on them. `flux_action`
sizes that block as `latent_frames(window_frames) - 1` in `FluxActionPolicy._sample`; this shim makes the same expression
return `k` while leaving every other use of `latent_frames` alone. A smaller k changes the actions: it needs the
real-window action-error guard (experiments/oracle_action_error.py) before it is served.
"""

import torch
from flux_action import policy
from flux_action.processing import packing


def apply_video_frames(k: int, window_frames: int = 33, idx: list[int] | None = None, pool: int = 1) -> None:
    """idx: which of the 8 latent frames (1..8) the k kept tokens stand for (default the first k, as stock keeps them
    all); pool: spatial stride of the predicted-video token grid, with position ids scaled to match."""
    assert k >= 1, f'FLUX_VIDEO_FRAMES={k}: want at least 1 predicted latent frame'
    assert idx is None or len(idx) == k, f'FLUX_VIDEO_FRAME_IDX={idx}: want {k} frame indices'
    original = packing.latent_frames
    original_ids = packing.video_time_ids
    batched_prc_vid = policy.batched_prc_vid

    def video_time_ids(n_latent, first_latent, batch, *, fps=packing.FPS, **kwargs):
        if idx is not None and (n_latent, first_latent, batch) == (k, 1, 1):
            return packing.times_to_ids(torch.tensor([idx]).float() * packing.TEMPORAL_DOWNSAMPLE / fps)
        return original_ids(n_latent, first_latent, batch, fps=fps, **kwargs)

    def prc_vid(x, t_coord=None, l_coord=None):
        if pool > 1 and x.shape[2] == k and t_coord is not None and int(t_coord[0, 0]) > 0:
            x = x[..., ::pool, ::pool]  # the noise block only: the observation latent has t_coord 0
            tokens, ids = batched_prc_vid(x, t_coord, l_coord)
            ids[..., 1:3] *= pool
            return tokens, ids
        return batched_prc_vid(x, t_coord, l_coord)

    def latent_frames(num_frames, *args, **kwargs):
        if num_frames == window_frames and not args and not kwargs:
            return k + 1  # `_sample` subtracts the one observation frame
        return original(num_frames, *args, **kwargs)

    packing.latent_frames = latent_frames
    packing.video_time_ids = video_time_ids
    policy.batched_prc_vid = prc_vid
