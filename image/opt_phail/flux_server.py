"""Positronic's FLUX 3 Action session server, with `flux_backend.py` as its backend.

Run with positronic's interpreter; FLUX_BACKEND_SCRIPT=<path> replaces the backend script. The arguments are those of `positronic.vendors.flux3_action.server`:
  python -P flux_server.py droid_3cam --model.flux_python=<BFL's python> \
      --model.checkpoint=black-forest-labs/flux-3-action-droid --model.revision=<commit> \
      --model.subfolder=variants/sd-fp8r
"""

import copy
import logging
import os
from pathlib import Path

import configuronic as cfn
from pimm.logging import init_logging
from positronic import keys
from positronic.policy.codecs import Codec
from positronic.vendors.flux3_action import codecs as flux_codecs
from positronic.vendors.flux3_action import server

# FLUX_BACKEND_SCRIPT swaps the backend, e.g. a variant that confines it to part of the card.
server.BACKEND_SCRIPT = Path(os.environ.get('FLUX_BACKEND_SCRIPT') or Path(__file__).with_name('flux_backend.py')).resolve()

class ExteriorFallback(Codec):
    """Encodes with `codec`, filling an absent `image.exterior_2` with `image.exterior`, as positronic's `droid` does.

    The real DROID rig sends one exterior camera and `droid_3cam` raises on the missing view. An observation with both
    exteriors passes through untouched. Each session logs its first fill.
    """

    def __init__(self, codec: Codec):
        self._codec, self._logged = codec, False

    def wrap(self, function):
        return super(ExteriorFallback, copy.copy(self)).wrap(function)  # the copy holds the session's log flag

    def encode(self, data: dict) -> dict:
        if keys.EXTERIOR_IMAGE_2 not in data and keys.EXTERIOR_IMAGE in data:
            if not self._logged:
                logging.getLogger(__name__).warning('%s absent; serving %s in both exterior slots', keys.EXTERIOR_IMAGE_2, keys.EXTERIOR_IMAGE)
                self._logged = True
            data = {**data, keys.EXTERIOR_IMAGE_2: data[keys.EXTERIOR_IMAGE]}
        return self._codec.encode(data)

    def decode(self, data):
        return self._codec.decode(data)

    @property
    def meta(self) -> dict:
        return self._codec.meta


server.COMMANDS['droid_3cam'] = server.serve.override(
    model=server.flux3_action_model,
    pipeline=server.pipeline.override(codec=cfn.Config(ExteriorFallback, codec=flux_codecs.droid_3cam)),
)

# FLUX_LEAD and FLUX_HORIZON set the chunk schedule the client receives (default off: positronic's own, which requests
# the next chunk when the current one ends, so the arm holds still for the whole call, and plays every chunk whole).
# FLUX_LEAD=<seconds> requests that long before the chunk ends; FLUX_LEAD=mean:<cap> or max:<cap> uses the episode's
# last 5 call delays, capped in seconds. With a lead, each chunk is placed at its observation's time, as positronic's
# RTCSchedule does, so the actions that elapsed during the call are skipped; ChunkedSchedule would instead start it
# after the old chunk, late by the lead. FLUX_HORIZON=<seconds> drops each chunk's commands past that time, counted
# from the chunk's start: with a lead that start is the observation, so a chunk plays for the horizon minus the call.
# FLUX_REQUEST_AFTER_S=<seconds> (needs a lead) requests the next chunk that long after the current chunk's start
# instead of shortly before its end, so a fresh chunk replaces the old one's tail (receding-horizon re-inference).
# All are parsed here, so a bad value fails before the backend loads.
_lead, _horizon = os.environ.get('FLUX_LEAD'), os.environ.get('FLUX_HORIZON')
_request_after = os.environ.get('FLUX_REQUEST_AFTER_S')
if _request_after and not _lead:
    # Without the observation-start merge a new chunk is queued after the old one, so an early request only adds delay.
    raise SystemExit('FLUX_REQUEST_AFTER_S needs FLUX_LEAD')
_schedule_spec = None
if _lead or _horizon:
    from math import isfinite

    from positronic.policy.processors import (
        ConstantDuration,
        DelayEstimate,
        InferenceSchedule,
        RequestTiming,
        TrajectoryMerge,
    )

    def _seconds(name: str, text: str, positive: bool) -> float:
        try:
            value = float(text)
        except ValueError:
            value = float('nan')
        if not isfinite(value) or value < 0 or (positive and value == 0):
            raise SystemExit(f'{name}={text!r}: want finite seconds {"> 0" if positive else ">= 0"}')
        return value

    _kind, _, _cap = (_lead or '').partition(':')
    if _kind in ('mean', 'max'):
        _estimate = getattr(DelayEstimate, _kind)(last=5, max_sec=_seconds(f'FLUX_LEAD={_lead!r} cap', _cap, positive=True))
    else:
        _estimate = ConstantDuration(_seconds('FLUX_LEAD', _lead, positive=True) if _lead else 0.0)
    _merge = TrajectoryMerge(
        TrajectoryMerge.Start.OBSERVATION if _lead else TrajectoryMerge.Start.AFTER_PREVIOUS,
        _seconds('FLUX_HORIZON', _horizon, positive=True) if _horizon else None,
    )

    _timing = (
        RequestTiming.after_start(_seconds('FLUX_REQUEST_AFTER_S', _request_after, positive=True))
        if _request_after
        else RequestTiming.before_end()
    )

    def _schedule(fps: float) -> InferenceSchedule:
        return InferenceSchedule(fps, request_timing=_timing, merge=_merge, latency_estimate=_estimate)

    server.ChunkedSchedule = _schedule
    # The pipeline must pick up the rebinding at call time; a positronic bump that binds the name early would
    # silently serve the default schedule under a lead/horizon label.
    def _find_schedule(obj, depth=0):
        if isinstance(obj, InferenceSchedule):
            return obj
        if depth < 6:
            for value in getattr(obj, '__dict__', {}).values():
                for item in value if isinstance(value, (list, tuple)) else [value]:
                    if found := _find_schedule(item, depth + 1):
                        return found
        return None

    _found = _find_schedule(server.pipeline(codec=server.codecs.droid))
    _schedule_spec = _found.to_spec() if _found else None
    assert _schedule_spec and _schedule_spec['args']['merge'] == _merge.to_spec(), 'FLUX_LEAD/FLUX_HORIZON not applied'
    assert _schedule_spec['args']['request_timing'] == _timing.to_spec(), 'FLUX_REQUEST_AFTER_S not applied'

if os.environ.get('FLUX_TRACE') == '1':
    # Time of the hop to the backend process as the session server sees it (default off).
    import logging
    import time

    _call = server.Flux3ActionModel.__call__
    import threading

    _stats = {'n': 0, 'sum': 0.0, 'max': 0.0, 'over15': 0}
    _lock = threading.Lock()

    def _traced_call(self, obs, *, session_id):
        started = time.perf_counter()
        try:
            return _call(self, obs, session_id=session_id)
        finally:
            took = time.perf_counter() - started
            log = logging.getLogger('flux_trace')
            with _lock:
                _stats['n'] += 1
                _stats['sum'] += took
                _stats['max'] = max(_stats['max'], took)
                _stats['over15'] += took > 15.0
                n, mean, peak, over = _stats['n'], _stats['sum'] / _stats['n'], _stats['max'], _stats['over15']
            # Each slow call on its own line: a periodic summary would miss the calls after its last print.
            if took > 15.0:
                log.warning('call over 15 s: %.1f ms (session %s)', 1000 * took, session_id)
            if n % 100 == 0:
                log.info('model call (backend hop) ms/call: %.1f max %.1f over_15s %d n %d', 1000 * mean, 1000 * peak, over, n)

    server.Flux3ActionModel.__call__ = _traced_call

if __name__ == '__main__':
    init_logging()
    if _schedule_spec:
        import logging

        logging.getLogger('flux_server').info('chunk schedule override: %s', _schedule_spec['args'])
    cfn.cli(server.COMMANDS)
