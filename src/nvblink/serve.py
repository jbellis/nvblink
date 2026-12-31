"""Async OpenAI-compatible frontend for the nvblink Muse 1.5 Glimmer engine."""
import argparse
import asyncio
import contextlib
from collections import OrderedDict
from dataclasses import dataclass
import subprocess
import sys
import itertools
import json
import math
import os
import secrets
import shutil
import tempfile
import time
import uuid
from pathlib import Path

from aiohttp import web
from .glimmer_format import GlimmerFormat, GlimmerStreamParser, MODEL_DIR


def resolve_draft_model_dir(draft_model_dir, model_dir):
    if draft_model_dir:
        return str(draft_model_dir)
    candidate = Path(str(model_dir).rstrip('/') + '-assistant')
    return str(candidate) if candidate.is_dir() else None


def resolve_int4_model_dirs(model_dir, int4_model_dir='auto', int4_draft_model_dir=None, speculative=None):
    if int4_model_dir == 'none':
        return None, None
    if int4_model_dir != 'auto':
        draft = resolve_draft_model_dir(int4_draft_model_dir, int4_model_dir) if speculative != 'none' else None
        return str(int4_model_dir), draft
    path = Path(model_dir)
    if not path.name.endswith('-NVFP4'):
        return None, None
    candidate = path.with_name(path.name[:-6] + '-INT4')
    if not candidate.is_dir() or not (candidate / 'packed_quant_config.json').is_file():
        return None, None
    draft = resolve_draft_model_dir(int4_draft_model_dir, candidate) if speculative != 'none' else None
    return str(candidate), draft


class EngineClient:
    def __init__(self, socket):
        self.socket = str(socket)
        self.reader = self.writer = self.task = None
        self.ready = None
        self.queues = {}
        self.ids = itertools.count(1)
        self.stats_waiters = asyncio.Queue()
        self.lock = asyncio.Lock()

    @property
    def connected(self):
        return self.writer is not None and not self.writer.is_closing() and self.ready is not None

    async def connect(self):
        self.reader, self.writer = await asyncio.open_unix_connection(self.socket, limit=64 * 1024 * 1024)
        self.ready = json.loads(await self.reader.readline())
        if self.ready.get('type') != 'ready':
            raise ConnectionError('Engine did not send ready handshake')
        self.task = asyncio.create_task(self._read())
        return self.ready

    async def send(self, message):
        async with self.lock:
            if not self.connected:
                raise ConnectionError('Engine disconnected')
            self.writer.write((json.dumps(message, separators=(',', ':')) + '\n').encode())
            await self.writer.drain()

    async def _read(self):
        try:
            while line := await self.reader.readline():
                msg = json.loads(line)
                if msg.get('type') in ('stats', 'stats_resp'):
                    await self.stats_waiters.put(msg)
                elif msg.get('id') in self.queues:
                    await self.queues[msg['id']].put(msg)
        except (OSError, ValueError, asyncio.LimitOverrunError):
            pass
        finally:
            self.ready = None
            for queue in list(self.queues.values()):
                queue.put_nowait({'type': 'error', 'message': 'Engine disconnected'})
            self.stats_waiters.put_nowait({'type': 'error', 'message': 'Engine disconnected'})

    async def submit(self, **params):
        req_id = next(self.ids)
        queue = self.queues[req_id] = asyncio.Queue()
        try:
            await self.send({'cmd': 'submit', 'id': req_id, **params})
        except BaseException:
            self.queues.pop(req_id, None)
            raise
        return req_id, queue

    async def cancel(self, req_id):
        if self.connected:
            await self.send({'cmd': 'cancel', 'id': req_id})

    async def stats(self):
        async with self._stats_lock:
            await self.send({'cmd': 'stats'})
            result = await self.stats_waiters.get()
            if result.get('type') == 'error':
                raise ConnectionError(result['message'])
            return result

    async def close(self):
        if self.writer:
            self.writer.close()
            with contextlib.suppress(OSError):
                await self.writer.wait_closed()
        if self.task:
            await self.task

    _stats_lock = property(lambda self: self.__dict__.setdefault('_stats_lock_value', asyncio.Lock()))


DEFAULT_EXECUTABLE = Path(__file__).resolve().parents[2] / 'engine/build/nvblink_engine'


class _AppState:
    def __init__(self, engine, formatter):
        self.engine = engine
        self.formatter = formatter
        self.active = 0


STATE_KEY = web.AppKey('state', _AppState)


class EngineSubprocessManager:
    def __init__(self, model_dir=MODEL_DIR, tp=2, devices='1,3', max_batch=24, max_context=131072, prefill_chunk=2048, gpu_mem_util=0.88, cpu_kv_gb=32, cpu_tail_slots=128, tree_size=None, executable=DEFAULT_EXECUTABLE, timeout=180, gpu_reserve_gb=None, name=None, speed_weight=1.0, prefill_weight=None, decode_weight=None, soft_prompt_cap=None, disk_kv_dir=None, disk_kv_gb=0.0, disk_tail_slots=0, speculative=None, draft_model_dir=None, gamma=None, tp_split="auto", socket=None):
        self.tempdir = tempfile.TemporaryDirectory(prefix='nvblink-engine-')
        self.socket = str(socket or Path(self.tempdir.name) / 'engine.sock')
        self.args = [str(executable), '--serve', '--socket', self.socket, '--model-dir', str(model_dir), '--tp', str(tp), '--devices', str(devices), '--max-batch', str(max_batch), '--max-context', str(max_context), '--prefill-chunk', str(prefill_chunk), '--gpu-mem-util', str(gpu_mem_util), '--cpu-kv-gb', str(cpu_kv_gb), '--cpu-tail-slots', str(cpu_tail_slots)]
        if tp == 2:
            self.args += ['--tp-split', str(tp_split)]
        if tree_size is not None:
            self.args += ['--tree-size', str(tree_size)]
        if speculative is not None:
            self.args += ['--speculative', speculative]
        if draft_model_dir is not None:
            self.args += ['--draft-model-dir', str(draft_model_dir)]
        if gamma is not None:
            if not (1 <= gamma <= 15):
                raise ValueError(f'gamma must be between 1 and 15, got {gamma}')
            self.args += ['--dflash-n-draft', str(gamma)]
        if disk_kv_dir and (disk_kv_gb > 0 or disk_tail_slots > 0):
            self.args += ['--disk-kv-dir', str(disk_kv_dir), '--disk-kv-gb', str(disk_kv_gb), '--disk-tail-slots', str(disk_tail_slots)]
        if gpu_reserve_gb is not None:
            self.args += ['--gpu-reserve-gb', str(gpu_reserve_gb)]
        self.name = name
        self.speed_weight = speed_weight
        self.prefill_weight = speed_weight if prefill_weight is None else prefill_weight
        self.decode_weight = speed_weight if decode_weight is None else decode_weight
        self.soft_prompt_cap = soft_prompt_cap
        self.timeout = timeout
        self.process = None
        self.client = None

    async def start(self):
        # Inherit stderr so daemon diagnostics remain visible without pipe deadlocks.
        env = os.environ.copy()
        env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        self.process = await asyncio.create_subprocess_exec(*self.args, env=env)
        deadline = asyncio.get_running_loop().time() + self.timeout
        while asyncio.get_running_loop().time() < deadline:
            if self.process.returncode is not None:
                raise RuntimeError(f'Engine exited during startup: {self.process.returncode}; see stderr')
            try:
                client = EngineClient(self.socket)
                await asyncio.wait_for(client.connect(), timeout=max(0.01, deadline - asyncio.get_running_loop().time()))
                self.client = client
                return client
            except (FileNotFoundError, ConnectionRefusedError):
                await asyncio.sleep(.05)
        raise TimeoutError('Engine startup timed out; see stderr')

    async def close(self):
        if self.client:
            with contextlib.suppress(ConnectionError, OSError):
                await self.client.send({'cmd': 'shutdown'})
            await self.client.close()
        if self.process and self.process.returncode is None:
            self.process.terminate()
            try:
                await asyncio.wait_for(self.process.wait(), 5)
            except asyncio.TimeoutError:
                self.process.kill()
                await self.process.wait()
        self.tempdir.cleanup()



@dataclass
class ReplicaEndpoint:
    name: str
    client: EngineClient
    speed_weight: float = 1.0
    prefill_weight: float | None = None
    decode_weight: float | None = None
    soft_prompt_cap: int | None = None
    in_flight_reqs: int = 0
    in_flight_tokens: int = 0
    in_flight_prefill_tokens: float = 0.0
    sticky_work: float = 0.0
    sticky_agents: float = 0.0
    sticky_ts: float | None = None
    ahead_hold_ts: float | None = None

    prior_prefill_weight: float = 1.0
    prior_decode_weight: float = 1.0
    in_flight_prefill_reqs: int = 0
    in_flight_decode_reqs: int = 0
    prefill_busy_ts: float = 0.0
    ema_prefill_work: float = 0.0
    ema_prefill_busy_s: float = 0.0
    prefill_samples: int = 0
    decode_busy_ts: float = 0.0
    ema_decode_tokens: float = 0.0
    ema_decode_busy_s: float = 0.0
    decode_samples: int = 0
    obs_prefill_rate: float = 0.0
    obs_decode_rate: float = 0.0

    def __post_init__(self):
        if self.prefill_weight is None:
            self.prefill_weight = self.speed_weight
        if self.decode_weight is None:
            self.decode_weight = self.speed_weight
        self.prior_prefill_weight = self.prefill_weight
        self.prior_decode_weight = self.decode_weight


def block_hashes(tokens):
    result = []
    h = 0
    for i in range(0, len(tokens) - 31, 32):
        h = hash((h, tuple(tokens[i:i + 32])))
        result.append(h)
    return result


def _find_system_checkpoint_hash(tokens, hashes):
    limit = min(len(tokens), 8192)
    for i in range(limit):
        if tokens[i] == 200008:
            pos = ((i + 1) // 32) * 32
            if 64 <= pos <= len(tokens) - 64 and pos // 32 <= len(hashes):
                return hashes[pos // 32 - 1]
            return None
    return None


@dataclass
class _PendingCold:
    tokens: list[int]
    hashes: list[int]
    max_tokens: int
    require_max_tokens: bool
    sys_hash: int | None
    arrived_ts: float
    fut: asyncio.Future
    endpoint_idx: int | None = None
    committed_ts: float | None = None
    added_sticky_work: float = 0.0
    added_sticky_agent: float = 0.0


class ReplicaRouter:
    _AHEAD_HOLD_S = 1.0

    def __init__(self, endpoints, max_hashes=200000):
        self.endpoints = list(endpoints)
        if not self.endpoints or any(r.speed_weight <= 0 for r in self.endpoints):
            raise ValueError('Router needs replicas with positive weights')
        self.max_hashes = max_hashes
        self.hash_to_replicas = OrderedDict()
        self.sys_hash_to_replicas = OrderedDict()
        self._cold_queue: list[_PendingCold] = []
        self._hold_timer: asyncio.TimerHandle | None = None
        self._hold_deadline: float | None = None

    @property
    def connected(self):
        return [r for r in self.endpoints if r.client.connected]

    def _record_hash(self, h, replica_idx):
        replicas = self.hash_to_replicas.setdefault(h, set())
        replicas.add(replica_idx)
        self.hash_to_replicas.move_to_end(h)
        if len(self.hash_to_replicas) > self.max_hashes:
            self.hash_to_replicas.popitem(last=False)

    def _record_sys_hash(self, h, replica_idx):
        if h is None:
            return
        replicas = self.sys_hash_to_replicas.setdefault(h, set())
        replicas.add(replica_idx)
        self.sys_hash_to_replicas.move_to_end(h)
        if len(self.sys_hash_to_replicas) > 4096:
            self.sys_hash_to_replicas.popitem(last=False)

    def record_completion(self, endpoint, prompt_tokens, prompt_hashes, emitted_tokens):
        if not emitted_tokens:
            return
        try:
            idx = self.endpoints.index(endpoint)
        except ValueError:
            return
        h = prompt_hashes[-1] if prompt_hashes else 0
        tail = prompt_tokens[len(prompt_hashes) * 32:] + emitted_tokens
        last = None
        for i in range(0, len(tail) - 31, 32):
            h = hash((h, tuple(tail[i:i + 32])))
            last = h
        if last is not None:
            self._record_hash(last, idx)

    def _advance(self, endpoint, phase, now):
        ts_name = phase + '_busy_ts'
        last = getattr(endpoint, ts_name)
        work_name = 'ema_prefill_work' if phase == 'prefill' else 'ema_decode_tokens'
        busy_name = 'ema_' + phase + '_busy_s'
        if last:
            dt = max(0.0, now - last)
            decay = math.exp(-dt / 120.0)
            setattr(endpoint, work_name, getattr(endpoint, work_name) * decay)
            busy = getattr(endpoint, busy_name) * decay
            if getattr(endpoint, 'in_flight_' + phase + '_reqs'):
                busy += 120.0 * (1.0 - decay)
            setattr(endpoint, busy_name, busy)
        setattr(endpoint, ts_name, now)

    @staticmethod
    def _sticky_decay_factor(dt):
        return math.exp(-max(0.0, dt) / 180.0)

    def _sticky_decay(self, endpoint, now):
        if endpoint.sticky_ts is None:
            return 0.0
        return self._sticky_decay_factor(now - endpoint.sticky_ts)

    def _decay_sticky(self, endpoint, now):
        decay = self._sticky_decay(endpoint, now)
        if endpoint.sticky_ts is not None:
            endpoint.sticky_work *= decay
            endpoint.sticky_agents *= decay
        endpoint.sticky_ts = now

    def _decayed_sticky_work(self, endpoint, now):
        return endpoint.sticky_work * self._sticky_decay(endpoint, now)

    def _decayed_sticky_agents(self, endpoint, now):
        return endpoint.sticky_agents * self._sticky_decay(endpoint, now)

    def on_prefill_abort(self, endpoint, work, now=None):
        now = time.monotonic() if now is None else now
        endpoint.in_flight_prefill_tokens -= work
        self._advance(endpoint, 'prefill', now)
        endpoint.in_flight_prefill_reqs = max(0, endpoint.in_flight_prefill_reqs - 1)
        if endpoint.in_flight_prefill_reqs == 0:
            endpoint.in_flight_prefill_tokens = 0.0

    def on_prefill_start(self, endpoint):
        self._advance(endpoint, 'prefill', time.monotonic())
        endpoint.in_flight_prefill_reqs += 1

    def on_prefill_done(self, endpoint, uncached_work, uncached_tokens, rate=0.0):
        now = time.monotonic()
        self._advance(endpoint, 'prefill', now)
        endpoint.in_flight_prefill_reqs = max(0, endpoint.in_flight_prefill_reqs - 1)
        if endpoint.in_flight_prefill_reqs == 0:
            endpoint.in_flight_prefill_tokens = 0.0
        endpoint.ema_prefill_work += max(0.0, uncached_work)
        if rate > 0.0 and uncached_tokens >= 1024:
            endpoint.obs_prefill_rate = float(rate) if endpoint.obs_prefill_rate <= 0.0 else (0.7 * endpoint.obs_prefill_rate + 0.3 * float(rate))
        if uncached_tokens >= 1024:
            endpoint.prefill_samples += 1
        self._advance(endpoint, 'decode', now)
        endpoint.in_flight_decode_reqs += 1
        self._recompute_weights(now)
        self.pump_cold_queue()

    def on_decode_done(self, endpoint, completion_tokens, rate=0.0):
        now = time.monotonic()
        self._advance(endpoint, 'decode', now)
        endpoint.in_flight_decode_reqs = max(0, endpoint.in_flight_decode_reqs - 1)
        if completion_tokens > 0:
            endpoint.ema_decode_tokens += completion_tokens
        if rate > 0.0 and completion_tokens >= 32:
            endpoint.obs_decode_rate = float(rate) if endpoint.obs_decode_rate <= 0.0 else (0.7 * endpoint.obs_decode_rate + 0.3 * float(rate))
        if completion_tokens >= 16:
            endpoint.decode_samples += 1
        self._recompute_weights(now)
        self.pump_cold_queue()

    def _obs_rate(self, endpoint, phase, work):
        direct = getattr(endpoint, 'obs_' + phase + '_rate')
        if direct > 0.0:
            return direct
        busy = getattr(endpoint, 'ema_' + phase + '_busy_s')
        return getattr(endpoint, work) / busy if busy >= 2.0 else 0.0

    def _recompute_weights(self, now):
        for phase, work in (('prefill', 'ema_prefill_work'), ('decode', 'ema_decode_tokens')):
            ready = [(r, self._obs_rate(r, phase, work)) for r in self.endpoints if getattr(r, phase + '_samples') >= 4]
            ready = [(r, rate) for r, rate in ready if rate > 0.0]
            if len(ready) < 2:
                continue
            rate_by_ep = {id(r): rate for r, rate in ready}
            max_rate = max(rate_by_ep.values())
            max_ready_prior = max(getattr(r, 'prior_' + phase + '_weight') for r, _ in ready)
            weights = []
            for r in self.endpoints:
                prior = getattr(r, 'prior_' + phase + '_weight')
                value = prior
                if id(r) in rate_by_ep:
                    ratio = (rate_by_ep[id(r)] / max_rate) * max_ready_prior
                    ratio = max(.05, min(1.0, max(.25 * prior, min(2.5 * prior, ratio))))
                    alpha = min(.7, getattr(r, phase + '_samples') / 16.0)
                    value = (1 - alpha) * prior + alpha * ratio
                weights.append(value)
            scale = max(weights)
            for r, value in zip(self.endpoints, weights):
                setattr(r, phase + '_weight', max(.05, value / scale))

    def _prefill_rates(self, connected):
        base_rates = []
        max_samples = 0
        for _, r in connected:
            if r.prefill_samples >= 4:
                obs = self._obs_rate(r, 'prefill', 'ema_prefill_work')
                if obs > 0.0:
                    base_rates.append(obs / max(.15, r.prefill_weight))
                    max_samples = max(max_samples, r.prefill_samples)
        ref_base = 10000.0
        if base_rates:
            base_rates.sort()
            mid = len(base_rates) // 2
            med_base = base_rates[mid] if len(base_rates) % 2 else (base_rates[mid - 1] + base_rates[mid]) / 2.0
            clamped_base = max(2000.0, min(50000.0, med_base))
            alpha_base = min(.7, max_samples / 16.0)
            ref_base = (1.0 - alpha_base) * 10000.0 + alpha_base * clamped_base
        rates = {}
        for i, r in connected:
            prior = ref_base * r.prefill_weight
            rate = prior
            if r.prefill_samples >= 4:
                obs = self._obs_rate(r, 'prefill', 'ema_prefill_work')
                if obs > 0.0:
                    alpha = min(.7, r.prefill_samples / 16.0)
                    clamped = max(.35 * prior, min(3.0 * prior, obs))
                    rate = (1.0 - alpha) * prior + alpha * clamped
            rates[i] = max(500.0, rate)
        return rates

    def select(self, tokens, hashes, max_tokens=512, require_max_tokens=False, _pending_item=None):
        connected = [(i, r) for i, r in enumerate(self.endpoints)
                     if r.client.connected and len(tokens) < r.client.ready['max_context']]
        if not connected:
            raise ValueError('Prompt exceeds model context length')
        if require_max_tokens:
            ctx_fit = [(i, r) for i, r in connected
                       if len(tokens) + max_tokens <= r.client.ready['max_context']]
            if ctx_fit:
                connected = ctx_fit
            else:
                max_ctx = max(r.client.ready['max_context'] for _, r in connected)
                connected = [(i, r) for i, r in connected if r.client.ready['max_context'] >= max_ctx]
        need_kv = len(tokens) + (max_tokens if require_max_tokens else min(max_tokens, 512)) + 64
        fitting = [(i, r) for i, r in connected
                   if int((r.client.ready or {}).get('gpu_kv_tokens') or 1000000) * .88 >= need_kv]
        if fitting:
            connected = fitting
        else:
            # Fall back to the replica(s) with the largest GPU KV pool.
            max_kv = max(int((r.client.ready or {}).get('gpu_kv_tokens') or 0) for _, r in connected)
            connected = [(i, r) for i, r in connected
                         if int((r.client.ready or {}).get('gpu_kv_tokens') or 0) >= max_kv]
        matches = {i: 0 for i, _ in connected}
        remaining = set(matches)
        # Only prompt/completion endpoints are indexed, so shared system prefixes
        # never trigger false stickiness while true Turn 2+ continuations always match.
        for k in range(len(hashes) - 1, -1, -1):
            for i in self.hash_to_replicas.get(hashes[k], set()) & remaining:
                matches[i] = (k + 1) * 32
                remaining.remove(i)
            if not remaining:
                break
        now = time.monotonic()
        length = len(tokens)
        max_match = max(matches.values())
        has_warm_home = max_match >= 256
        prefill_rates = self._prefill_rates(connected)

        def score(item):
            i, r = item
            m = matches[i]
            uncached = max(32, length - m)
            est_work = uncached * (1.0 + length / 524288.0)
            capacity = int((r.client.ready or {}).get('gpu_kv_tokens') or 1000000)
            max_batch = max(1, int((r.client.ready or {}).get('max_batch') or 24))
            batch_scale = 24.0 / max_batch
            ttft_s = (max(0.0, r.in_flight_prefill_tokens) + est_work) / prefill_rates[i]
            active_n = min(r.in_flight_reqs, max_batch)
            queued_n = max(0, r.in_flight_reqs - max_batch)
            decode_s = (
                (active_n + 1) * 1.20 * batch_scale / r.decode_weight
                + queued_n * 3.0 * batch_scale / r.decode_weight
            )
            is_warm_here = m >= 256 and m >= max_match * .5
            sticky_s = 0.0
            if not is_warm_here:
                sticky_s = 0.50 * self._decayed_sticky_work(r, now)
            hysteresis_s = (min(8.0, 2.0 + max_match / 8192.0) * min(1.0, max_match / max(1, length))) if (has_warm_home and not is_warm_here) else 0.0
            kv_s = 0.0
            cap = r.soft_prompt_cap if r.soft_prompt_cap is not None else int(capacity * .55)
            if not is_warm_here and length > cap:
                kv_s += 8.0 * (length / max(1, cap)) ** 2
            kv_waves = (r.in_flight_tokens + length) / max(1, capacity)
            if kv_waves > .85:
                kv_s += 12.0 * (kv_waves - .85) ** 2
            if r.in_flight_reqs > 0:
                admit_cap = max(1.0, capacity * .92)
                projected = r.in_flight_tokens + length + 256 * (r.in_flight_reqs + 1)
                if projected > admit_cap:
                    excess = projected - admit_cap
                    avg_req_kv = max(256.0, r.in_flight_tokens / r.in_flight_reqs + 256.0)
                    need_done = min(float(r.in_flight_reqs), max(1.0, excess / avg_req_kv))
                    active_pool = min(float(r.in_flight_reqs), float(max_batch), max(1.0, admit_cap / avg_req_kv))
                    kv_s += (need_done / (active_pool + 1.0)) * (30.0 / r.decode_weight)
            return ttft_s + decode_s + sticky_s + hysteresis_s + kv_s, -m, r.in_flight_reqs, i

        best_i, best = min(connected, key=score)
        return self._commit_selection(best_i, tokens, hashes, matches[best_i], max_match, prefill_rates, now, pending_item=_pending_item)

    def _commit_selection(self, best_i, tokens, hashes, match_len, max_match, prefill_rates, now, pending_item=None):
        best = self.endpoints[best_i]
        length = len(tokens)
        uncached = max(32, length - match_len)
        prefill_work = uncached * (1.0 + length / 524288.0)
        if pending_item is None and hashes:
            self._record_hash(hashes[-1], best_i)
            self._record_sys_hash(_find_system_checkpoint_hash(tokens, hashes), best_i)
        self._decay_sticky(best, now)
        best_batch = max(1, int((best.client.ready or {}).get('max_batch') or 24))
        is_new_resident = not (match_len >= 256 and match_len >= max_match * .5)
        added_work = prefill_work / prefill_rates[best_i] + (1.20 * (24.0 / best_batch) / best.decode_weight if is_new_resident else 0.0)
        best.sticky_work += added_work
        if is_new_resident:
            best.sticky_agents += 1.0
        if pending_item is not None:
            pending_item.endpoint_idx = best_i
            pending_item.committed_ts = now
            pending_item.added_sticky_work = added_work
            pending_item.added_sticky_agent = 1.0 if is_new_resident else 0.0
        best.in_flight_reqs += 1
        best.in_flight_tokens += length
        best.in_flight_prefill_tokens += prefill_work
        self.on_prefill_start(best)
        return best, prefill_work

    def _eligible_for_item(self, item, connected):
        length = len(item.tokens)
        elig = [(i, r) for i, r in connected if length < r.client.ready['max_context']]
        if not elig:
            return []
        if item.require_max_tokens:
            ctx_fit = [(i, r) for i, r in elig if length + item.max_tokens <= r.client.ready['max_context']]
            if ctx_fit:
                elig = ctx_fit
            else:
                max_ctx = max(r.client.ready['max_context'] for _, r in elig)
                elig = [(i, r) for i, r in elig if r.client.ready['max_context'] >= max_ctx]
        need_kv = length + (item.max_tokens if item.require_max_tokens else min(item.max_tokens, 512)) + 64
        fitting = [(i, r) for i, r in elig if int((r.client.ready or {}).get('gpu_kv_tokens') or 1000000) * .88 >= need_kv]
        if fitting:
            return fitting
        max_kv = max(int((r.client.ready or {}).get('gpu_kv_tokens') or 0) for _, r in elig)
        return [(i, r) for i, r in elig if int((r.client.ready or {}).get('gpu_kv_tokens') or 0) >= max_kv]

    def _cancel_hold_timer(self):
        if self._hold_timer is not None:
            self._hold_timer.cancel()
            self._hold_timer = None
        self._hold_deadline = None

    def _clear_holds(self):
        for r in self.endpoints:
            r.ahead_hold_ts = None
        self._cancel_hold_timer()

    def _on_hold_timer(self):
        self._hold_timer = None
        self._hold_deadline = None
        self.pump_cold_queue()

    def _schedule_hold_timer(self, deadline, now):
        if deadline is None:
            self._cancel_hold_timer()
            return
        if self._hold_timer is not None and self._hold_deadline is not None and abs(self._hold_deadline - deadline) <= 1e-6:
            return
        self._cancel_hold_timer()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._hold_deadline = deadline
        self._hold_timer = loop.call_later(max(0.0, deadline - now), self._on_hold_timer)

    def pump_cold_queue(self):
        if not self._cold_queue:
            self._clear_holds()
            return
        self._cold_queue = [x for x in self._cold_queue if not x.fut.done()]
        if not self._cold_queue:
            self._clear_holds()
            return
        connected = [(i, r) for i, r in enumerate(self.endpoints) if r.client.connected]
        if not connected:
            for item in self._cold_queue:
                if not item.fut.done():
                    item.fut.set_exception(ConnectionError('Engine disconnected'))
            self._cold_queue.clear()
            self._clear_holds()
            return
        now = time.monotonic()
        fast = [(i, r) for i, r in connected if r.soft_prompt_cap is None]
        slow = [(i, r) for i, r in connected if r.soft_prompt_cap is not None]
        elig_cache: dict[int, set[int]] = {}

        def item_elig(it):
            key = id(it)
            e = elig_cache.get(key)
            if e is None:
                e = {ei for ei, _ in self._eligible_for_item(it, connected)}
                elig_cache[key] = e
            return e

        while self._cold_queue:
            dispatched = False

            # 1. Fast replicas pull LARGEST cold prompts (LPT) whenever idle or backlog < 8K.
            #    When ahead of a fast peer eligible for a prompt by > 1.0 normalized resident
            #    agents, hold 1.0s per ahead pull so lagging peers absorb burst tails evenly.
            fast_avail = {
                i for i, r in fast
                if r.in_flight_reqs < max(1, int((r.client.ready or {}).get('max_batch') or 24))
            }
            fast_ready = []
            for i, r in fast:
                if i not in fast_avail:
                    r.ahead_hold_ts = None
                    continue
                inflight_tok = max(0.0, r.in_flight_prefill_tokens) if r.in_flight_prefill_reqs > 0 else 0.0
                if r.in_flight_prefill_reqs == 0 or inflight_tok < 8192.0:
                    fast_ready.append((i, r, inflight_tok))
            if fast_ready:
                prefill_rates = self._prefill_rates(connected)
                fast_max_weight = max((max(0.05, r.prefill_weight) for _, r in fast), default=1.0)
                norm_sa = {
                    i: max(self._decayed_sticky_agents(r, now), float(r.in_flight_reqs))
                    / (max(0.05, r.prefill_weight) / fast_max_weight)
                    for i, r in fast
                }
                fast_ready.sort(key=lambda item: (
                    item[2] / prefill_rates[item[0]],
                    norm_sa[item[0]],
                    self._decayed_sticky_work(item[1], now),
                    item[1].in_flight_reqs,
                    item[0],
                ))
                pick_target = None
                deferred_gated = None
                for i, r, _ in fast_ready:
                    ungated, gated = [], []
                    for idx, it in enumerate(self._cold_queue):
                        elig = item_elig(it)
                        if i not in elig:
                            continue
                        min_peer_sa = min((norm_sa[oi] for oi in elig & fast_avail if oi != i), default=float('inf'))
                        if norm_sa[i] > min_peer_sa + 1.0:
                            gated.append(idx)
                        else:
                            ungated.append(idx)
                    if gated:
                        if r.ahead_hold_ts is None:
                            r.ahead_hold_ts = now
                    else:
                        r.ahead_hold_ts = None
                    if ungated:
                        pick_target = (i, r, ungated, False)
                        break
                    if gated and now - r.ahead_hold_ts >= self._AHEAD_HOLD_S and deferred_gated is None:
                        deferred_gated = (i, r, gated, True)
                if pick_target is None:
                    pick_target = deferred_gated
                if pick_target is not None:
                    i, r, cands, picked_gated = pick_target
                    max_len = max(len(self._cold_queue[idx].tokens) for idx in cands)
                    # LPT with free system-prefix tie-break among prompts near the longest.
                    pick_idx = max(
                        cands,
                        key=lambda idx: (
                            len(self._cold_queue[idx].tokens) + (1792 if (self._cold_queue[idx].sys_hash is not None and i in self.sys_hash_to_replicas.get(self._cold_queue[idx].sys_hash, set()) and len(self._cold_queue[idx].tokens) >= max_len - 2048) else 0),
                            -self._cold_queue[idx].arrived_ts,
                        ),
                    )
                    if picked_gated:
                        r.ahead_hold_ts = now
                    item = self._cold_queue.pop(pick_idx)
                    res = self._commit_selection(i, item.tokens, item.hashes, 0, 0, prefill_rates, now, pending_item=item)
                    item.fut.set_result(res)
                    dispatched = True
            if dispatched:
                continue

            # 2. Slow replicas pull one prompt at a time (in_flight_prefill_reqs==0) only when
            #    estimated finish time (incl. decode-interleave + downstream Turn 1/2 reserve)
            #    beats the fast replicas' drain time (eliminates stragglers). A fast-tier hold
            #    delays a fast pull; it does not release the prompt to the slow tier except via
            #    the calibrated finish-time estimate (so cold_start_ok requires no ready fast peer).
            slow_ready = [
                (i, r) for i, r in slow
                if r.in_flight_reqs < min(12, max(1, int((r.client.ready or {}).get('max_batch') or 24)))
                and r.in_flight_prefill_reqs == 0
            ]
            if slow_ready:
                ready_fast_ids = {j for j, _, _ in fast_ready}
                prefill_rates = self._prefill_rates(connected)
                fast_rate = sum(prefill_rates[i] for i, _ in fast)
                fast_backlog = sum(max(0.0, r.in_flight_prefill_tokens) for _, r in fast)
                queued_cold = sum(len(x.tokens) for x in self._cold_queue)
                slow_ready.sort(key=lambda ir: (ir[1].in_flight_reqs, ir[0]))
                for i, r in slow_ready:
                    cap = r.soft_prompt_cap
                    cands = []
                    for idx, it in enumerate(self._cold_queue):
                        length = len(it.tokens)
                        elig = item_elig(it)
                        if i not in elig:
                            continue
                        if fast and cap is not None and length > cap:
                            continue
                        if fast and fast_rate > 0.0:
                            est_work = length * (1.0 + length / 524288.0)
                            est_slow_s = 1.25 * (est_work / prefill_rates[i]) + 9.5
                            est_fast_s = 1.20 * (fast_backlog + queued_cold - length) / fast_rate
                            cold_start_ok = (
                                r.in_flight_reqs == 0
                                and length <= min(cap or 12288, 12288)
                                and all(fr.in_flight_prefill_reqs > 0 for _, fr in fast)
                                and elig.isdisjoint(ready_fast_ids)
                            )
                            if est_slow_s > est_fast_s and not cold_start_ok:
                                continue
                        cands.append(idx)
                    if not cands:
                        continue
                    # Pick shortest eligible prompt (with sys-prefix affinity tie-break) so gpu-0,2
                    # builds a healthy 6-8 request decode batch quickly and never traps giant prompts.
                    pick_idx = min(
                        cands,
                        key=lambda idx: (
                            len(self._cold_queue[idx].tokens) - (1792 if (self._cold_queue[idx].sys_hash is not None and i in self.sys_hash_to_replicas.get(self._cold_queue[idx].sys_hash, set())) else 0),
                            self._cold_queue[idx].arrived_ts,
                        ),
                    )
                    item = self._cold_queue.pop(pick_idx)
                    res = self._commit_selection(i, item.tokens, item.hashes, 0, 0, prefill_rates, now, pending_item=item)
                    item.fut.set_result(res)
                    dispatched = True
                    break
            if dispatched:
                continue

            # Progress guarantee: if all connected replicas have zero in-flight prefill, dispatch oldest via select().
            if all(r.in_flight_prefill_reqs == 0 for _, r in connected):
                item = self._cold_queue.pop(0)
                try:
                    res = self.select(item.tokens, item.hashes, item.max_tokens, require_max_tokens=item.require_max_tokens, _pending_item=item)
                    item.fut.set_result(res)
                except Exception as exc:
                    item.fut.set_exception(exc)
                continue
            break
        if not self._cold_queue:
            self._clear_holds()
        else:
            next_deadline = min(
                (r.ahead_hold_ts + self._AHEAD_HOLD_S for _, r, _ in fast_ready if r.ahead_hold_ts is not None),
                default=None,
            )
            self._schedule_hold_timer(next_deadline, now)

    async def acquire(self, tokens, hashes, max_tokens=512, require_max_tokens=False, is_closing=None):
        connected = [(i, r) for i, r in enumerate(self.endpoints)
                     if r.client.connected and len(tokens) < r.client.ready['max_context']]
        if not connected:
            raise ValueError('Prompt exceeds model context length')
        if len(connected) < 2 or os.environ.get('NVBLINK_DISABLE_PULL_QUEUE') == '1':
            return self.select(tokens, hashes, max_tokens, require_max_tokens=require_max_tokens)
        # Warm continuations route immediately to their warm home replica.
        for k in range(len(hashes) - 1, -1, -1):
            if (k + 1) * 32 < 256:
                break
            if self.hash_to_replicas.get(hashes[k]):
                return self.select(tokens, hashes, max_tokens, require_max_tokens=require_max_tokens)
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        item = _PendingCold(
            tokens=tokens,
            hashes=hashes,
            max_tokens=max_tokens,
            require_max_tokens=require_max_tokens,
            sys_hash=_find_system_checkpoint_hash(tokens, hashes),
            arrived_ts=time.monotonic(),
            fut=fut,
        )
        self._cold_queue.append(item)
        self.pump_cold_queue()
        try:
            while not fut.done():
                try:
                    await asyncio.wait_for(asyncio.shield(fut), timeout=0.25)
                except asyncio.TimeoutError:
                    if is_closing and is_closing():
                        raise ConnectionResetError('Client disconnected')
            res = fut.result()
        except BaseException:
            if item in self._cold_queue:
                self._cold_queue.remove(item)
            if fut.done() and not fut.cancelled() and fut.exception() is None:
                ep, work = fut.result()
                now = time.monotonic()
                self.on_prefill_abort(ep, work, now)
                ep.in_flight_reqs = max(0, ep.in_flight_reqs - 1)
                ep.in_flight_tokens = max(0, ep.in_flight_tokens - len(tokens))
                if item.committed_ts is not None:
                    self._decay_sticky(ep, now)
                    decay = self._sticky_decay_factor(now - item.committed_ts)
                    ep.sticky_work = max(0.0, ep.sticky_work - item.added_sticky_work * decay)
                    ep.sticky_agents = max(0.0, ep.sticky_agents - item.added_sticky_agent * decay)
            elif not fut.done():
                fut.cancel()
            self.pump_cold_queue()
            raise
        if item.endpoint_idx is not None:
            if hashes:
                self._record_hash(hashes[-1], item.endpoint_idx)
            self._record_sys_hash(item.sys_hash, item.endpoint_idx)
        return res


class MultiReplicaManager:
    def __init__(self, managers, best_effort=False):
        self.managers = list(managers)
        self.best_effort = best_effort

    async def start(self):
        try:
            results = await asyncio.gather(*(m.start() for m in self.managers), return_exceptions=True)
        except BaseException:
            await self.close()
            raise
        ok = [(m, r) for m, r in zip(self.managers, results) if not isinstance(r, BaseException)]
        failed = [(m, r) for m, r in zip(self.managers, results) if isinstance(r, BaseException)]
        if failed and (not self.best_effort or not ok):
            await self.close()
            raise failed[0][1]
        if failed:
            await asyncio.gather(*(m.close() for m, _ in failed), return_exceptions=True)
            self.managers = [m for m, _ in ok]
            for m, err in failed:
                print(f'Warning: skipping replica {m.name or "replica"}: {err}', file=sys.stderr)
        return ReplicaRouter([ReplicaEndpoint(m.name or f'replica-{i}', client, m.speed_weight, m.prefill_weight, m.decode_weight, m.soft_prompt_cap)
                              for i, (m, client) in enumerate(ok)])

    async def close(self):
        await asyncio.gather(*(m.close() for m in self.managers), return_exceptions=True)

def _error(message, status=400):
    return web.json_response({'error': {'message': message, 'type': 'invalid_request_error' if status == 400 else 'server_error', 'param': None, 'code': None}}, status=status)


def create_app(engine=None, formatter=None, *, engine_socket=None, model_dir=MODEL_DIR, served_model_name=None, api_key=None, manager=None, router=None):
    app = web.Application(client_max_size=64 * 1024 * 1024)
    state = _AppState(engine or (EngineClient(engine_socket) if engine_socket else None),
                      formatter or GlimmerFormat(model_dir))
    state.router = router
    app[STATE_KEY] = state

    async def startup(app):
        if manager:
            started = await manager.start()
            if isinstance(started, ReplicaRouter):
                state.router = started
            else:
                state.engine = started
        elif state.router:
            await asyncio.gather(*(r.client.connect() for r in state.router.endpoints if not r.client.connected))
        elif state.engine and not state.engine.connected:
            await state.engine.connect()

    async def cleanup(app):
        if state.router:
            state.router._cancel_hold_timer()
        if manager:
            await manager.close()
        elif state.router:
            await asyncio.gather(*(r.client.close() for r in state.router.endpoints))
        elif state.engine:
            await state.engine.close()

    async def health(request):
        if state.router:
            replicas = state.router.connected
            if not replicas:
                return web.json_response({'status': 'unavailable'}, status=503)
            return web.json_response({'status': 'ok', 'model': replicas[0].client.ready.get('model'),
                                      'max_context': max(r.client.ready['max_context'] for r in replicas),
                                      'max_batch': sum(r.client.ready['max_batch'] for r in replicas),
                                      'replicas': len(replicas)})
        client = state.engine
        if not client or not client.connected:
            return web.json_response({'status': 'unavailable'}, status=503)
        return web.json_response({'status': 'ok', **{k: client.ready.get(k) for k in ('model', 'max_context', 'max_batch')}})

    async def models(request):
        names = [served_model_name or 'muse-glimmer-1.5-30b']
        return web.json_response({'object': 'list', 'data': [{'id': n, 'object': 'model', 'owned_by': 'local'} for n in names]})

    async def metrics(request):
        try:
            if state.router:
                replicas = state.router.connected
                if not replicas:
                    raise ConnectionError('Engine disconnected')
                results = await asyncio.gather(*(r.client.stats() for r in replicas), return_exceptions=True)
                pairs = [(r, v) for r, v in zip(replicas, results) if isinstance(v, dict)]
                if not pairs:
                    raise ConnectionError('Engine disconnected')
                fields = ('active_decode', 'active_prefill', 'waiting', 'gpu_blocks_active', 'gpu_blocks_cached', 'gpu_blocks_free', 'gpu_blocks_total', 'cpu_blocks_cached', 'cpu_blocks_max', 'cpu_tails_cached', 'cpu_tails_max', 'prefix_hits', 'prefix_misses', 'cpu_block_restores', 'cpu_tail_restores', 'disk_blocks_cached', 'disk_blocks_max', 'disk_tails_cached', 'disk_tails_max', 'disk_block_restores', 'disk_tail_restores', 'disk_evictions', 'cached_tokens_total', 'prompt_tokens_total', 'gen_tokens_total', 'running')
                stats = {k: sum(v.get(k, 0) for _, v in pairs) for k in fields if any(k in v for _, v in pairs)}
                total = sum(v.get('gen_tokens_total', 0) for _, v in pairs)
                stats['mean_accept_len'] = sum(v.get('mean_accept_len', 0) * v.get('gen_tokens_total', 0) for _, v in pairs) / total if total else 0
                stats['replicas'] = [{'name': r.name, 'weight': r.speed_weight, 'in_flight_reqs': r.in_flight_reqs, **v, 'prefill_weight': round(r.prefill_weight, 3), 'decode_weight': round(r.decode_weight, 3), 'obs_prefill_tok_s': round(r.obs_prefill_rate or (r.ema_prefill_work / r.ema_prefill_busy_s if r.ema_prefill_busy_s else 0.0), 1), 'obs_decode_tok_s': round(r.obs_decode_rate or (r.ema_decode_tokens / r.ema_decode_busy_s if r.ema_decode_busy_s else 0.0), 1)} for r, v in pairs]
            else:
                stats = await state.engine.stats()
            return web.json_response({**stats, 'active_requests': state.active})
        except (ConnectionError, OSError, AttributeError):
            return _error('Engine disconnected', 503)

    async def chat(request):
        if api_key is not None and request.headers.get('Authorization') != 'Bearer ' + api_key:
            return _error('Invalid API key', 401)
        client = state.engine
        if not (state.router.connected if state.router else client and client.connected):
            return _error('Engine disconnected', 503)
        try:
            body = await request.json()
            if not isinstance(body, dict):
                return _error('Request body must be a JSON object')
            messages = body['messages']
            effort = body.get('reasoning_effort')
            if effort is None and isinstance(body.get('reasoning'), dict):
                effort = body['reasoning'].get('effort')
            def encode():
                tokens = state.formatter.encode_prompt(messages, body.get('tools'), effort)
                return tokens, block_hashes(tokens) if state.router else []
            prompt, hashes = await asyncio.to_thread(encode)
            if state.router:
                connected = state.router.connected
                if not connected:
                    return _error('Engine disconnected', 503)
                max_context = max(r.client.ready['max_context'] for r in connected)
            else:
                if not (client and client.connected):
                    return _error('Engine disconnected', 503)
                max_context = client.ready['max_context']
            if not prompt:
                return _error('Rendered prompt is empty')
            if len(prompt) >= max_context:
                return _error('Prompt exceeds model context length')
            raw_max = body.get('max_completion_tokens')
            if raw_max is None:
                raw_max = body.get('max_tokens')
            maximum = max_context if raw_max is None else raw_max
            if not isinstance(maximum, int) or isinstance(maximum, bool) or maximum < 1:
                return _error('max_tokens must be a positive integer')
            stop = body.get('stop')
            if stop is not None and not (isinstance(stop, str) or isinstance(stop, list) and all(isinstance(s, str) for s in stop)):
                return _error('stop must be a string or list of strings')
            temperature = 1.0 if body.get('temperature') is None else float(body['temperature'])
            top_p = 0.95 if body.get('top_p') is None else float(body['top_p'])
            if not math.isfinite(temperature) or temperature < 0.0:
                return _error('temperature must be non-negative')
            if not math.isfinite(top_p) or not (0.0 < top_p <= 1.0):
                return _error('top_p must be in (0, 1]')
            raw_seed = body.get('seed')
            seed = secrets.randbits(63) if raw_seed is None else int(raw_seed) & ((1 << 63) - 1)
            top_k = body.get('top_k', 64)
            if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
                return _error('top_k must be a positive integer')
            params = dict(tokens=prompt, max_tokens=min(maximum, max_context - len(prompt)), temperature=temperature, top_p=top_p, top_k=top_k, seed=seed, stop_token_ids=[200001, 200008])
        except (ValueError, TypeError, KeyError) as exc:
            return _error(str(exc))
        parser = GlimmerStreamParser(state.formatter.tokenizer, stop)
        response_id = 'chatcmpl-' + uuid.uuid4().hex
        created = int(time.time())
        model = body.get('model', served_model_name or 'muse-glimmer-1.5-30b')
        common = {'id': response_id, 'created': created, 'model': model}
        streaming = bool(body.get('stream', False))
        response = None
        req_id = None
        done = False
        endpoint = None
        prefill_pending = False
        decode_pending = False
        emitted_ids = []
        state.active += 1
        try:
            if state.router:
                if not state.router.connected:
                    raise ConnectionError('Engine disconnected')
                endpoint, uncached = await state.router.acquire(
                    prompt, hashes, maximum, require_max_tokens=(raw_max is not None),
                    is_closing=lambda: request.transport is None or request.transport.is_closing(),
                )
                prefill_pending = True
                client = endpoint.client
                params['max_tokens'] = min(maximum, client.ready['max_context'] - len(prompt))
            req_id, queue = await client.submit(**params)
            if streaming:
                response = web.StreamResponse(headers={'Content-Type': 'text/event-stream; charset=utf-8', 'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})
                await response.prepare(request)
                async def send(delta, reason=None):
                    chunk = {**common, 'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': delta, 'finish_reason': reason}]}
                    await response.write(('data: ' + json.dumps(chunk, ensure_ascii=False, separators=(',', ':')) + '\n\n').encode())
                await send({'role': 'assistant'})
            parts = {'content': '', 'reasoning_content': '', 'tool_calls': []}
            async def emit(events):
                for delta in events:
                    if streaming:
                        await send(delta)
                    else:
                        for key, value in delta.items():
                            if key == 'tool_calls':
                                parts[key].extend({k: v for k, v in call.items() if k != 'index'} for call in value)
                            else:
                                parts[key] += value
            while True:
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=0.1)
                except asyncio.TimeoutError:
                    if request.transport is None or request.transport.is_closing():
                        raise ConnectionResetError('Client disconnected')
                    continue
                if msg['type'] == 'tokens':
                    toks = msg['tokens']
                    if state.router and endpoint:
                        emitted_ids.extend(toks)
                        endpoint.in_flight_tokens += len(toks)
                    await emit(parser.feed(toks))
                    if parser.stopped:
                        await client.cancel(req_id)
                elif msg['type'] == 'prefill_done':
                    if prefill_pending:
                        endpoint.in_flight_prefill_tokens -= uncached
                        actual_prompt = msg.get('prompt_tokens', len(prompt))
                        actual_uncached = max(1, actual_prompt - msg.get('cached_tokens', 0))
                        actual_work = actual_uncached * (1.0 + actual_prompt / 524288.0)
                        state.router.on_prefill_done(endpoint, actual_work, actual_uncached, float(msg.get('prefill_tok_s') or 0.0))
                        prefill_pending = False
                        decode_pending = True
                elif msg['type'] == 'error':
                    raise ConnectionError(msg.get('message', 'Engine error'))
                elif msg['type'] == 'done':
                    done = True
                    if decode_pending:
                        state.router.on_decode_done(endpoint, msg.get('completion_tokens', 0), float(msg.get('decode_tok_s') or 0.0))
                        decode_pending = False
                    if state.router and endpoint and emitted_ids:
                        state.router.record_completion(endpoint, prompt, hashes, emitted_ids)
                    reason = 'stop' if parser.stopped else msg.get('finish_reason', 'stop')
                    await emit(parser.finish(reason))
                    reason = parser.finish_reason(reason)
                    usage = {
                        'prompt_tokens': msg.get('prompt_tokens', len(prompt)),
                        'completion_tokens': msg.get('completion_tokens', 0),
                        'prompt_tokens_details': {'cached_tokens': msg.get('cached_tokens', 0)},
                        'completion_tokens_details': {'reasoning_tokens': parser.reasoning_tokens},
                    }
                    usage['total_tokens'] = usage['prompt_tokens'] + usage['completion_tokens']
                    break
            if streaming:
                finish_chunk = {**common, 'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {}, 'finish_reason': reason}]}
                tail_parts = ['data: ' + json.dumps(finish_chunk, ensure_ascii=False, separators=(',', ':')) + '\n\n']
                if (body.get('stream_options') or {}).get('include_usage'):
                    usage_chunk = {**common, 'object': 'chat.completion.chunk', 'choices': [], 'usage': usage}
                    tail_parts.append('data: ' + json.dumps(usage_chunk, separators=(',', ':')) + '\n\n')
                tail_parts.append('data: [DONE]\n\n')
                await response.write(''.join(tail_parts).encode())
                await response.write_eof()
                return response
            message = {'role': 'assistant', 'content': parts['content'] or None}
            if parts['reasoning_content']:
                message['reasoning_content'] = parts['reasoning_content']
            if parts['tool_calls']:
                message['tool_calls'] = parts['tool_calls']
            return web.json_response({**common, 'object': 'chat.completion', 'choices': [{'index': 0, 'message': message, 'finish_reason': reason}], 'usage': usage})
        except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
            raise
        except ValueError as exc:
            return _error(str(exc))
        except (ConnectionError, OSError) as exc:
            if response and response.prepared:
                return response
            return _error(str(exc), 503)
        finally:
            if req_id is not None:
                if not done:
                    with contextlib.suppress(ConnectionError, OSError):
                        await asyncio.shield(client.cancel(req_id))
                client.queues.pop(req_id, None)
            if endpoint:
                if prefill_pending:
                    state.router.on_prefill_abort(endpoint, uncached)
                if decode_pending:
                    state.router.on_decode_done(endpoint, len(emitted_ids))
                endpoint.in_flight_reqs -= 1
                endpoint.in_flight_tokens -= len(prompt) + len(emitted_ids)
                state.router.pump_cold_queue()
            state.active -= 1

    app.on_startup.append(startup)
    app.on_cleanup.append(cleanup)
    app.router.add_get('/health', health)
    app.router.add_get('/v1/models', models)
    app.router.add_get('/metrics', metrics)
    app.router.add_post('/v1/chat/completions', chat)
    return app



@dataclass(frozen=True)
class GpuInfo:
    index: int
    mem_mib: int
    compute_cap: float
    mem_clock_mhz: float = 0.0
    name: str = ''
    uuid: str = ''
    free_mib: int | None = None


def _map_visible_gpus(gpus, visible_env=None):
    if visible_env is None:
        return list(gpus)
    spec = visible_env.strip()
    if spec.lower() == 'all':
        return list(gpus)
    if not spec or spec.lower() in ('-1', 'none', 'void', 'nodevfiles'):
        return []
    by_index = {str(g.index): g for g in gpus}
    mapped = []
    seen = set()
    for raw in spec.split(','):
        token = raw.strip()
        if not token:
            break
        match = by_index.get(token)
        if match is None and token.startswith(('GPU-', 'MIG-')):
            matches = [g for g in gpus if g.uuid and g.uuid.startswith(token)]
            match = matches[0] if len(matches) == 1 else None
        if match is None or match.index in seen:
            break
        seen.add(match.index)
        mapped.append(GpuInfo(len(mapped), match.mem_mib, match.compute_cap, match.mem_clock_mhz, match.name, match.uuid, match.free_mib))
    return mapped


def _cgroup_available_ram_gib():
    roots = [(Path('/sys/fs/cgroup'), 'memory.max', 'memory.current'),
             (Path('/sys/fs/cgroup/memory'), 'memory.limit_in_bytes', 'memory.usage_in_bytes')]
    paths = {}
    try:
        for line in Path('/proc/self/cgroup').read_text().splitlines():
            _, controllers, relative = line.split(':', 2)
            if not controllers:
                paths[0] = relative
            elif 'memory' in controllers.split(','):
                paths[1] = relative
    except (OSError, ValueError):
        pass
    headrooms = []
    for index, (root, limit_name, usage_name) in enumerate(roots):
        parts = Path(paths.get(index, '/')).parts
        if '..' in parts:
            continue
        current = root.joinpath(*(part for part in parts if part != '/'))
        while True:
            try:
                limit = int((current / limit_name).read_text().strip())
                if 0 <= limit < (1 << 60):
                    usage = int((current / usage_name).read_text().strip())
                    headrooms.append(max(0.0, (limit - usage) / (1024 ** 3)))
            except (OSError, ValueError):
                pass
            if current == root:
                break
            current = current.parent
    return min(headrooms) if headrooms else None


def _available_host_ram_gib():
    try:
        with open('/proc/meminfo') as f:
            avail = next(int(line.split()[1]) / 1048576 for line in f if line.startswith('MemAvailable:'))
    except (OSError, ValueError, StopIteration, IndexError):
        avail = 64.0
    cgroup_avail = _cgroup_available_ram_gib()
    return min(avail, cgroup_avail) if cgroup_avail is not None else avail


def plan_replicas(gpus, avail_ram_gib=None, explicit_groups=None, host_ram_gb=None, has_int4=False):
    gpus = list(gpus)
    by_index = {g.index: g for g in gpus}
    def usable_mib(g):
        return g.mem_mib if g.free_mib is None else min(g.mem_mib, g.free_mib + 512)
    if explicit_groups is not None:
        groups = [[by_index[int(i)] for i in group] for group in explicit_groups]
    else:
        gpus = [g for g in gpus if g.compute_cap >= 8.0 and usable_mib(g) >= 13500]
        if not gpus:
            groups = []
        elif len(gpus) == 1:
            groups = [[gpus[0]]] if usable_mib(gpus[0]) >= 20000 else []
        else:
            large = sorted((g for g in gpus if usable_mib(g) >= 24000), key=lambda g: g.index)
            small = sorted((g for g in gpus if usable_mib(g) < 24000), key=lambda g: (-round(g.compute_cap, 1), -usable_mib(g), g.index))
            groups = [large + small] if len(large) == len(small) == 1 and usable_mib(large[0]) < 40000 else [[g] for g in large] + [small[i:i+2] for i in range(0, len(small)-1, 2)]
    specs, estimates, priors = [], [], []
    def factors(g, use_int4):
        c = g.compute_cap
        # SM120 uses native W4A4 NVFP4 Tensor Core prefill (~5K+ tok/s vs ~700 tok/s on Ada+A4000 TP2)
        pw = 1.0 if c >= 12 else 1.35 if c >= 10 else 0.45 if c >= 9 else .10 if c >= 8.9 else .08 if c >= 8.6 else .20 if c >= 8 else .08
        dw = 1.0 if c >= 12 else 1.40 if c >= 10 else 1.15 if c >= 9 else .28 if c >= 8.9 else .25 if c >= 8.6 else .55 if c >= 8 else .25
        if use_int4 and 8.6 <= c < 12:
            pw = .175 if c >= 8.9 else .115
            dw = .28 if c >= 8.9 else .25
        if g.mem_clock_mhz > 0 and c not in (8.0, 9.0, 10.0) and g.mem_mib < 70000:
            ref_clk = 14000.0 if c >= 12 else 9500.0 if c >= 8.9 else 7500.0
            scale = .7 + .3 * max(.5, min(1.6, g.mem_clock_mhz / ref_clk))
            pw *= scale
            dw *= scale
        return pw, dw
    for group in groups:
        tp = len(group)
        use_int4 = has_int4 and min(g.compute_cap for g in group) < 12.0
        vram = min(usable_mib(g) for g in group) / 1024
        util, reserve = (.95, .35) if vram < 20 else (.94, .60)
        weight_gib = (16.3 if tp == 1 else 8.5) if use_int4 else (17.6 if tp == 1 else 9.2)
        head = max(.8, vram * util - reserve - weight_gib)
        slot = .0812 if tp == 1 else .0406
        all_sm120 = min(g.compute_cap for g in group) >= 12.0
        batch = max(4, min(48 if (all_sm120 and head >= 24) else 32 if head >= 20 else 24, math.ceil(head * .30 / slot / 2) * 2))
        estimates.append(int(max(.5, head - batch * slot) * 1024 / (0.40625 if tp == 1 else 0.203125) * 32))
        scores = [factors(g, use_int4) for g in group]
        pw, dw = min(x[0] for x in scores), min(x[1] for x in scores)
        if tp == 2:
            pw *= 2
            dw *= 2
        priors.append((pw, dw))
        specs.append(dict(tp=tp, devices=','.join(str(g.index) for g in group), max_batch=batch, prefill_chunk=4096 if head >= 12 else 2048, gpu_mem_util=util, gpu_reserve_gb=reserve, min_vram_gib=vram))
        if use_int4:
            specs[-1]['use_int4'] = True
            if tp == 2 and (group[0].compute_cap != group[1].compute_cap or group[0].mem_mib != group[1].mem_mib):
                balance = [scores[i][0] * math.sqrt(usable_mib(group[i]) / 1024) for i in range(2)]
                fraction = balance[0] / sum(balance)
                specs[-1]['tp_split'] = round(max(.35, min(.65, fraction)), 2)
    if not specs:
        return []
    max_pw = max(p[0] for p in priors)
    max_dw = max(p[1] for p in priors)
    for spec, estimate, (pw, dw) in zip(specs, estimates, priors):
        vram_gib = spec.pop('min_vram_gib')
        norm_pw = round(max(.05, pw / max_pw), 3)
        norm_dw = round(max(.05, dw / max_dw), 3)
        # Keep giant long-context prompts on fast high-VRAM replicas; let slower low-VRAM pairs shine on short/mid turns
        cap = 20480 if (vram_gib < 24 or norm_pw < 0.35) else None
        if spec.get('use_int4') and vram_gib >= 15.5:
            cap = 22528
        spec['soft_prompt_cap'] = cap
        spec['prefill_weight'] = norm_pw
        spec['decode_weight'] = norm_dw
        spec['speed_weight'] = round((norm_pw + norm_dw) / 2, 3)
        spec['cpu_kv_gb'], spec['cpu_tail_slots'] = (8.0, 96) if cap else (12.0, 112 if len(specs) == 1 else 64)
    ram = 64.0 if avail_ram_gib is None else avail_ram_gib
    budget = (max(0.0, float(host_ram_gb)) if host_ram_gb is not None else
              max(0.0, min(ram * .80, ram - min(6.0, ram * .25))))
    _scale_host_cache(specs, budget, explicit=host_ram_gb is not None)
    return specs


HOST_TAIL_GIB = .120
DISK_TAIL_GIB = .121


def _scale_host_cache(specs, budget, explicit=False):
    tail_gib = HOST_TAIL_GIB
    footprint = sum(s['cpu_kv_gb'] + s['cpu_tail_slots'] * tail_gib for s in specs)
    scale = budget / footprint if footprint > 0 else 0.0
    if not explicit:
        scale = min(1.0, scale)
    weights = [s['cpu_kv_gb'] for s in specs]
    for spec in specs:
        spec['cpu_tail_slots'] = min(512, int(spec['cpu_tail_slots'] * scale)) if explicit else int(spec['cpu_tail_slots'] * scale)
        spec['cpu_kv_gb'] = round(spec['cpu_kv_gb'] * scale, 2)
    if explicit and footprint > 0:
        remaining = max(0.0, budget - sum(s['cpu_tail_slots'] * tail_gib for s in specs))
        total = sum(weights)
        for spec, weight in zip(specs, weights):
            spec['cpu_kv_gb'] = math.floor((remaining * weight / total if total else remaining / len(specs)) * 100 + 1e-9) / 100


def plan_disk_cache(specs, disk_kv_dir, disk_kv_gb=None, explicit_disk_tail_slots=None, free_disk_gib=None):
    if not specs:
        return specs
    free = free_disk_gib if free_disk_gib is not None else shutil.disk_usage(disk_kv_dir).free / (1024 ** 3)
    requested = 64.0 if disk_kv_gb is None else float(disk_kv_gb)
    total = min(requested, max(0.0, free * .75))
    if requested > total:
        print(f'Warning: requested {requested:.2f} GiB disk cache capped to {total:.2f} GiB ({free:.2f} GiB free)', file=sys.stderr)
    weights = [s.get('prefill_weight', 1.0) + s.get('decode_weight', 1.0) for s in specs]
    weight_total = sum(weights)
    for spec, weight in zip(specs, weights):
        share = total * weight / weight_total if weight_total else total / len(specs)
        if explicit_disk_tail_slots is not None:
            tails = min(explicit_disk_tail_slots, int((share + 1e-12) / DISK_TAIL_GIB))
        else:
            max_auto_tails = max(48, int(spec.get('max_batch', 24)) * 3)
            tails = min(max_auto_tails, int(share * (.50 if spec.get('soft_prompt_cap') is not None else .40) / DISK_TAIL_GIB))
            if share < .5:
                tails = 0
            elif share >= 1.0 and max(4, tails) * DISK_TAIL_GIB <= share * .55:
                tails = max(4, tails)
        remaining = max(0.0, share - tails * DISK_TAIL_GIB)
        kv = round(remaining, 2)
        if kv > remaining:
            kv = math.floor(remaining * 100 + 1e-9) / 100
        spec.update(disk_kv_dir=str(disk_kv_dir), disk_kv_gb=kv, disk_tail_slots=tails)
    return specs


def _pci_bus_key(bus_id):
    return tuple(int(part, 16) for part in bus_id.strip().replace('.', ':').split(':'))


def auto_replica_specs(a, explicit_groups=None, has_int4=False):
    env = {**os.environ, 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID'}
    visible_env = os.environ.get('CUDA_VISIBLE_DEVICES')
    for fields in (
        'pci.bus_id,uuid,memory.total,memory.free,compute_cap,clocks.max.memory,name',
        'pci.bus_id,uuid,memory.total,memory.free,compute_cap',
    ):
        try:
            output = subprocess.run(['nvidia-smi', '--query-gpu=' + fields, '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True, timeout=5, env=env).stdout
            rows = []
            expected = 7 if 'name' in fields else 5
            for line in output.splitlines():
                parts = [v.strip() for v in line.split(',', expected - 1)]
                if len(parts) != expected:
                    raise ValueError('invalid GPU data')
                rows.append((_pci_bus_key(parts[0]), parts))
            if not rows or len({k for k, _ in rows}) != len(rows):
                raise ValueError('missing or duplicate GPUs')
            rows.sort(key=lambda item: item[0])
            gpus = [
                GpuInfo(ordinal, int(p[2]), float(p[4]), float(p[5]) if len(p) == 7 else 0.0, p[6] if len(p) == 7 else '', p[1], int(p[3]))
                for ordinal, (_, p) in enumerate(rows)
            ]
            gpus = _map_visible_gpus(gpus, visible_env)
            return plan_replicas(gpus, _available_host_ram_gib(), explicit_groups, getattr(a, 'host_ram_gb', None), has_int4)
        except (OSError, subprocess.SubprocessError, ValueError, KeyError):
            continue
    return []

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--engine-socket')
    p.add_argument('--engine-bin', default=str(DEFAULT_EXECUTABLE))
    p.add_argument('--model-dir', default=str(MODEL_DIR))
    p.add_argument('--draft-model-dir')
    p.add_argument('--int4-model-dir', default='auto')
    p.add_argument('--int4-draft-model-dir')
    p.add_argument('--speculative', choices=('dflash2', 'none'))
    p.add_argument('--dflash-n-draft', type=int, default=15)
    p.add_argument('--served-model-name', default='muse-glimmer-1.5-30b')
    p.add_argument('--replicas', default='auto')
    p.add_argument('--tp', type=int, choices=(1, 2))
    p.add_argument('--devices')
    p.add_argument('--tp-split', default='auto')
    p.add_argument('--max-batch', type=int)
    p.add_argument('--max-context', type=int, default=131072)
    p.add_argument('--prefill-chunk', type=int)
    p.add_argument('--gpu-mem-util', type=float)
    p.add_argument('--gpu-reserve-gb', type=float)
    p.add_argument('--host-ram-gb', type=float)
    p.add_argument('--disk-kv-dir')
    p.add_argument('--disk-kv-gb', type=float)
    p.add_argument('--disk-tail-slots', type=int)
    p.add_argument('--host', default='0.0.0.0')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--api-key')
    a = p.parse_args()
    if not 1 <= a.dflash_n_draft <= 15: p.error('--dflash-n-draft must be between 1 and 15')
    if not 1 <= a.max_context <= 1048576: p.error('--max-context must be between 1 and 1048576')
    if a.tp_split != 'auto':
        try:
            if not 0 < float(a.tp_split) < 1: raise ValueError()
        except ValueError: p.error('--tp-split must be auto or a number between 0 and 1')
    draft = None if a.speculative == 'none' else resolve_draft_model_dir(a.draft_model_dir, a.model_dir)
    spec = a.speculative or ('dflash2' if draft else 'none')
    if spec == 'dflash2' and not draft: p.error('dflash2 requires a draft model directory')
    int4_model, int4_draft = resolve_int4_model_dirs(a.model_dir, a.int4_model_dir, a.int4_draft_model_dir, spec)
    manager = None
    if not a.engine_socket:
        groups = None
        if a.devices:
            groups = [a.devices.split(',')]
        elif a.replicas != 'auto':
            groups = [x.split(',') for x in a.replicas.split('|')]
        if groups is not None:
            flat = [x for group in groups for x in group]
            if any(len(g) not in (1, 2) for g in groups) or any(not x.isdecimal() for x in flat) or len(set(flat)) != len(flat): p.error('invalid replica devices')
            if a.tp and (len(groups) != 1 or len(groups[0]) != a.tp): p.error('--tp must match --devices')
        specs = auto_replica_specs(a, groups, has_int4=int4_model is not None)
        if not specs: p.error('no eligible GPUs discovered')
        if a.disk_kv_dir: plan_disk_cache(specs, a.disk_kv_dir, a.disk_kv_gb, a.disk_tail_slots)
        managers = []
        for item in specs:
            use_int4 = item.pop('use_int4', False)
            tp_split = a.tp_split if a.tp_split != 'auto' else item.pop('tp_split', 'auto')
            if a.tp_split != 'auto':
                item.pop('tp_split', None)
            item['max_context'] = a.max_context
            if a.prefill_chunk is not None: item['prefill_chunk'] = a.prefill_chunk
            if a.max_batch is not None: item['max_batch'] = a.max_batch
            if a.gpu_mem_util is not None: item['gpu_mem_util'] = a.gpu_mem_util
            if a.gpu_reserve_gb is not None: item['gpu_reserve_gb'] = a.gpu_reserve_gb
            managers.append(EngineSubprocessManager(model_dir=int4_model if use_int4 else a.model_dir, executable=a.engine_bin, speculative=spec, draft_model_dir=int4_draft if use_int4 else draft, gamma=a.dflash_n_draft, tp_split=tp_split, name='gpu-'+item['devices'], **item))
        manager = MultiReplicaManager(managers, best_effort=a.replicas == 'auto' and groups is None)
    web.run_app(create_app(engine_socket=a.engine_socket, model_dir=a.model_dir, served_model_name=a.served_model_name, api_key=a.api_key, manager=manager), host=a.host, port=a.port, handler_cancellation=True)


if __name__ == '__main__':
    main()
