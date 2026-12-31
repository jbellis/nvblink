import asyncio
import json
import pytest
from aiohttp.test_utils import TestClient, TestServer
from nvblink.serve import GpuInfo, plan_replicas, _map_visible_gpus, create_app
from nvblink.glimmer_format import GlimmerFormat, MODEL_DIR


def test_topology():
    gpus = [GpuInfo(0, 20480, 8.9), GpuInfo(1, 49152, 12.0), GpuInfo(2, 16384, 8.6), GpuInfo(3, 49152, 12.0)]
    assert [s['devices'] for s in plan_replicas(gpus)] == ['1','3','0,2']
    assert [s['devices'] for s in plan_replicas(gpus[:1])] == ['0']
    assert [s['devices'] for s in plan_replicas([gpus[1],gpus[3]])] == ['1','3']
    assert [s['devices'] for s in plan_replicas(gpus, explicit_groups=[['1','3'],['0','2']])] == ['1,3','0,2']
    assert [g.uuid for g in _map_visible_gpus([GpuInfo(0,20000,8.9,uuid='GPU-a'),GpuInfo(1,48000,12,uuid='GPU-b')], '1,0')] == ['GPU-b','GPU-a']


@pytest.mark.skipif(not (MODEL_DIR / 'tokenizer.json').exists(), reason='model unavailable')
async def test_http_ipc(tmp_path):
    fmt = GlimmerFormat()
    received = []
    async def engine(reader, writer):
        async def send(value):
            writer.write((json.dumps(value)+'\n').encode()); await writer.drain()
        await send({'type':'ready','model':'test','max_context':131072,'max_batch':4,'gpu_kv_tokens':100000})
        while line := await reader.readline():
            cmd = json.loads(line); received.append(cmd)
            if cmd['cmd'] == 'stats': await send({'type':'stats','waiting':0})
            if cmd['cmd'] == 'submit':
                await send({'type':'prefill_done','id':cmd['id'],'cached_tokens':1})
                tokens = fmt.tokenizer.encode(' to=user<|message|>Hello<|eot|>', add_special_tokens=False).ids
                await send({'type':'tokens','id':cmd['id'],'tokens':tokens})
                await send({'type':'done','id':cmd['id'],'finish_reason':'stop','completion_tokens':len(tokens),'cached_tokens':1})
        writer.close(); await writer.wait_closed()
    sock = str(tmp_path/'engine.sock')
    server = await asyncio.start_unix_server(engine, sock)
    async with TestClient(TestServer(create_app(engine_socket=sock, formatter=fmt))) as client:
        assert (await client.get('/health')).status == 200
        assert (await client.get('/metrics')).status == 200
        for streaming in (False, True):
            response = await client.post('/v1/chat/completions', json={'messages':[{'role':'user','content':'hi'}], 'stream':streaming, 'stream_options':{'include_usage':True}})
            assert response.status == 200
            if streaming:
                text = await response.text(); assert 'Hello' in text and '[DONE]' in text
            else:
                data = await response.json(); assert data['choices'][0]['message']['content'] == 'Hello'
                assert data['usage']['prompt_tokens_details']['cached_tokens'] == 1
    server.close(); await server.wait_closed()
    commands = [x for x in received if x['cmd'] == 'submit']
    assert commands[0]['stop_token_ids'] == [200001,200008]
    assert commands[0]['top_p'] == .95 and commands[0]['top_k'] == 64


def test_router_prefix_and_pressure():
    from nvblink.serve import ReplicaEndpoint, ReplicaRouter, block_hashes
    class Client:
        connected = True
        ready = {'max_context': 131072, 'gpu_kv_tokens': 4000, 'max_batch': 24}
    a, b = ReplicaEndpoint('a',Client()), ReplicaEndpoint('b',Client())
    router = ReplicaRouter([a,b])
    tokens = list(range(1024))
    hashes = block_hashes(tokens)
    router._record_hash(hashes[-1], 0)
    selected, _ = router.select(tokens, hashes)
    assert selected is a
    a.in_flight_tokens = 10000
    a.in_flight_reqs = 8
    selected, _ = router.select(tokens, hashes)
    assert selected is b


async def test_router_pull_queue_and_cancel():
    from nvblink.serve import ReplicaEndpoint, ReplicaRouter, block_hashes
    class Client:
        connected = True
        ready = {'max_context': 131072, 'gpu_kv_tokens': 200000, 'max_batch': 24}
    fast1 = ReplicaEndpoint('gpu-1', Client(), prefill_weight=1.0, decode_weight=1.0, soft_prompt_cap=None)
    fast2 = ReplicaEndpoint('gpu-3', Client(), prefill_weight=1.0, decode_weight=1.0, soft_prompt_cap=None)
    slow = ReplicaEndpoint('gpu-0,2', Client(), prefill_weight=0.23, decode_weight=0.50, soft_prompt_cap=22528)
    router = ReplicaRouter([fast1, fast2, slow])
    # Fill both fast replicas with large prefills so next cold prompt queues
    t1 = list(range(10000))
    t2 = list(range(10000, 20000))
    ep1, w1 = await router.acquire(t1, block_hashes(t1))
    ep2, w2 = await router.acquire(t2, block_hashes(t2))
    assert {ep1.name, ep2.name} == {'gpu-1', 'gpu-3'}
    # A 30K prompt exceeds slow's cap -> must queue until a fast replica finishes prefill
    t3 = list(range(30000, 60000))
    task3 = asyncio.create_task(router.acquire(t3, block_hashes(t3)))
    await asyncio.sleep(0.01)
    assert not task3.done()
    # Finish prefill on ep1 -> ep1 immediately pulls t3
    ep1.in_flight_prefill_tokens -= w1
    router.on_prefill_done(ep1, w1, len(t1), 10000.0)
    ep3, _ = await asyncio.wait_for(task3, timeout=1.0)
    assert ep3 is ep1
    # Verify cancellation cleans queued item cleanly
    t4 = list(range(60000, 90000))
    task4 = asyncio.create_task(router.acquire(t4, block_hashes(t4)))
    await asyncio.sleep(0.01)
    assert not task4.done()
    task4.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task4
    assert len(router._cold_queue) == 0


async def test_router_no_short_prompt_vacuuming(monkeypatch):
    import time as real_time
    import nvblink.serve as serve_mod
    from nvblink.serve import ReplicaEndpoint, ReplicaRouter, block_hashes
    class Client:
        connected = True
        ready = {'max_context': 131072, 'gpu_kv_tokens': 200000, 'max_batch': 48}

    clock = [1000.0]
    class FakeTime:
        monotonic = staticmethod(lambda: clock[0])
        time = staticmethod(real_time.time)
    monkeypatch.setattr(serve_mod, 'time', FakeTime)

    g1 = ReplicaEndpoint('gpu-1', Client(), prefill_weight=1.0, decode_weight=1.0)
    g3 = ReplicaEndpoint('gpu-3', Client(), prefill_weight=1.0, decode_weight=1.0)
    router = ReplicaRouter([g1, g3])

    # gpu-1 takes a large 50K prompt (~4.6s); 12 short 2.1K prompts arrive while gpu-1 is busy.
    big = list(range(50000))
    ep_big, w_big = await router.acquire(big, block_hashes(big))
    assert ep_big is g1

    shorts = [list(range(100000 + k * 3000, 100000 + k * 3000 + 2100)) for k in range(12)]
    tasks = [asyncio.create_task(router.acquire(t, block_hashes(t))) for t in shorts]
    await asyncio.sleep(0.01)

    # At t=0: gpu-3 pulls up to 3 shorts (reaching +2 ahead of gpu-1), then holds the rest.
    done_t0 = [t for t in tasks if t.done()]
    assert len(done_t0) == 3
    assert len(router._cold_queue) == 9
    assert g3.ahead_hold_ts == clock[0]

    # Even as gpu-3 completes all 3 shorts in 40ms each and becomes idle, it must NOT vacuum
    # the remaining 9 shorts sequentially while gpu-1 is still prefilling its 50K prompt.
    for t in done_t0:
        clock[0] += 0.04
        ep, w = t.result()
        assert ep is g3
        ep.in_flight_prefill_tokens -= w
        router.on_prefill_done(ep, w, 2100, 10900.0)
    await asyncio.sleep(0.01)
    assert g3.in_flight_prefill_reqs == 0
    assert len(router._cold_queue) == 9

    # Over t=1s, 2s, 3s, 4s while gpu-1 is still busy, gpu-3 pulls at most 1 prompt per second
    # (paced progress with no thundering herd).
    for step in range(1, 5):
        clock[0] = 1000.0 + step
        router.pump_cold_queue()
        await asyncio.sleep(0.01)
        newly_done = [t for t in tasks if t.done()]
        assert len(newly_done) == 3 + step
        ep, w = newly_done[-1].result()
        assert ep is g3
        clock[0] += 0.04
        ep.in_flight_prefill_tokens -= w
        router.on_prefill_done(ep, w, 2100, 10900.0)
    assert len(router._cold_queue) == 5

    # At t=4.6s gpu-1 finishes its 50K prompt and takes the remaining 5 shorts -> balanced 6 vs 7!
    reported = set(done_t0) | {t for t in tasks if t.done()}
    clock[0] = 1004.6
    g1.in_flight_prefill_tokens -= w_big
    router.on_prefill_done(g1, w_big, 50000, 10900.0)
    for _ in range(32):
        await asyncio.sleep(0.01)
        newly = [t for t in tasks if t.done() and t not in reported]
        for t in newly:
            reported.add(t)
            ep, w = t.result()
            clock[0] += 0.04
            ep.in_flight_prefill_tokens -= w
            router.on_prefill_done(ep, w, 308, 10900.0)
        if len(reported) == len(tasks):
            break
    assert len(reported) == len(tasks)
    homes = {'gpu-1': 1, 'gpu-3': 0}
    for t in tasks:
        ep, _ = t.result()
        homes[ep.name] += 1
    assert homes == {'gpu-1': 6, 'gpu-3': 7}
    assert g1.ahead_hold_ts is None and g3.ahead_hold_ts is None


async def test_router_staggered_turn0_and_hetero_fast_balance():
    from nvblink.serve import ReplicaEndpoint, ReplicaRouter, block_hashes
    class Client:
        connected = True
        ready = {'max_context': 131072, 'gpu_kv_tokens': 200000, 'max_batch': 48}

    # Identical fast GPUs with staggered arrivals (all prior agents in client think-time): exact 23/22 split.
    g1 = ReplicaEndpoint('gpu-1', Client(), prefill_weight=1.0, decode_weight=1.0)
    g3 = ReplicaEndpoint('gpu-3', Client(), prefill_weight=1.0, decode_weight=1.0)
    router = ReplicaRouter([g1, g3])
    counts = {'gpu-1': 0, 'gpu-3': 0}
    for k in range(45):
        toks = list(range(200000 + k * 3000, 200000 + k * 3000 + 2100))
        ep, w = await router.acquire(toks, block_hashes(toks))
        counts[ep.name] += 1
        # Simulate slight floating-point residue before prefill completion + full request completion.
        ep.in_flight_prefill_tokens -= (w - 1e-12)
        router.on_prefill_done(ep, w, len(toks), 10000.0)
        assert ep.in_flight_prefill_tokens == 0.0
        router.on_decode_done(ep, 64, 400.0)
        ep.in_flight_reqs -= 1
        ep.in_flight_tokens -= len(toks)
    assert abs(counts['gpu-1'] - counts['gpu-3']) == 1

    # Heterogeneous fast GPUs (0.5 vs 0.3 -> 1.0:0.6 ratio, verifying scale invariance): 25/15 split.
    fast_hi = ReplicaEndpoint('fast-hi', Client(), prefill_weight=0.5, decode_weight=0.5)
    fast_lo = ReplicaEndpoint('fast-lo', Client(), prefill_weight=0.3, decode_weight=0.3)
    hrouter = ReplicaRouter([fast_hi, fast_lo])
    hcounts = {'fast-hi': 0, 'fast-lo': 0}
    for k in range(40):
        toks = list(range(500000 + k * 3000, 500000 + k * 3000 + 2100))
        ep, w = await hrouter.acquire(toks, block_hashes(toks))
        hcounts[ep.name] += 1
        ep.in_flight_prefill_tokens -= w
        hrouter.on_prefill_done(ep, w, len(toks), 10000.0 if ep is fast_hi else 6000.0)
        hrouter.on_decode_done(ep, 64, 400.0)
        ep.in_flight_reqs -= 1
        ep.in_flight_tokens -= len(toks)
    assert hcounts == {'fast-hi': 25, 'fast-lo': 15}

    # Equal startup weights that diverge in observed prefill speed (10K vs 5K tok/s) adapt resident share.
    eq_fast = ReplicaEndpoint('eq-fast', Client(), prefill_weight=1.0, decode_weight=1.0)
    eq_slow = ReplicaEndpoint('eq-slow', Client(), prefill_weight=1.0, decode_weight=1.0)
    erouter = ReplicaRouter([eq_fast, eq_slow])
    ecounts = {'eq-fast': 0, 'eq-slow': 0}
    for k in range(40):
        toks = list(range(700000 + k * 3000, 700000 + k * 3000 + 2100))
        ep, w = await erouter.acquire(toks, block_hashes(toks))
        ecounts[ep.name] += 1
        ep.in_flight_prefill_tokens -= w
        erouter.on_prefill_done(ep, w, len(toks), 10000.0 if ep is eq_fast else 5000.0)
        erouter.on_decode_done(ep, 64, 400.0)
        ep.in_flight_reqs -= 1
        ep.in_flight_tokens -= len(toks)
    assert eq_fast.prefill_weight > eq_slow.prefill_weight * 1.4
    assert ecounts['eq-fast'] >= ecounts['eq-slow'] + 6


async def test_router_cancel_after_dispatch_rolls_back_sticky():
    from nvblink.serve import ReplicaEndpoint, ReplicaRouter, block_hashes, _find_system_checkpoint_hash
    class Client:
        connected = True
        ready = {'max_context': 131072, 'gpu_kv_tokens': 200000, 'max_batch': 24}
    g1 = ReplicaEndpoint('gpu-1', Client())
    g3 = ReplicaEndpoint('gpu-3', Client())
    router = ReplicaRouter([g1, g3], max_hashes=4)
    # Seed an unrelated hash entry to verify cancellation cannot destructively evict/corrupt LRU state.
    sentinel_hash = hash(('sentinel', 1))
    router._record_hash(sentinel_hash, 1)

    t1 = list(range(10000))
    t2 = list(range(10000, 20000))
    ep1, w1 = await router.acquire(t1, block_hashes(t1))
    ep2, w2 = await router.acquire(t2, block_hashes(t2))
    assert ep1 is g1 and ep2 is g3

    t3 = list(range(30000, 40000))
    t3[95] = 200008
    h3 = block_hashes(t3)
    sys_h3 = _find_system_checkpoint_hash(t3, h3)
    assert sys_h3 is not None
    task3 = asyncio.create_task(router.acquire(t3, h3))
    await asyncio.sleep(0.01)
    assert not task3.done()

    sa_before = g1.sticky_agents
    sw_before = g1.sticky_work
    # Finishing ep1 resolves task3's inner future synchronously; cancelling task3 before it resumes rolls back
    # sticky state and leaves neither prompt nor system hashes published.
    g1.in_flight_prefill_tokens -= w1
    router.on_prefill_done(g1, w1, len(t1), 10000.0)
    assert g1.in_flight_prefill_reqs == 1
    task3.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task3
    assert g1.in_flight_prefill_reqs == 0
    assert g1.in_flight_prefill_tokens == 0.0
    assert g1.in_flight_reqs == 1
    assert g1.sticky_agents == pytest.approx(sa_before, abs=1e-2)
    assert g1.sticky_work == pytest.approx(sw_before, abs=1e-2)
    assert h3[-1] not in router.hash_to_replicas
    assert sys_h3 not in router.sys_hash_to_replicas
    assert sentinel_hash in router.hash_to_replicas

    # Retrying the same prompt must NOT masquerade as a warm hit: full prefill work and +1 resident agent,
    # and once acquire() hands off cleanly both hashes are published.
    ep3, w3 = await router.acquire(t3, h3)
    assert ep3 is g1
    assert w3 > 10000.0
    assert g1.sticky_agents == pytest.approx(sa_before + 1.0, abs=1e-2)
    assert 0 in router.hash_to_replicas.get(h3[-1], set())
    assert 0 in router.sys_hash_to_replicas.get(sys_h3, set())


async def test_router_ineligible_peer_and_aged_active_load(monkeypatch):
    import time as real_time
    import nvblink.serve as serve_mod
    from nvblink.serve import ReplicaEndpoint, ReplicaRouter, block_hashes
    class MidKvClient:
        connected = True
        ready = {'max_context': 131072, 'gpu_kv_tokens': 2500, 'max_batch': 24}
    class BigClient:
        connected = True
        ready = {'max_context': 131072, 'gpu_kv_tokens': 200000, 'max_batch': 24}

    clock = [2000.0]
    class FakeTime:
        monotonic = staticmethod(lambda: clock[0])
        time = staticmethod(real_time.time)
    monkeypatch.setattr(serve_mod, 'time', FakeTime)

    # Peer ineligible for a prompt (smaller KV pool) must not throttle big peer from taking it,
    # even when a separate smaller prompt in the same queue IS eligible on the small peer.
    small = ReplicaEndpoint('small', MidKvClient())
    big = ReplicaEndpoint('big', BigClient())
    small.sticky_agents = 1.0
    small.sticky_ts = clock[0]
    small.in_flight_reqs = 1
    small.in_flight_prefill_reqs = 1
    small.in_flight_prefill_tokens = 10000.0
    big.sticky_agents = 5.0
    big.sticky_ts = clock[0]
    router = ReplicaRouter([small, big])
    p_shared = list(range(4000, 4512))
    p_big_only = list(range(8000, 10048))
    t_shared = asyncio.create_task(router.acquire(p_shared, block_hashes(p_shared)))
    t_big = asyncio.create_task(router.acquire(p_big_only, block_hashes(p_big_only)))
    await asyncio.sleep(0.01)
    # big must immediately pull the big-only prompt while holding the shared prompt for small,
    # and a subsequent big-only arrival must NOT reset the hold deadline for the queued shared prompt.
    assert t_big.done() and not t_shared.done()
    ep_big, w_big = t_big.result()
    assert ep_big is big and big.in_flight_prefill_reqs == 1
    first_hold_ts = big.ahead_hold_ts
    assert first_hold_ts == clock[0]
    clock[0] += 0.6
    p_big_only_2 = list(range(12000, 14048))
    ep_big2, _ = await router.acquire(p_big_only_2, block_hashes(p_big_only_2))
    assert ep_big2 is big and not t_shared.done()
    assert big.ahead_hold_ts == first_hold_ts
    clock[0] += 0.45  # total 1.05s since first_hold_ts -> shared prompt releases on paced fallback
    router.pump_cold_queue()
    ep_shared, _ = await asyncio.wait_for(t_shared, timeout=1.0)
    assert ep_shared is big

    # Ungated ready peer must take priority over an ahead peer whose hold timer has expired.
    a = ReplicaEndpoint('a', BigClient())
    b = ReplicaEndpoint('b', BigClient())
    a.sticky_agents = 5.0
    a.sticky_ts = clock[0]
    a.ahead_hold_ts = clock[0] - 2.0  # expired hold, idle prefill
    b.sticky_agents = 1.0
    b.sticky_ts = clock[0]
    b.in_flight_reqs = 1
    b.in_flight_prefill_reqs = 1
    b.in_flight_prefill_tokens = 2000.0  # < 8192, so b is ready and ungated
    router_prio = ReplicaRouter([a, b])
    p_prio = list(range(20000, 22048))
    ep_prio, _ = await router_prio.acquire(p_prio, block_hashes(p_prio))
    assert ep_prio is b

    # Aged active decode conversations (high in_flight_reqs, decayed sticky_agents) still deflect new cold arrivals.
    g1 = ReplicaEndpoint('gpu-1', BigClient())
    g3 = ReplicaEndpoint('gpu-3', BigClient())
    g1.in_flight_reqs = 8
    g1.sticky_agents = 0.5
    g1.sticky_ts = clock[0]
    g3.in_flight_reqs = 2
    g3.sticky_agents = 2.0
    g3.sticky_ts = clock[0]
    router2 = ReplicaRouter([g1, g3])
    p3 = list(range(10000, 12048))
    ep3, _ = await router2.acquire(p3, block_hashes(p3))
    assert ep3 is g3


async def test_router_busy_pump_skips_eligibility_scans():
    from nvblink.serve import ReplicaEndpoint, ReplicaRouter, block_hashes
    class Client:
        connected = True
        ready = {'max_context': 131072, 'gpu_kv_tokens': 200000, 'max_batch': 24}
    g1 = ReplicaEndpoint('gpu-1', Client())
    g3 = ReplicaEndpoint('gpu-3', Client())
    router = ReplicaRouter([g1, g3])

    # Saturate both replicas with long prefills (>= 8192 tokens).
    b1 = list(range(12000))
    b2 = list(range(20000, 32000))
    ep1, w1 = await router.acquire(b1, block_hashes(b1))
    ep2, w2 = await router.acquire(b2, block_hashes(b2))
    assert {ep1.name, ep2.name} == {'gpu-1', 'gpu-3'}

    calls = [0]
    orig_elig = router._eligible_for_item
    def counted_elig(item, connected):
        calls[0] += 1
        return orig_elig(item, connected)
    router._eligible_for_item = counted_elig

    # Burst of 20 cold arrivals while all replicas are busy must do ZERO eligibility scans and arm no hold timer.
    tasks = [
        asyncio.create_task(router.acquire(list(range(50000 + k * 5000, 50000 + k * 5000 + 2048)), block_hashes(list(range(50000 + k * 5000, 50000 + k * 5000 + 2048)))))
        for k in range(20)
    ]
    await asyncio.sleep(0.01)
    assert len(router._cold_queue) == 20
    assert calls[0] == 0
    assert router._hold_timer is None

    # Waiting past acquire()'s 250ms disconnect-check timeout must NOT re-pump the queue per waiter.
    pump_calls = [0]
    orig_pump = router.pump_cold_queue
    def counted_pump():
        pump_calls[0] += 1
        return orig_pump()
    router.pump_cold_queue = counted_pump
    await asyncio.sleep(0.32)
    assert pump_calls[0] == 0
    assert calls[0] == 0
    router.pump_cold_queue = orig_pump

    # Finishing one prefill wakes the queue and computes each queued item's eligibility at most once per pump,
    # arming ONE shared hold timer once ep1 reaches the ahead-lead threshold.
    ep1.in_flight_prefill_tokens -= w1
    router.on_prefill_done(ep1, w1, 12000, 10000.0)
    await asyncio.sleep(0.01)
    assert 0 < calls[0] <= 20
    assert len(router._cold_queue) < 20
    first_timer = router._hold_timer
    assert first_timer is not None

    # Additional waiter polling past 250ms does not call pump_cold_queue or re-arm the single shared timer.
    pump_calls[0] = 0
    router.pump_cold_queue = counted_pump
    await asyncio.sleep(0.32)
    assert pump_calls[0] == 0
    assert router._hold_timer is first_timer
    router.pump_cold_queue = orig_pump

    for t in tasks:
        if not t.done():
            t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    assert router._hold_timer is None

    # All-zero-prefill max_batch saturation fallback still dispatches cleanly.
    g1.in_flight_prefill_reqs = 0
    g1.in_flight_prefill_tokens = 0.0
    g1.in_flight_reqs = 24
    g3.in_flight_prefill_reqs = 0
    g3.in_flight_prefill_tokens = 0.0
    g3.in_flight_reqs = 24
    p_fb = list(range(900000, 902048))
    ep_fb, _ = await router.acquire(p_fb, block_hashes(p_fb))
    assert ep_fb in (g1, g3)


async def test_router_shared_hold_timer_fires_once_at_deadline():
    from nvblink.serve import ReplicaEndpoint, ReplicaRouter, block_hashes
    class Client:
        connected = True
        ready = {'max_context': 131072, 'gpu_kv_tokens': 200000, 'max_batch': 48}
    g1 = ReplicaEndpoint('gpu-1', Client())
    g3 = ReplicaEndpoint('gpu-3', Client())
    router = ReplicaRouter([g1, g3])

    big = list(range(50000))
    ep_big, _ = await router.acquire(big, block_hashes(big))
    assert ep_big is g1

    shorts = [list(range(800000 + k * 3000, 800000 + k * 3000 + 2100)) for k in range(5)]
    tasks = [asyncio.create_task(router.acquire(t, block_hashes(t))) for t in shorts]
    await asyncio.sleep(0.01)
    assert len([t for t in tasks if t.done()]) == 3
    assert len(router._cold_queue) == 2
    assert router._hold_timer is not None

    # Wait for the single shared 1.0s hold timer to fire and release exactly 1 prompt (not both).
    done_before = {t for t in tasks if t.done()}
    pending = [t for t in tasks if not t.done()]
    # Free g3's prefill tokens so it's ready when the shared timer fires.
    for t in done_before:
        ep, w = t.result()
        ep.in_flight_prefill_tokens -= w
        router.on_prefill_done(ep, w, 2100, 10000.0)
    await asyncio.sleep(1.1)
    done_after = [t for t in pending if t.done()]
    assert len(done_after) == 1
    assert len(router._cold_queue) == 1
    assert router._hold_timer is not None

    for t in tasks:
        if not t.done():
            t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    assert router._hold_timer is None


async def test_router_slow_cold_start_respects_fast_hold(monkeypatch):
    import time as real_time
    import nvblink.serve as serve_mod
    from nvblink.serve import ReplicaEndpoint, ReplicaRouter, block_hashes

    class Client:
        connected = True
        def __init__(self, kv=200000, mb=24):
            self.ready = {'max_context': 131072, 'gpu_kv_tokens': kv, 'max_batch': mb}

    clock = [3000.0]
    class FakeTime:
        monotonic = staticmethod(lambda: clock[0])
        time = staticmethod(real_time.time)
    monkeypatch.setattr(serve_mod, 'time', FakeTime)

    # 1. Light load: fast1 on 50K (1 agent), fast2 has 3 short 2048-tok prefills (6.1K < 8K, 3 agents),
    #    slow is idle. A 4th 2048-tok prompt is held by fast2 and must NOT spill via cold_start_ok to slow.
    fast1 = ReplicaEndpoint('gpu-1', Client(), prefill_weight=1.0, decode_weight=1.0, soft_prompt_cap=None)
    fast2 = ReplicaEndpoint('gpu-3', Client(), prefill_weight=1.0, decode_weight=1.0, soft_prompt_cap=None)
    slow = ReplicaEndpoint('gpu-0,2', Client(), prefill_weight=0.23, decode_weight=0.50, soft_prompt_cap=22528)
    router = ReplicaRouter([fast1, fast2, slow])

    big = list(range(50000))
    ep_big, w_big = await router.acquire(big, block_hashes(big))
    assert ep_big is fast1
    s_tasks = [asyncio.create_task(router.acquire(list(range(100000 + k * 4000, 100000 + k * 4000 + 2048)), block_hashes(list(range(100000 + k * 4000, 100000 + k * 4000 + 2048))))) for k in range(4)]
    await asyncio.sleep(0.01)
    assert len([t for t in s_tasks if t.done()]) == 3
    assert all(t.result()[0] is fast2 for t in s_tasks if t.done())
    assert slow.in_flight_reqs == 0 and slow.in_flight_prefill_reqs == 0
    assert router._hold_timer is not None

    # 1a. If lagging fast1 finishes before the 1s deadline, fast1 takes the held 4th prompt.
    held = [t for t in s_tasks if not t.done()][0]
    clock[0] += 0.4
    fast1.in_flight_prefill_tokens -= w_big
    router.on_prefill_done(fast1, w_big, 50000, 10000.0)
    ep_held, _ = await asyncio.wait_for(held, timeout=1.0)
    assert ep_held is fast1 and slow.in_flight_reqs == 0

    # 1b. If fast1 stays busy past 1.0s, the paced hold expires and releases to fast2 (still not slow).
    fast1_b = ReplicaEndpoint('gpu-1', Client(), prefill_weight=1.0, decode_weight=1.0, soft_prompt_cap=None)
    fast2_b = ReplicaEndpoint('gpu-3', Client(), prefill_weight=1.0, decode_weight=1.0, soft_prompt_cap=None)
    slow_b = ReplicaEndpoint('gpu-0,2', Client(), prefill_weight=0.23, decode_weight=0.50, soft_prompt_cap=22528)
    router_b = ReplicaRouter([fast1_b, fast2_b, slow_b])
    await router_b.acquire(big, block_hashes(big))
    b_tasks = [asyncio.create_task(router_b.acquire(list(range(200000 + k * 4000, 200000 + k * 4000 + 2048)), block_hashes(list(range(200000 + k * 4000, 200000 + k * 4000 + 2048))))) for k in range(4)]
    await asyncio.sleep(0.01)
    held_b = [t for t in b_tasks if not t.done()][0]
    assert slow_b.in_flight_reqs == 0
    clock[0] += 1.05
    router_b.pump_cold_queue()
    ep_held_b, _ = await asyncio.wait_for(held_b, timeout=1.0)
    assert ep_held_b is fast2_b and slow_b.in_flight_reqs == 0

    # 2. Genuine saturation: calibrated est_slow_s <= est_fast_s still spills a short prompt to slow
    #    even while fast2 is holding (and even when slow already has 1 active decode so cold_start_ok is off).
    fast1_s = ReplicaEndpoint('gpu-1', Client(), prefill_weight=1.0, decode_weight=1.0, soft_prompt_cap=None)
    fast2_s = ReplicaEndpoint('gpu-3', Client(), prefill_weight=1.0, decode_weight=1.0, soft_prompt_cap=None)
    slow_s = ReplicaEndpoint('gpu-0,2', Client(), prefill_weight=0.23, decode_weight=0.50, soft_prompt_cap=22528)
    slow_s.in_flight_reqs = 1
    router_s = ReplicaRouter([fast1_s, fast2_s, slow_s])
    await router_s.acquire(big, block_hashes(big))
    sat_tasks = [asyncio.create_task(router_s.acquire(list(range(300000 + k * 5000, 300000 + k * 5000 + 2048)), block_hashes(list(range(300000 + k * 5000, 300000 + k * 5000 + 2048))))) for k in range(3)]
    await asyncio.sleep(0.01)
    # Queue one 2048-tok prompt + 35 x 4096-tok prompts so est_fast_s exceeds est_slow_s (~10.6s).
    short_spill = asyncio.create_task(router_s.acquire(list(range(900000, 902048)), block_hashes(list(range(900000, 902048)))))
    deep_tasks = [asyncio.create_task(router_s.acquire(list(range(400000 + k * 5000, 400000 + k * 5000 + 4096)), block_hashes(list(range(400000 + k * 5000, 400000 + k * 5000 + 4096))))) for k in range(35)]
    await asyncio.sleep(0.01)
    assert slow_s.in_flight_prefill_reqs == 1
    assert short_spill.done() and short_spill.result()[0] is slow_s
    for t in sat_tasks + deep_tasks:
        if not t.done():
            t.cancel()
    await asyncio.gather(*sat_tasks, *deep_tasks, return_exceptions=True)

    # 3. Ordinary two-fully-busy-fast cold start AND disjoint-KV fast hold still allow cold_start_ok on idle slow.
    fast_small_kv = ReplicaEndpoint('gpu-small-kv', Client(kv=3000), prefill_weight=1.0, decode_weight=1.0, soft_prompt_cap=None)
    fast_big_kv = ReplicaEndpoint('gpu-big-kv', Client(kv=200000), prefill_weight=1.0, decode_weight=1.0, soft_prompt_cap=None)
    slow_c = ReplicaEndpoint('gpu-0,2', Client(kv=200000), prefill_weight=0.23, decode_weight=0.50, soft_prompt_cap=22528)
    router_c = ReplicaRouter([fast_small_kv, fast_big_kv, slow_c])
    await router_c.acquire(big, block_hashes(big))  # goes to fast_big_kv (only fast replica with enough KV)
    # fast_small_kv takes 3 short 1024-tok prompts (< 3000*0.88=2640 KV), then holds a 4th 1024-tok prompt.
    c_tasks = [asyncio.create_task(router_c.acquire(list(range(600000 + k * 2000, 600000 + k * 2000 + 1024)), block_hashes(list(range(600000 + k * 2000, 600000 + k * 2000 + 1024))))) for k in range(4)]
    await asyncio.sleep(0.01)
    assert slow_c.in_flight_reqs == 0
    # A 4096-tok prompt fits fast_big_kv and slow_c, NOT fast_small_kv -> cold_start_ok MUST still dispatch to idle slow_c!
    p_mid = list(range(700000, 704096))
    ep_mid, _ = await asyncio.wait_for(router_c.acquire(p_mid, block_hashes(p_mid)), timeout=1.0)
    assert ep_mid is slow_c
    for t in c_tasks:
        if not t.done():
            t.cancel()
    await asyncio.gather(*c_tasks, return_exceptions=True)

    # 4. Ordinary two-fully-busy-fast (>= 8K each) cold start still triggers cold_start_ok on idle slow.
    f1_full = ReplicaEndpoint('gpu-1', Client(), prefill_weight=1.0, decode_weight=1.0, soft_prompt_cap=None)
    f2_full = ReplicaEndpoint('gpu-3', Client(), prefill_weight=1.0, decode_weight=1.0, soft_prompt_cap=None)
    slow_d = ReplicaEndpoint('gpu-0,2', Client(), prefill_weight=0.23, decode_weight=0.50, soft_prompt_cap=22528)
    router_d = ReplicaRouter([f1_full, f2_full, slow_d])
    await router_d.acquire(list(range(12000)), block_hashes(list(range(12000))))
    await router_d.acquire(list(range(20000, 32000)), block_hashes(list(range(20000, 32000))))
    ep_cs, _ = await asyncio.wait_for(router_d.acquire(list(range(80000, 82048)), block_hashes(list(range(80000, 82048)))), timeout=1.0)
    assert ep_cs is slow_d
