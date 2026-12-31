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


async def test_router_no_short_prompt_vacuuming():
    from nvblink.serve import ReplicaEndpoint, ReplicaRouter, block_hashes
    class Client:
        connected = True
        ready = {'max_context': 131072, 'gpu_kv_tokens': 200000, 'max_batch': 48}
    g1 = ReplicaEndpoint('gpu-1', Client(), prefill_weight=1.0, decode_weight=1.0)
    g3 = ReplicaEndpoint('gpu-3', Client(), prefill_weight=1.0, decode_weight=1.0)
    router = ReplicaRouter([g1, g3])

    # gpu-1 takes a large 50K prompt; 12 short 2.1K prompts arrive while gpu-1 is busy.
    big = list(range(50000))
    ep_big, w_big = await router.acquire(big, block_hashes(big))
    assert ep_big is g1

    shorts = [list(range(100000 + k * 3000, 100000 + k * 3000 + 2100)) for k in range(12)]
    tasks = [asyncio.create_task(router.acquire(t, block_hashes(t))) for t in shorts]
    await asyncio.sleep(0.01)

    # gpu-3 packs at most 2 short prompts (<4K prefill), leaving 10 queued rather than vacuuming 4.
    done_initial = [t for t in tasks if t.done()]
    assert len(done_initial) == 2
    assert g3.in_flight_prefill_reqs == 2
    assert len(router._cold_queue) == 10

    # Finishing 1 of gpu-3's two short prompts while ahead of gpu-1 does not pack another.
    ep_s0, w_s0 = done_initial[0].result()
    assert ep_s0 is g3
    g3.in_flight_prefill_tokens -= w_s0
    router.on_prefill_done(g3, w_s0, 2100, 10000.0)
    await asyncio.sleep(0.01)
    assert g3.in_flight_prefill_reqs == 1
    assert len(router._cold_queue) == 10

    # Finishing gpu-3's second short prompt lets idle gpu-3 pull exactly 1 prompt (no starvation, no packing while ahead).
    ep_s1, w_s1 = done_initial[1].result()
    assert ep_s1 is g3
    g3.in_flight_prefill_tokens -= w_s1
    router.on_prefill_done(g3, w_s1, 2100, 10000.0)
    await asyncio.sleep(0.01)
    assert g3.in_flight_prefill_reqs == 1
    assert len(router._cold_queue) == 9

    # Once gpu-1 finishes its 50K prompt, trailing gpu-1 packs 2 short prompts (catching up to 3 agents),
    # which removes gpu-3's lead so gpu-3 also packs its 2nd prompt (both GPUs now running 2 packed prompts).
    g1.in_flight_prefill_tokens -= w_big
    router.on_prefill_done(g1, w_big, 50000, 10000.0)
    await asyncio.sleep(0.01)
    assert g1.in_flight_prefill_reqs == 2
    assert g3.in_flight_prefill_reqs == 2
    assert len(router._cold_queue) == 6

    for t in tasks:
        if not t.done():
            t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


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

    # Heterogeneous fast GPUs (2.0 vs 1.2 -> same 1.0:0.6 ratio, verifying scale invariance): 25/15 split.
    fast_hi = ReplicaEndpoint('fast-hi', Client(), prefill_weight=2.0, decode_weight=2.0)
    fast_lo = ReplicaEndpoint('fast-lo', Client(), prefill_weight=1.2, decode_weight=1.2)
    hrouter = ReplicaRouter([fast_hi, fast_lo])
    hcounts = {'fast-hi': 0, 'fast-lo': 0}
    for k in range(40):
        toks = list(range(500000 + k * 3000, 500000 + k * 3000 + 2100))
        ep, w = await hrouter.acquire(toks, block_hashes(toks))
        hcounts[ep.name] += 1
        ep.in_flight_prefill_tokens -= w
        hrouter.on_prefill_done(ep, w, len(toks), 10000.0)
        hrouter.on_decode_done(ep, 64, 400.0)
        ep.in_flight_reqs -= 1
        ep.in_flight_tokens -= len(toks)
    assert hcounts == {'fast-hi': 25, 'fast-lo': 15}


async def test_router_cancel_after_dispatch_rolls_back_sticky():
    from nvblink.serve import ReplicaEndpoint, ReplicaRouter, block_hashes
    class Client:
        connected = True
        ready = {'max_context': 131072, 'gpu_kv_tokens': 200000, 'max_batch': 24}
    g1 = ReplicaEndpoint('gpu-1', Client())
    g3 = ReplicaEndpoint('gpu-3', Client())
    router = ReplicaRouter([g1, g3])

    t1 = list(range(10000))
    t2 = list(range(10000, 20000))
    ep1, w1 = await router.acquire(t1, block_hashes(t1))
    ep2, w2 = await router.acquire(t2, block_hashes(t2))
    assert ep1 is g1 and ep2 is g3

    t3 = list(range(30000, 40000))
    task3 = asyncio.create_task(router.acquire(t3, block_hashes(t3)))
    await asyncio.sleep(0.01)
    assert not task3.done()

    sa_before = g1.sticky_agents
    sw_before = g1.sticky_work
    # Finishing ep1 resolves task3's inner future synchronously; cancelling task3 before it resumes rolls back sticky state.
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


async def test_router_ineligible_peer_and_aged_active_load():
    import time
    from nvblink.serve import ReplicaEndpoint, ReplicaRouter, block_hashes
    class MidKvClient:
        connected = True
        ready = {'max_context': 131072, 'gpu_kv_tokens': 2500, 'max_batch': 24}
    class BigClient:
        connected = True
        ready = {'max_context': 131072, 'gpu_kv_tokens': 200000, 'max_batch': 24}

    # Peer ineligible for a prompt (smaller KV pool) must not throttle big peer from packing it,
    # even when a separate smaller prompt in the same queue IS eligible on the small peer.
    small = ReplicaEndpoint('small', MidKvClient())
    big = ReplicaEndpoint('big', BigClient())
    # small is busy prefilling a 10K prompt (1 agent); big already has 5 agents and 1 short 1K prefill (<4K).
    small.sticky_agents = 1.0
    small.sticky_ts = time.monotonic()
    small.in_flight_reqs = 1
    small.in_flight_prefill_reqs = 1
    small.in_flight_prefill_tokens = 10000.0
    big.sticky_agents = 5.0
    big.sticky_ts = time.monotonic()
    router = ReplicaRouter([small, big])
    # First short prompt (1024 tok) goes to idle big; then queue both a shared-eligible prompt (512 tok, fits
    # small's 2500*0.88=2200 KV cap) and a big-only prompt (2048 tok, needs 2048+512+64=2624 > 2200).
    p0 = list(range(1024))
    ep0, _ = await router.acquire(p0, block_hashes(p0))
    assert ep0 is big and big.in_flight_prefill_reqs == 1
    p_shared = list(range(4000, 4512))
    p_big_only = list(range(8000, 10048))
    t_shared = asyncio.create_task(router.acquire(p_shared, block_hashes(p_shared)))
    t_big = asyncio.create_task(router.acquire(p_big_only, block_hashes(p_big_only)))
    await asyncio.sleep(0.01)
    # big must pack the big-only prompt while leaving the shared prompt queued for small.
    assert t_big.done() and not t_shared.done()
    ep_big, _ = t_big.result()
    assert ep_big is big and big.in_flight_prefill_reqs == 2
    t_shared.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t_shared

    # Aged active decode conversations (high in_flight_reqs, decayed sticky_agents) still deflect new cold arrivals.
    g1 = ReplicaEndpoint('gpu-1', BigClient())
    g3 = ReplicaEndpoint('gpu-3', BigClient())
    now = time.monotonic()
    g1.in_flight_reqs = 8
    g1.sticky_agents = 0.5
    g1.sticky_ts = now
    g3.in_flight_reqs = 2
    g3.sticky_agents = 2.0
    g3.sticky_ts = now
    router2 = ReplicaRouter([g1, g3])
    p3 = list(range(10000, 12048))
    ep3, _ = await router2.acquire(p3, block_hashes(p3))
    assert ep3 is g3
