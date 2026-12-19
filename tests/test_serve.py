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
