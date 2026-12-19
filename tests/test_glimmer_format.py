import json
from pathlib import Path
import pytest
from nvblink.glimmer_format import GlimmerFormat, GlimmerStreamParser, MODEL_DIR

@pytest.fixture(scope='module')
def fmt():
    path = MODEL_DIR if MODEL_DIR.exists() else Path('muse-inference/tokenizers/glimmer_1_5')
    if not (path / 'tokenizer.json').exists(): pytest.skip('Glimmer tokenizer unavailable')
    return GlimmerFormat(path)

@pytest.mark.parametrize(('effort','strength'), [('low',8),('medium',32),('high',256),('xhigh',512)])
def test_template(fmt, effort, strength):
    text = fmt.render_prompt([{'role':'user','content':'hello'}], reasoning_effort=effort)
    assert f'Reasoning strength: {strength}.' in text
    assert text.endswith('<|start|>assistant')


def parse(fmt, text, stop=None):
    p = GlimmerStreamParser(fmt.tokenizer, stop)
    events = []
    for t in fmt.tokenizer.encode(text, add_special_tokens=False).ids:
        events.extend(p.feed([t]))
    events.extend(p.finish())
    return p, events


def test_stream(fmt):
    p, events = parse(fmt, ' to=self<|message|>think<|eom|><|start|>assistant to=user<|message|>hello STOP secret<|eot|>', 'STOP')
    assert ''.join(x.get('reasoning_content','') for x in events) == 'think'
    assert ''.join(x.get('content','') for x in events) == 'hello '
    assert p.stopped


def test_tools(fmt):
    p, events = parse(fmt, ' to=foo<|message|><atem:function_calls><atem:invoke name="foo"><atem:parameter name="x">[1,2]</atem:parameter><atem:parameter name="s"> abc </atem:parameter></atem:invoke></atem:function_calls><|eot|>')
    call = next(x['tool_calls'][0] for x in events if 'tool_calls' in x)
    assert call['function']['name'] == 'foo'
    assert json.loads(call['function']['arguments']) == {'x':[1,2], 's':' abc '}
    assert p.finish_reason('stop') == 'tool_calls'
