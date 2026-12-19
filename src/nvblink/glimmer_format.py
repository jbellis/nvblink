"""Muse 1.5 Glimmer prompt rendering and incremental response parsing."""
import codecs
from collections import OrderedDict
import json
import uuid
import weakref
from pathlib import Path

from jinja2 import Environment, nodes
from jinja2.ext import Extension
from tokenizers import Tokenizer

MODEL_DIR = Path('/nfs/morannon/ssd/models/Muse-Glimmer-1.5-30B-NVFP4')


class GenerationTagExtension(Extension):
    tags = {'generation'}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        return nodes.Scope(parser.parse_statements(['name:endgeneration'], drop_needle=True)).set_lineno(lineno)


def _raise(msg):
    raise ValueError(msg)


class GlimmerFormat:
    def __init__(self, model_dir=MODEL_DIR):
        model_dir = Path(model_dir)
        self.tokenizer = Tokenizer.from_file(str(model_dir / 'tokenizer.json'))
        if hasattr(self.tokenizer, 'compile'):
            self.tokenizer = self.tokenizer.compile()
        env = Environment(extensions=[GenerationTagExtension])
        env.globals['raise_exception'] = _raise
        env.filters['tojson'] = lambda value, sort_keys=False, separators=None: json.dumps(value, ensure_ascii=False, sort_keys=sort_keys, separators=separators)
        self.template = env.from_string((model_dir / 'chat_template.jinja').read_text())

    def render_prompt(self, messages, tools=None, reasoning_effort=None):
        normalized = []
        for raw_msg in messages:
            msg = dict(raw_msg)
            if msg.get('role') == 'developer':
                msg['role'] = 'system'
            msg.setdefault('content', None)
            if msg.get('role') == 'assistant':
                if msg.get('reasoning_content') is None and 'reasoning' in msg:
                    msg['reasoning_content'] = msg['reasoning']
                raw_calls = msg.get('tool_calls')
                if raw_calls:
                    calls = []
                    for raw_call in raw_calls:
                        call = dict(raw_call)
                        fn = dict(call['function'])
                        args = fn.get('arguments') or {}
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except ValueError as exc:
                                raise ValueError('Invalid tool call arguments JSON') from exc
                        if not isinstance(args, dict):
                            raise ValueError('Tool call arguments must be an object')
                        fn['arguments'] = args
                        call['function'] = fn
                        calls.append(call)
                    msg['tool_calls'] = calls
            normalized.append(msg)
        return self.template.render(messages=normalized, tools=tools, reasoning_effort=reasoning_effort or 'xhigh', add_generation_prompt=True, bos_token='<|begin_of_text|>')

    def encode_prompt(self, messages, tools=None, reasoning_effort=None):
        return self.tokenizer.encode(self.render_prompt(messages, tools, reasoning_effort), add_special_tokens=False).ids


def _byte_decoder():
    values = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    chars = values[:]
    n = 0
    for b in range(256):
        if b not in values:
            values.append(b)
            chars.append(256 + n)
            n += 1
    return dict(zip(map(chr, chars), values))


_BYTE_MAP = _byte_decoder()
_TOKENIZER_META = weakref.WeakKeyDictionary()
_TOKENIZER_META_FALLBACK = OrderedDict()



import html
import re


class GlimmerStreamParser:
    def __init__(self, tokenizer, stop=None):
        self.tokenizer = tokenizer
        self.stops = [stop] if isinstance(stop, str) else (stop or [])
        self.stops = [s for s in self.stops if s]
        self.state = 'header'
        self.pending = ''
        self.stopped = self.eos = self.has_tool_calls = False
        self.reasoning_tokens = 0
        self.index = 0
        self.decoder = codecs.getincrementaldecoder('utf-8')('replace')

    def _parse(self, final=False):
        events = []
        while self.pending and not (self.stopped or self.eos):
            if self.state == 'header':
                pos = self.pending.find('<|message|>')
                if pos < 0:
                    break
                header, self.pending = self.pending[:pos], self.pending[pos + len('<|message|>'):]
                recipient = header.rsplit('to=', 1)[-1].strip() if 'to=' in header else 'user'
                self.state = 'reasoning' if recipient == 'self' else 'content' if recipient in ('user', 'commentary') else 'tool'
                continue
            markers = ['<|eom|>', '<|eot|>', '<|end_of_text|>']
            if self.state == 'content':
                markers += ['<atem:function_calls>'] + self.stops
            found = [(self.pending.find(m), m) for m in markers if m in self.pending]
            if self.state == 'tool':
                found = [(self.pending.find(m), m) for m in markers if m in self.pending]
                if not found and not final:
                    break
                pos, marker = min(found) if found else (len(self.pending), '')
                raw, self.pending = self.pending[:pos], self.pending[pos:]
                for match in re.finditer(r'<atem:invoke\b[^>]*?\bname="([^"]+)"[^>]*>(.*?)</atem:invoke>', raw, re.S):
                    args = {}
                    for param in re.finditer(r'<atem:parameter\b[^>]*?\bname="([^"]+)"[^>]*>(.*?)</atem:parameter>', match.group(2), re.S):
                        value = param.group(2)
                        try: value = json.loads(value)
                        except ValueError: pass
                        args[html.unescape(param.group(1))] = value
                    call = {'index': self.index, 'id': 'call_' + uuid.uuid4().hex[:24], 'type': 'function', 'function': {'name': html.unescape(match.group(1)), 'arguments': json.dumps(args, ensure_ascii=False)}}
                    self.index += 1
                    self.has_tool_calls = True
                    events.append({'tool_calls': [call]})
                self.state = 'content'
                if not marker: break
                continue
            if found:
                pos, marker = min(found)
                text, self.pending = self.pending[:pos], self.pending[pos + len(marker):]
            else:
                keep = 0 if final else max((len(m) - 1 for m in markers), default=0)
                cut = max(0, len(self.pending) - keep)
                text, self.pending = self.pending[:cut], self.pending[cut:]
                marker = ''
            if text:
                events.append({'reasoning_content' if self.state == 'reasoning' else 'content': text})
            if not marker: break
            if marker in self.stops:
                self.stopped = True
            elif marker == '<atem:function_calls>':
                self.state = 'tool'
            elif marker == '<|eom|>':
                self.state = 'header'
            else:
                self.eos = True
        return events

    def feed(self, tokens):
        events = []
        for token in tokens:
            if self.eos or self.stopped: break
            if self.state == 'reasoning': self.reasoning_tokens += 1
            piece = self.tokenizer.id_to_token(token) or ''
            if token in (200001, 200007, 200008, 200022, 200023):
                text = self.decoder.decode(b'', final=True) + piece
                self.decoder = codecs.getincrementaldecoder('utf-8')('replace')
            else:
                data = bytes(_BYTE_MAP[c] for c in piece) if all(c in _BYTE_MAP for c in piece) else piece.encode()
                text = self.decoder.decode(data)
            self.pending += text
            events.extend(self._parse())
        return events

    def finish(self, finish_reason='stop'):
        self.pending += self.decoder.decode(b'', final=True)
        return self._parse(final=True)

    def finish_reason(self, reason):
        return 'length' if reason == 'length' else 'tool_calls' if self.has_tool_calls else 'stop'
