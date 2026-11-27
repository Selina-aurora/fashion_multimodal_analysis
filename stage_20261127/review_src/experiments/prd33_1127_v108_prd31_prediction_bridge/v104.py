# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Frozen Agent -> loopback OpenAI-compatible VLM, synthetic color-only smoke.
No company data, no network other than explicitly enabled local service.
"""
import argparse, base64, hashlib, json, statistics, struct, time, zlib, zipfile, threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
import urllib.request
from integration import load_router, NoRedirect, v99
EXPECTED_MODEL = '/workspace/models/Qwen2.5-VL-7B-Instruct'
ROOT = Path(__file__).resolve().parent
COLORS = {'t': 'red', 'b': 'blue'}
RGB = {'red': (216, 25, 32), 'blue': (23, 70, 215)}
REG = [dict(id='t', category='top', position='left'), dict(id='b', category='bag', position='right')]
CASES = [('S01', '左边衬衫是什么颜色？', 'attribute', 't', 1), ('S02', '它是什么颜色？', 'attribute', 't', 1), ('S03', '右边这个包是什么颜色？', 'attribute', 'b', 1), ('S04', '这件衣服还有库存吗？', 'reject', None, 0)]

def png(target):
    """Implement the png operation in this experiment.

    Args:
        target: Input to the operation; see its use in the implementation.

    Returns:
        computed result. See the branches below for exact values."""
    color = RGB[COLORS[target]]
    n = 224
    rows = []
    for y in range(n):
        row = bytearray([0])
        for x in range(n):
            if target == 't':
                mask = 65 <= x < 159 and 45 <= y < 184 or (35 <= x < 189 and 45 <= y < 90)
            else:
                mask = 45 <= x < 179 and 85 <= y < 184 or (80 <= x < 144 and 40 <= y < 100 and (x < 91 or x >= 133 or y < 51))
            row.extend(color if mask else (245, 245, 245))
        rows.append(bytes(row))

    def chunk(t, b):
        """Implement the chunk operation in this experiment.

        Args:
            t: Input to the operation; see its use in the implementation.
            b: Second operand or bounding-box input, as used below.

        Returns:
            computed result. See the branches below for exact values."""
        return struct.pack('>I', len(b)) + t + b + struct.pack('>I', zlib.crc32(t + b) & 4294967295)
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', n, n, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(b''.join(rows))) + chunk(b'IEND', b'')
IMAGES = {k: 'data:image/png;base64,' + base64.b64encode(png(k)).decode() for k in COLORS}

class Client:
    """Client encapsulates the state and operations for this experiment.

    Public methods: request, discover."""

    def __init__(self, port, timeout):
        self.base = f'http://127.0.0.1:{port}/v1'
        self.timeout = timeout
        self.calls = []
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def request(self, path, body=None):
        """Implement the request operation in this experiment.

        Args:
            path: Path of the local artifact.
            body: Input to the operation; see its use in the implementation.

        Returns:
            result of json.loads. See the branches below for exact values.

        Raises:
            ValueError: When its explicit validation branch is reached."""
        data = None if body is None else json.dumps(body, allow_nan=False).encode()
        r = urllib.request.Request(self.base + path, data=data, headers={'Content-Type': 'application/json'}, method='GET' if data is None else 'POST')
        with self.opener.open(r, timeout=self.timeout) as f:
            b = f.read(2 * 1024 * 1024 + 1)
            if len(b) > 2 * 1024 * 1024:
                raise ValueError('oversize')
            return json.loads(b)

    def discover(self):
        """Implement the discover operation in this experiment.

        Raises:
            ValueError: When its explicit validation branch is reached."""
        models = self.request('/models')['data']
        ids = [m['id'] for m in models]
        if ids != [EXPECTED_MODEL]:
            raise ValueError('expected exactly one approved model ID; check service locally')
        self.model = ids[0]

    def __call__(self, p):
        if p['image_id'] != 'synthetic-01' or p['target_id'] not in IMAGES or p['fields'] != ['color']:
            raise ValueError('unsupported synthetic contract')
        body = {'model': self.model, 'temperature': 0, 'max_tokens': 12, 'messages': [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': IMAGES[p['target_id']]}}, {'type': 'text', 'text': 'What is the main color of the clothing item or bag, excluding the background? Answer with only one English color word.'}]}]}
        t = time.perf_counter()
        e = {'ok': False}
        self.calls.append(e)
        try:
            response = self.request('/chat/completions', body)
            answer = response['choices'][0]['message']['content']
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError('empty content')
            e['ok'] = True
            return dict(ok=True, image_id=p['image_id'], target_id=p['target_id'], fields=p['fields'], data={'color': answer.strip()})
        finally:
            e['elapsed_ms'] = (time.perf_counter() - t) * 1000

def run(client):
    """Execute the experiment procedure defined by this module.

    Args:
        client: Input to the operation; see its use in the implementation. Accesses: .calls.

    Returns:
        `rows`. See the branches below for exact values."""
    adapter = v99.Adapter(load_router(), {'attribute': client})
    rows = []
    for ident, query, action, target, attempts in CASES:
        before = len(client.calls)
        t = time.perf_counter()
        r = adapter.handle(dict(session_id='synthetic-session', image_id='synthetic-01', instances=REG, query=query))
        dt = (time.perf_counter() - t) * 1000
        count = len(client.calls) - before
        actual = r['result']
        answer = (r['data'] or {}).get('color')
        expected = COLORS.get(target)
        color_ok = answer.lower().strip(' .!。') == expected if expected and isinstance(answer, str) else expected is None and answer is None
        ok = actual['action'] == action and actual.get('target') == target and (count == attempts)
        rows.append(dict(id=ident, action=actual['action'], target=actual.get('target'), current=r['state']['current'], expected_action=action, expected_target=target, http_attempts=count, contract_pass=ok, answer=answer, expected_color=expected, color_pass=color_ok, elapsed_ms=dt))
    return rows

def fixture():
    """Implement the fixture operation in this experiment.

    Returns:
        2-element tuple. See the branches below for exact values."""

    class H(BaseHTTPRequestHandler):
        """H encapsulates the state and operations for this experiment.

        Public methods: log_message, send, do_GET, do_POST.
        Base classes: BaseHTTPRequestHandler."""

        def log_message(self, *a):
            """Implement the log message operation in this experiment.

            Args:
                a: Parsed configuration or first operand, as used below."""
            pass

        def send(self, data):
            """Implement the send operation in this experiment.

            Args:
                data: Input to the operation; see its use in the implementation."""
            b = json.dumps(data).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            """Implement the do GET operation in this experiment."""
            self.send({'data': [{'id': EXPECTED_MODEL}]})

        def do_POST(self):
            """Implement the do POST operation in this experiment."""
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            img = body['messages'][0]['content'][0]['image_url']['url']
            color = next((COLORS[k] for k, v in IMAGES.items() if img == v))
            self.send({'choices': [{'message': {'content': color}}]})
    server = HTTPServer(('127.0.0.1', 0), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = Client(server.server_port, 5)
        client.discover()
        return (run(client), client.calls)
    finally:
        server.shutdown()
        server.server_close()

def main():
    """Parse the command-line configuration and dispatch the requested experiment phase.

    Returns:
        0, result of int. See the branches below for exact values.

    Raises:
        ValueError: When its explicit validation branch is reached."""
    p = argparse.ArgumentParser()
    p.add_argument('--phase', choices=['selftest', 'preflight', 'live'], default='selftest')
    p.add_argument('--confirm-local-model', action='store_true')
    p.add_argument('--allow-live-gpu', action='store_true')
    p.add_argument('--timeout', type=float, default=30)
    a = p.parse_args()
    if not 0 < a.timeout <= 120:
        raise ValueError('timeout out of range')
    if a.phase == 'selftest':
        rows, calls = fixture()
    else:
        if not a.confirm_local_model:
            p.error('confirm local service first with --confirm-local-model')
        if a.phase == 'live' and (not a.allow_live_gpu):
            p.error('live requires --allow-live-gpu')
        client = Client(8000, a.timeout)
        load_router()
        client.discover()
        if a.phase == 'preflight':
            print(json.dumps({'status': 'model_id_match', 'gpu_inference_calls': 0}))
            return 0
        rows = run(client)
        calls = client.calls
    summary = {'phase': a.phase, 'backend': 'synthetic HTTP fixture' if a.phase == 'selftest' else 'configured local vLLM', 'total': len(rows), 'contract_passed': sum((r['contract_pass'] for r in rows)), 'color_passed': sum((r['color_pass'] for r in rows if r['expected_color'])), 'color_total': sum((r['expected_color'] is not None for r in rows)), 'http_attempts': len(calls), 'successful_http_calls': sum((c['ok'] for c in calls)), 'real_gpu_requests': len(calls) if a.phase == 'live' else 0, 'model_timing_ms': [round(c['elapsed_ms'], 3) for c in calls], 'acceptance_ready': False, 'limitations': 'Synthetic crops, fixed registry; no segmentation or production data; identity envelope is constructed by adapter, not returned by model.'}
    out = ROOT / ('output_' + a.phase)
    out.mkdir(exist_ok=True)
    (out / 'SUMMARY.json').write_text(json.dumps(summary, indent=2))
    (out / 'EVENTS.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    z = ROOT.parent / ('PRD33_1127_V104_' + a.phase.upper() + '_RESULTS.zip')
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as f:
        for name in ['SUMMARY.json', 'EVENTS.json']:
            f.write(out / name, name)
    print(json.dumps(summary, indent=2))
    print(z)
    return int(not all((r['contract_pass'] and r['color_pass'] for r in rows)))
if __name__ == '__main__':
    raise SystemExit(main())
