# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""V100 transport wrapper; the V99 routing and model are unchanged."""
import hashlib, json, os, sys, time, urllib.request, urllib.parse
from pathlib import Path
ROOT = Path(__file__).resolve().parent
FROZEN = ROOT / 'frozen_v99'
sys.path.insert(0, str(FROZEN))
import joblib, v98, v99
TOOLS = ('attribute', 'knowledge', 'generate')
MAX_BYTES = 2 * 1024 * 1024

class NoRedirect(urllib.request.HTTPRedirectHandler):
    """NoRedirect encapsulates the state and operations for this experiment.

    Public methods: redirect_request.
    Base classes: urllib.request.HTTPRedirectHandler."""

    def redirect_request(self, *args, **kwargs):
        """Implement the redirect request operation in this experiment.

        Args:
            args: Input to the operation; see its use in the implementation.
            kwargs: Input to the operation; see its use in the implementation.

        Returns:
            None. See the branches below for exact values."""
        return None

class HTTPTool:
    """HTTPTool encapsulates the state and operations for this experiment."""

    def __init__(self, url, timeout=5, token=None, allow_http=False):
        u = urllib.parse.urlsplit(url)
        if u.scheme not in ('http', 'https') or not u.hostname or u.username or u.password or u.fragment:
            raise ValueError('invalid endpoint')
        if u.scheme == 'http' and u.hostname not in ('localhost', '127.0.0.1', '::1') and (not allow_http):
            raise ValueError('remote HTTP requires explicit allow_insecure_http')
        if not 0 < float(timeout) <= 120:
            raise ValueError('timeout must be in (0,120]')
        self.url = url
        self.timeout = float(timeout)
        self.token = token
        self.events = []
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def __call__(self, payload):
        t = time.perf_counter()
        event = {'transport_status': 'error', 'http_status': None}
        try:
            headers = {'Content-Type': 'application/json', 'Accept': 'application/json'}
            if self.token:
                headers['Authorization'] = 'Bearer ' + self.token
            req = urllib.request.Request(self.url, data=json.dumps(payload, ensure_ascii=False, allow_nan=False).encode(), headers=headers, method='POST')
            with self.opener.open(req, timeout=self.timeout) as res:
                event['http_status'] = res.status
                if res.headers.get_content_type() != 'application/json':
                    raise ValueError('non_json_content_type')
                raw = res.read(MAX_BYTES + 1)
                # Bound the response size before decoding JSON.
                if len(raw) > MAX_BYTES:
                    raise ValueError('response_too_large')
                data = json.loads(raw.decode('utf-8'), parse_constant=lambda x: (_ for _ in ()).throw(ValueError('nonfinite JSON')))
                event['transport_status'] = 'json_received'
                return data
        except Exception as exc:
            event['error_type'] = type(exc).__name__
            if hasattr(exc, 'code'):
                event['http_status'] = exc.code
            raise
        finally:
            event['elapsed_ms'] = (time.perf_counter() - t) * 1000
            self.events.append(event)

def load_router():
    """Validate the frozen V99 asset digests and instantiate its routing model.

    Returns:
        result of v98.Router. See the branches below for exact values.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    locks = json.loads((FROZEN / 'LOCK_V99.json').read_text())
    # Check the exact frozen artifacts before deserializing the local routing model.
    for n, h in locks.items():
        if hashlib.sha256((FROZEN / n).read_bytes()).hexdigest() != h:
            raise RuntimeError('frozen V99 drift: ' + n)
    return v98.Router(joblib.load(FROZEN / 'V96_MODEL.joblib'))

def make_adapter(config):
    """Construct tool handlers from the supplied configuration and inject the frozen router.

    Args:
        config: Configuration mapping. Accesses: ['tools'].

    Returns:
        result of v99.Adapter. See the branches below for exact values.

    Raises:
        ValueError: When its explicit validation branch is reached."""
    handlers = {}
    for name in TOOLS:
        item = config['tools'].get(name)
        if not item or not item.get('url'):
            continue
        token = None
        # Resolve credentials from the runtime environment; never persist the token.
        if item.get('token_env'):
            token = os.environ.get(item['token_env'])
            if not token:
                raise ValueError('missing configured token environment variable: ' + item['token_env'])
        handlers[name] = HTTPTool(item['url'], item.get('timeout_s', 5), token, item.get('allow_insecure_http', False))
    return v99.Adapter(load_router(), handlers)

def execute(adapter, request):
    """Dispatch through the injected adapter and record only transport events added by this request.

    Args:
        adapter: Input to the operation; see its use in the implementation. Accesses: .handle, .handlers.
        request: Input to the operation; see its use in the implementation.

    Returns:
        result of dict. See the branches below for exact values."""
    counts = {k: len(v.events) for k, v in adapter.handlers.items()}
    t = time.perf_counter()
    try:
        result = adapter.handle(request)
    except ValueError as exc:
        result = {'result': {'action': 'invalid_request', 'reason': str(exc)}, 'state': None, 'payload': None, 'handler_attempts': 0, 'data': None}
    elapsed = (time.perf_counter() - t) * 1000
    return dict(result, elapsed_ms=elapsed, transport=[dict(tool=k, **e) for k, v in adapter.handlers.items() for e in v.events[counts[k]:]])
