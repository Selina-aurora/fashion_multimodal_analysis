# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""CPU-only knowledge intake and retrieval evaluation. No network, model, or automatic file discovery."""
import argparse, collections, hashlib, json, math, re, statistics, time, unicodedata, zipfile
from pathlib import Path
H = Path(__file__).resolve().parent
TARGET = {'fabric': 1200, 'technique': 300, 'style': 50, 'terminology': 200}

def need(ok, msg):
    """Enforce a fail-closed precondition before continuing the experiment.

    Args:
        ok: Input to the operation; see its use in the implementation.
        msg: Input to the operation; see its use in the implementation.

    Raises:
        ValueError: When its explicit validation branch is reached."""
    if not ok:
        raise ValueError(msg)

def sha(p):
    """Compute a SHA-256 digest for reproducible identity checks.

    Args:
        p: Local path or input record, as used below. Accesses: .read_bytes.

    Returns:
        result of hashlib.sha256(p.read_bytes()).hexdigest. See the branches below for exact values."""
    return hashlib.sha256(p.read_bytes()).hexdigest()

def norm(s):
    """Implement the norm operation in this experiment.

    Args:
        s: Input to the operation; see its use in the implementation.

    Returns:
        result of unicodedata.normalize('NFKC', s).casefold().strip. See the branches below for exact values."""
    return unicodedata.normalize('NFKC', s).casefold().strip()

def read_rows(p):
    """Implement the read rows operation in this experiment.

    Args:
        p: Local path or input record, as used below. Accesses: .is_file, .suffix, .read_text.

    Returns:
        list. See the branches below for exact values."""
    need(p.is_file() and p.suffix.lower() == '.jsonl', 'Explicit JSONL file required')
    return [json.loads(s) for s in p.read_text(encoding='utf-8-sig').splitlines() if s.strip()]

def tokens(s):
    """Tokenize the input for the local retrieval scoring path.

    Args:
        s: Input to the operation; see its use in the implementation.

    Returns:
        `out`. See the branches below for exact values."""
    spans = re.findall('[\\u3400-\\u9fff]+|[a-z0-9]+', norm(s))
    out = []
    for x in spans:
        if re.fullmatch('[\\u3400-\\u9fff]+', x):
            out.extend(x)
            out.extend((x[i:i + 2] for i in range(len(x) - 1)))
        else:
            out.append(x)
    return out

class BM25:
    """BM25 encapsulates the state and operations for this experiment.

    Public methods: search."""

    def __init__(self, rows):
        self.rows = rows
        self.tfs = [collections.Counter(tokens(r['title'] + ' ' + r['text'])) for r in rows]
        self.dl = [sum(t.values()) for t in self.tfs]
        self.avg = statistics.mean(self.dl) or 1
        self.post = collections.defaultdict(list)
        for i, t in enumerate(self.tfs):
            for w, c in t.items():
                self.post[w].append((i, c))
        self.idf = {w: math.log(1 + (len(rows) - len(p) + 0.5) / (len(p) + 0.5)) for w, p in self.post.items()}

    def search(self, q, k=3):
        """Implement the search operation in this experiment.

        Args:
            q: Input to the operation; see its use in the implementation.
            k: Input to the operation; see its use in the implementation.

        Returns:
            list. See the branches below for exact values."""
        scores = collections.defaultdict(float)
        for w in set(tokens(q)):
            for i, c in self.post.get(w, []):
                scores[i] += self.idf[w] * (c * 2.2) / (c + 1.2 * (0.25 + 0.75 * self.dl[i] / self.avg))
        return [(self.rows[i]['source_id'], s) for i, s in sorted(scores.items(), key=lambda x: (-x[1], self.rows[x[0]]['source_id']))[:k] if s > 0]

def intake(rows):
    """Read and validate the local retrieval corpus under the intake gate.

    Args:
        rows: Input to the operation; see its use in the implementation.

    Returns:
        2-element tuple. See the branches below for exact values."""
    seen = set()
    texts = set()
    entities = collections.defaultdict(set)
    kept = []
    dups = 0
    for i, r in enumerate(rows, 1):
        fields = ('source_id', 'entity_id', 'category', 'title', 'text', 'source_ref', 'approval_ref')
        need(isinstance(r, dict) and all((isinstance(r.get(k), str) and r[k].strip() for k in fields)), f'INVALID_SCHEMA_ROW_{i}')
        need(r['category'] in TARGET, f'INVALID_CATEGORY_ROW_{i}')
        # Demonstration knowledge is not eligible for approved-corpus intake.
        need(not r['source_id'].startswith('DEMO-'), f'DEMO_NOT_APPROVED_ROW_{i}')
        need(r['source_id'] not in seen, f'DUPLICATE_ID_ROW_{i}')
        seen.add(r['source_id'])
        key = ''.join(norm(r['text']).split())
        # Exact normalized text duplicates do not inflate the knowledge inventory.
        if key in texts:
            dups += 1
            continue
        texts.add(key)
        kept.append(r)
        entities[r['category']].add(norm(r['entity_id']))
    need(bool(kept), 'EMPTY_CORPUS')
    counts = {k: len(entities[k]) for k in TARGET}
    return (kept, {'input_rows': len(rows), 'deduplicated_rows': len(kept), 'exact_text_duplicates': dups, 'distinct_entity_ids_by_category': counts, 'target': TARGET, 'remaining_by_category': {k: max(0, TARGET[k] - counts[k]) for k in TARGET}, 'note': 'IDs/approval references supplied by operator; not independent validation of licensing, factual accuracy, synonym deduplication or entity uniqueness.'})

def evaluate(rows, queries, repeats):
    """Evaluate the specified candidate using the current experiment’s metric definitions.

    Args:
        rows: Input to the operation; see its use in the implementation.
        queries: Input to the operation; see its use in the implementation.
        repeats: Input to the operation; see its use in the implementation.

    Returns:
        2-element tuple. See the branches below for exact values."""
    ids = {r['source_id'] for r in rows}
    qids = set()
    events = []
    lat = []
    idx = BM25(rows)
    for q in queries:
        need(isinstance(q.get('id'), str) and q['id'] not in qids and isinstance(q.get('query'), str) and q['query'].strip(), 'QUERY_SCHEMA')
        qids.add(q['id'])
        gt = q.get('relevant_ids')
        need(isinstance(gt, list) and all((isinstance(x, str) and x in ids for x in gt)), 'UNKNOWN_RELEVANCE_ID')
        start = time.perf_counter_ns()
        r = idx.search(q['query'])
        ms = (time.perf_counter_ns() - start) / 1000000.0
        pred = [x[0] for x in r]
        rank = next((i for i, x in enumerate(pred, 1) if x in gt), None)
        events.append({'id': q['id'], 'has_reference': bool(gt), 'top3_ids': pred, 'top1_hit': rank == 1, 'top3_hit': rank is not None, 'rr': 1 / rank if rank else 0, 'returned_any': bool(pred), 'first_ms': ms})
    for _ in range(repeats):
        for q in queries:
            start = time.perf_counter_ns()
            idx.search(q['query'])
            lat.append((time.perf_counter_ns() - start) / 1000000.0)
    # Report positive retrieval quality and negative-query behavior separately.
    pos = [e for e in events if e['has_reference']]
    neg = [e for e in events if not e['has_reference']]
    need(bool(pos), 'NO_POSITIVE_GT')
    sl = sorted(lat)
    return ({'positive_n': len(pos), 'negative_n': len(neg), 'top1_hits': sum((e['top1_hit'] for e in pos)), 'top3_hits': sum((e['top3_hit'] for e in pos)), 'mrr_at3': statistics.mean((e['rr'] for e in pos)), 'negative_returned_any': sum((e['returned_any'] for e in neg)), 'warm_query_mean_ms': statistics.mean(lat), 'warm_query_p95_ms': sl[math.ceil(0.95 * len(sl)) - 1], 'warm_query_count': len(lat), 'scope': 'CPU in-memory lexical retrieval only; no embedding, reranking, HTTP, answer generation or calibrated rejection'}, events)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression.

    Raises:
        AssertionError: When its explicit validation branch is reached."""
    a = [{'source_id': 'a', 'entity_id': 'cotton', 'category': 'fabric', 'title': '纯棉', 'text': '吸湿舒适', 'source_ref': 'test', 'approval_ref': 'test'}]
    b = dict(a[0], source_id='b')
    r, s = intake(a + [b])
    need(len(r) == 1 and s['exact_text_duplicates'] == 1, 'DEDUP')
    need(BM25(r).search('吸湿')[0][0] == 'a', 'SEARCH')
    need(not BM25(r).search('zzzz'), 'OOV')
    try:
        intake(a + a)
    except ValueError:
        pass
    else:
        raise AssertionError('DUP_ID')
    print('V92_SELFTEST_PASS')

def main():
    """Parse the command-line configuration and dispatch the requested experiment phase.

    Returns:
        None. See the branches below for exact values."""
    p = argparse.ArgumentParser()
    p.add_argument('--phase', required=True, choices=['demo', 'approved', 'selftest'])
    p.add_argument('--corpus', type=Path)
    p.add_argument('--queries', type=Path)
    p.add_argument('--confirm-source-authorization', action='store_true')
    p.add_argument('--confirm-query-authorization', action='store_true')
    p.add_argument('--output-dir', type=Path, default=H / 'output')
    a = p.parse_args()
    selftest()
    if a.phase == 'selftest':
        return
    if a.phase == 'demo':
        corpus = H / 'knowledge_seed.jsonl'
        queries = H / 'DEMO_QUERIES_DRAFT.jsonl'
        rows = read_rows(corpus)
        need(len(rows) == 8 and all((r['origin'] == 'demonstration seed; not approved enterprise KB' for r in rows)), 'DEMO_SCOPE')
        summary = {'status': 'DEMO_ONLY_NOT_ACCEPTANCE', 'demo_entries': len(rows), 'approved_corpus_count': None, 'target': TARGET}
    else:
        need(a.confirm_source_authorization and a.corpus is not None, 'APPROVED_CORPUS_AND_AUTHORIZATION_REQUIRED')
        corpus = a.corpus
        rows, summary = intake(read_rows(corpus))
        summary['status'] = 'OPERATOR_AUTHORIZED_CORPUS_INTAKE_NOT_ACCEPTANCE'
        queries = a.queries
        if queries is not None:
            need(a.confirm_query_authorization, 'QUERY_AUTHORIZATION_REQUIRED')
    summary['corpus_sha256'] = sha(corpus)
    summary['holdout_reads'] = 0
    summary['model_calls'] = 0
    events = []
    if queries is not None:
        summary['queries_sha256'] = sha(queries)
        summary['retrieval'], events = evaluate(rows, read_rows(queries), 20)
    else:
        summary['retrieval'] = None
    out = a.output_dir
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f'V92_{a.phase.upper()}_SUMMARY.json'
    need(not dest.exists(), 'PRESERVE_PRIOR_RESULT_USE_NEW_OUTPUT_DIR')
    dest.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    if events:
        (out / f'V92_{a.phase.upper()}_LOCAL_EVENTS.json').write_text(json.dumps(events, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    zpath = out / f'PRD33_1127_V92_{a.phase.upper()}_RESULTS.zip'
    with zipfile.ZipFile(zpath, 'x', zipfile.ZIP_DEFLATED) as z:
        z.write(dest, dest.name)
    with zipfile.ZipFile(zpath) as z:
        need(z.testzip() is None, 'ZIP_CRC')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(zpath)
if __name__ == '__main__':
    main()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
