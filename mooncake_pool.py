#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MindIE-Motor pooling test (Mooncake KV Store) TUI
Flow: environment self-check ▶▶ pool warmup (build the store) ▶▶ 5 rounds at concurrency 1
(each round appends 4096 tok to the end of the previous round's prompt)
Shows: mooncake store total capacity / current usage · per-request KV cache hit rate (from the
       real prefill engine increment), split into prefix cache hit rate and external prefix cache
       hit rate
Metric: per-request hit = real prefill engine increment over prompt_tokens:
        Δ(prefix_cache_hits_total + external_prefix_cache_hits_total) / prompt_tokens
      prefix cache hit rate = Δprefix_cache_hits_total / prompt_tokens (in-engine HBM reuse)
      external prefix cache hit rate = Δexternal_prefix_cache_hits_total / prompt_tokens
      (Mooncake pool DRAM→HBM)
      Note: decode reports usage.cached_tokens as always 0 (its prefix caching is off), so it is
            not used; AscendStoreConnector writes into the pool asynchronously, so rounds must
            wait (--inter-round-wait, default 12s) before hits can occur
Usage: python3 mooncake_pool.py   Ctrl-C exits at any time
"""
import argparse, json, os, random, re, select, string, subprocess, sys, threading, time, unicodedata
from urllib import request as ureq

try:
    import termios, tty
except ImportError:
    termios = tty = None

# ---------------------------------------------------------------------------
# Environment settings: every deployment-specific value lives in config.toml
# next to this script, read with the standard library only (tomllib, so the
# deployment needs Python 3.11+, or the tomli backport on older interpreters).
# ---------------------------------------------------------------------------
try:
    import tomllib
except ModuleNotFoundError:          # Python < 3.11: use the tomli backport instead
    try:
        import tomli as tomllib
    except ModuleNotFoundError:
        raise SystemExit('config.toml needs Python 3.11+ (tomllib) or "pip install tomli"')

_HERE = os.path.dirname(os.path.abspath(__file__))


def _cfg_load():
    """Load config.toml; exit loudly when the file is unreadable or invalid."""
    try:
        with open(os.path.join(_HERE, 'config.toml'), 'rb') as f:
            return tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise SystemExit('config.toml not readable: %s' % e)


def _cfg_resolve(p):
    """Anchor relative output paths to this directory (where the tools live)."""
    return p if os.path.isabs(p) else os.path.join(_HERE, p)

_CFG_REQUIRED = (
    'namespace',
    'model_id',
    'coordinator_host',
    'coordinator_port',
    'observability_url',
    'engine_metrics_port',
    'kv_store_metrics_url',
    'mooncake_pool_report',
)
_CFG = _cfg_load()
_CFG_MISSING = [k for k in _CFG_REQUIRED if k not in _CFG]
if _CFG_MISSING:
    raise SystemExit('config.toml: missing keys: %s' % ', '.join(_CFG_MISSING))

NS = _CFG['namespace']
REPORT = _cfg_resolve(_CFG['mooncake_pool_report'])
DEF_URL = 'http://%s:%d/v1/completions' % (_CFG['coordinator_host'], _CFG['coordinator_port'])
DEF_OBS = _CFG['observability_url']
ENGINE_METRICS_PORT = _CFG['engine_metrics_port']
KVS_METRICS_URL = _CFG['kv_store_metrics_url']
MODEL_ID = _CFG['model_id']
try:
    os.makedirs(os.path.dirname(REPORT) or '.', exist_ok=True)
except OSError:
    pass
TICK = 2.0
PHASES = ['Self-check', 'Warmup', 'Sequential']
PHASE_SHORT = ['Check', 'Warmup', 'Rounds']
IDLE_NOTE = ''

# ---------------- TUI primitives (style aligned with kv_affinity.py) ----------------
W = 118
MAX_W = 160
MIN_W = 60
COLOR_ON = True
OVERRIDE_W = 0
OVERRIDE_H = 0
EMBEDDED = False
MODEL_FULL = 'DeepSeek-V4.1-Flash-1017'
ANSI_RE = re.compile(r'\x1b\[[0-9;]*m')


def paint(s, fg=None, bg=None, bold=False, dim=False, rev=False):
    if not COLOR_ON:
        return s
    codes = []
    if bold:
        codes.append('1')
    if dim:
        codes.append('2')
    if rev:
        codes.append('7')
    if fg is not None:
        codes.append('38;5;%d' % fg)
    if bg is not None:
        codes.append('48;5;%d' % bg)
    return ('\x1b[' + ';'.join(codes) + 'm' + s + '\x1b[0m') if codes else s


def cw(ch):
    return 2 if unicodedata.east_asian_width(ch) in ('W', 'F') else 1


def vwidth(s):
    return sum(cw(ch) for ch in ANSI_RE.sub('', s))


def pad(s, w):
    return s + ' ' * max(0, w - vwidth(s))


def rpad(s, w):
    return ' ' * max(0, w - vwidth(s)) + s


def clip(s, w):
    out, cur = [], 0
    for ch in s:
        c = cw(ch)
        if cur + c > w:
            break
        out.append(ch)
        cur += c
    return ''.join(out)


def fit(s, w):
    return s if vwidth(s) <= w else clip(ANSI_RE.sub('', s), w)


def term_size():
    try:
        s = os.get_terminal_size()
        cols, rows = s.columns, s.lines
    except Exception:
        cols, rows = 119, 40
    if OVERRIDE_W:
        w, left = max(MIN_W, OVERRIDE_W), 0
    else:
        w = max(MIN_W, min(MAX_W, cols - 1))
        left = max(0, (cols - 1 - w) // 2)
    h = OVERRIDE_H or rows
    return w, max(9, h), left


def box(title, lines, width, border=240, title_fg=45):
    inner = width - 2
    out = []
    if title:
        t = ' ' + clip(title, max(0, width - 6)) + ' '
        head = '╭─' + t
        fill = '─' * max(0, width - vwidth(head) - 1)
        out.append(paint('╭─', fg=border) + paint(t, fg=title_fg, bold=True)
                   + paint(fill + '╮', fg=border))
    else:
        out.append(paint('╭' + '─' * inner + '╮', fg=border))
    for ln in lines:
        out.append(paint('│', fg=border) + pad(fit(ln, inner), inner) + paint('│', fg=border))
    out.append(paint('╰' + '─' * inner + '╯', fg=border))
    return out


def bar(frac, w=8):
    frac = max(0.0, min(1.0, frac))
    f = int(round(frac * w))
    return '█' * f + '░' * (w - f)


def section_rule(label, width, fg=238):
    t = ' ' + label + ' '
    return paint(t, fg=250, bold=True) + paint('─' * max(0, width - vwidth(t)), fg=fg)


def phase_line(st, W):
    if st.get('awaiting'):
        left = paint(' ● Ready · waiting to start ', fg=51, bold=True)
        t = paint(time.strftime('%H:%M:%S') + ' ', fg=244)
        return pad(left + ' ' * max(0, W - vwidth(left) - vwidth(t)) + t, W)
    idx = st.get('phase', 0)
    parts = []
    for i, name in enumerate(PHASE_SHORT):
        if i < idx:
            mark, col = '✓', 46
        elif i == idx:
            mark, col = '●', 51
        else:
            mark, col = '○', 244
        parts.append(paint(mark, fg=col, bold=(i == idx)) + ' '
                     + paint(name, fg=col, bold=(i == idx)))
    left = paint(' Phase %d/%d  ' % (idx + 1, len(PHASES)), fg=244) + '  '.join(parts)
    el = st.get('elapsed', 0)
    right = paint('elapsed %02d:%02d ' % (el // 60, el % 60), fg=244)
    if vwidth(left) + vwidth(right) + 1 <= W:
        return pad(left + ' ' * (W - vwidth(left) - vwidth(right)) + right, W)
    return pad(left, W)


# ---------------- Events and output ----------------
timeline = []


def ev(msg):
    timeline.append((time.strftime('%H:%M:%S'), msg))
    try:
        with open(REPORT, 'a') as f:
            f.write('%s %s\n' % (timeline[-1][0], msg))
    except OSError:
        pass


# ---------------- Basic helpers ----------------
def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.stdout, p.stderr
    except Exception as e:
        return '', str(e)


def curl_text(url, timeout=4):
    try:
        return ureq.urlopen(url, timeout=timeout).read().decode('utf-8', 'ignore')
    except Exception:
        return ''


_KVS_POD = {'name': None, 'ts': 0}


def kvs_pod():
    """Resolve the kv-store pod dynamically (its name varies per deployment), cached for 30s"""
    if _KVS_POD['name'] and time.time() - _KVS_POD['ts'] < 30:
        return _KVS_POD['name']
    so, _ = run(['kubectl', 'get', 'pods', '-n', NS, '-o', 'name'], 20)
    m = re.search(r'pod/(vllm-0-kv-store-\S+)', so or '')
    if m:
        _KVS_POD['name'] = m.group(1)
        _KVS_POD['ts'] = time.time()
    return _KVS_POD['name']


ENG_UP = {}


def engine_up(name, ip, rc):
    """Ready flag: the instance metrics endpoint podIP:10000/metrics is reachable"""
    c = ENG_UP.get(name)
    if c and c[0] == rc and c[1]:
        return True
    up = bool(ip) and bool(curl_text('http://%s:%d/metrics' % (ip, ENGINE_METRICS_PORT), 2))
    ENG_UP[name] = (rc, up)
    return up


def get_engine_pods(role='prefill'):
    so, _ = run(['kubectl', 'get', 'pods', '-n', NS, '-o', 'json'], 30)
    try:
        items = json.loads(so)['items']
    except Exception:
        return []
    pods = []
    for it in items:
        name = it.get('metadata', {}).get('name', '')
        cs = it.get('status', {}).get('containerStatuses') or []
        if re.match(r'vllm-0-%s-\d+-\d+$' % role, name) and \
                it.get('status', {}).get('phase') == 'Running' and \
                all(c.get('ready') for c in cs):
            rc = cs[0].get('restartCount', 0) if cs else 0
            ip = it.get('status', {}).get('podIP', '')
            pods.append(dict(name=name, ip=ip,
                             ready=engine_up(name, ip, rc)))
    return sorted(pods, key=lambda p: p['name'])


def alias(name):
    m = re.match(r'vllm-0-(prefill|decode)-(\d+)-\d+$', name or '')
    if not m:
        return name or '?'
    return ('P-' if m.group(1) == 'prefill' else 'D-') + m.group(2)


def seg_alias_map():
    """segment IP → instance alias (prefill + decode)"""
    m = {}
    for role in ('prefill', 'decode'):
        for p in get_engine_pods(role):
            if p.get('ip'):
                m[p['ip']] = alias(p['name'])
    return m


# ---------------- Pooling metrics collection ----------------
def store_metrics():
    """mooncake_master metrics (inside the kv-store pod at localhost:50090, loopback listener only)
    Total capacity master_total_capacity_bytes; current usage master_allocated_bytes
    or Σsegment_allocated_bytes"""
    pod = kvs_pod()
    if not pod:
        return None
    so, _ = run(['kubectl', 'exec', '-n', NS, pod, '--', 'curl', '-s', '-m', '4',
                 KVS_METRICS_URL], 15)  # kv-store master metrics, loopback inside that pod
    if not so:
        return None

    def num(name):
        vals = [float(x.split()[-1]) for x in so.splitlines() if x.startswith(name)]
        return sum(vals) if vals else None

    segs = {}
    for kind, addr, val in re.findall(
            r'segment_(total_capacity|allocated)_bytes\{segment="([^"]+)"\} ([\d.e+]+)', so):
        segs.setdefault(addr, {})[kind] = float(val)
    return dict(total=num('master_total_capacity_bytes'),
                seg_total=num('segment_total_capacity_bytes'),
                seg_used=num('segment_allocated_bytes'),
                master_alloc=num('master_allocated_bytes'),
                evicted=num('master_successful_evictions_total'),
                evicted_bytes=num('master_evicted_size_bytes'),
                segs=segs, ts=time.time())


def parse_metrics(text):
    """prometheus text → {metric name: value} (same-name samples summed, labelled ones merged)"""
    out = {}
    for ln in text.splitlines():
        if not ln or ln.startswith('#'):
            continue
        parts = ln.rsplit(' ', 1)
        if len(parts) != 2:
            continue
        try:
            v = float(parts[1])
        except ValueError:
            continue
        name = parts[0].split('{')[0]
        out[name] = out.get(name, 0.0) + v
    return out


def obs_metrics(obs_url):
    """coordinator observability port 31017: aggregated engine metrics + mooncake client metrics"""
    t = curl_text(obs_url, 5)
    if not t:
        return None
    m = parse_metrics(t)
    o = dict(queries=m.get('vllm:prefix_cache_queries_total'),
             hits=m.get('vllm:prefix_cache_hits_total'),
             ext_queries=m.get('vllm:external_prefix_cache_queries_total'),
             ext_hits=m.get('vllm:external_prefix_cache_hits_total'),
             kv_usage=m.get('vllm:kv_cache_usage_perc'),
             ext_keys=m.get('vllm:ascend_store_load_get_keys_total'),
             ext_gets=m.get('vllm:ascend_store_load_get_duration_seconds_count'),
             delayed_req=m.get('vllm:ascend_store_delayed_release_requests'),
             delayed_blk=m.get('vllm:ascend_store_delayed_release_blocks'),
             store_keys=m.get('motor:mooncake_keys'),
             mem_hit=m.get('motor:mooncake_mem_cache_hit_nums'),
             file_hit=m.get('motor:mooncake_file_cache_hit_nums'),
             evicted=m.get('motor:mooncake_evicted_keys'))
    return o


def engine_prefix(ip):
    """Per-instance engine prefix cache hits (in-engine only, excludes external loads)"""
    t = curl_text('http://%s:%d/metrics' % (ip, ENGINE_METRICS_PORT), 3)
    if not t:
        return None
    m = parse_metrics(t)
    q, h = m.get('vllm:prefix_cache_queries_total'), m.get('vllm:prefix_cache_hits_total')
    if not q:
        return None
    return (h or 0.0) / q, q, h


def hits_snapshot(pods):
    """Read (local prefix hits, external pool hits) cumulative values from every prefill engine,
    indexed by pod name. Use per-pod deltas so pod restarts/additions/removals cannot make the
    aggregated value go backwards and produce negative hits."""
    snap = {}
    for p in pods or []:
        ip = p.get('ip')
        if not ip:
            continue
        t = curl_text('http://%s:%d/metrics' % (ip, ENGINE_METRICS_PORT), 3)
        if not t:
            continue
        m = parse_metrics(t)
        snap[p['name']] = (m.get('vllm:prefix_cache_hits_total') or 0.0,
                           m.get('vllm:external_prefix_cache_hits_total') or 0.0)
    return snap


def hits_delta(before, after):
    """Per-pod delta clamped to >= 0: only pods present in both snapshots are counted; a counter
    rollback (pod restart) counts as 0."""
    local = ext = 0.0
    for name, (l1, e1) in (after or {}).items():
        if name not in (before or {}):
            continue
        l0, e0 = before[name]
        local += max(0.0, l1 - l0)
        ext += max(0.0, e1 - e0)
    return local, ext


def fmt_gb(b):
    if b is None:
        return '-'
    if b >= 1024 ** 3:
        return '%.1f GB' % (b / 1024 ** 3)
    if b >= 1024 ** 2:
        return '%.0f MB' % (b / 1024 ** 2)
    return '%.0f KB' % (b / 1024)


def fmt_int(n):
    if n is None:
        return '-'
    return '{:,}'.format(int(n))


def fmt_k(n):
    if n is None:
        return '-'
    n = float(n)
    if n >= 1e6:
        return '%.1fM' % (n / 1e6)
    if n >= 1000:
        return '%.1fK' % (n / 1000)
    return '%d' % int(n)


def hit_col(rate):
    return 196 if rate < 0.3 else (226 if rate < 0.7 else 46)


def mk_row(st, tag, pt, local_tok, ext_tok, ttft, mk=''):
    """Build a request detail row: hits come from the real prefill engine increment
    (decode's cached_tokens is not relied on)
    hit=(local+external)/prompt_tokens, ihit=local/..., ehit=external/...
    tp=throughput (tok/s; reuse requests are far above the cold observation), the cold-observation
    floor kps_cold is updated dynamically"""
    if not pt:
        return dict(tag=tag, ln='-', hit='-', ihit='-', ehit='-', ttft='-', tp='-', mk=mk)
    local_tok = local_tok or 0.0
    ext_tok = ext_tok or 0.0
    rate = (local_tok + ext_tok) / pt * 100
    ihit = local_tok / pt * 100
    ehit = ext_tok / pt * 100
    tp = pt / (ttft / 1000.0) if ttft else 0.0
    kc = st.get('kps_cold')
    if tp > 0 and tp < 2000 and (kc is None or tp < kc):
        st['kps_cold'] = tp
        kc = tp
    if mk == '' and kc and tp >= 3 * kc:
        mk = 'fast'
    return dict(tag=tag, ln=fmt_int(pt), hit='%.1f%%' % rate, ihit='%.1f%%' % ihit,
                ehit='%.1f%%' % ehit,
                ttft='%.1fs' % ((ttft or 0) / 1000), tp=(fmt_k(tp) + '/s') if tp else '-',
                mk=mk)


# ---------------- Requests ----------------
def chat_full(url, model, prompt, max_tokens=16, timeout=900):
    """Streaming completions; returns (ttft_ms, usage_dict, err)
    usage.prompt_tokens_details.cached_tokens = KV hit tokens for this request (engine+external)"""
    body = json.dumps(dict(model=model, prompt=prompt, max_tokens=max_tokens,
                           stream=True, stream_options={'include_usage': True})).encode()
    t0 = time.time()
    ttft, usage, err = None, None, None
    try:
        resp = ureq.urlopen(ureq.Request(url, data=body,
                                         headers={'Content-Type': 'application/json'}), timeout=timeout)
        for raw in resp:
            line = raw.decode('utf-8', 'ignore').strip()
            if not line.startswith('data:'):
                continue
            payload = line[5:].strip()
            if payload == '[DONE]':
                break
            try:
                j = json.loads(payload)
            except ValueError:
                continue
            if ttft is None and j.get('choices'):
                ttft = (time.time() - t0) * 1000
            if j.get('usage'):
                usage = j['usage']
    except Exception as e:
        err = str(e)
    return ttft, usage, err


def usage_hit(usage):
    """Extract (prompt_tokens, cached_tokens) from usage"""
    if not usage:
        return None, None
    pt = usage.get('prompt_tokens')
    det = usage.get('prompt_tokens_details') or {}
    ct = det.get('cached_tokens')
    if pt is None or ct is None:
        return pt, None
    return int(pt), int(ct)


# ---------------- Text generation ----------------
_CHAR_PER_TOK = {'v': 3.2}   # calibrated during self-check: characters per token


def gen_chars(ntok, seed):
    """Generate deterministic text of about ntok×CHAR_PER_TOK characters
    (random lowercase words, approximately ntok tokens)"""
    rng = random.Random(seed)
    words = []
    total = 0
    target = ntok * _CHAR_PER_TOK['v']
    while total < target:
        w = ''.join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 9)))
        words.append(w)
        total += len(w) + 1
    return ' '.join(words)


class PromptKit:
    """Multi-round conversation text: first round L0 tokens, each round appends step tokens
    prefix caching: all sessions share one base (cross-session hits then rely on pooling);
    otherwise each session keeps its own independent base"""

    def __init__(self, first_tokens, step_tokens, sessions, rounds, shared=True, seed=None):
        self.step = step_tokens
        self.shared = shared
        self.seed = seed if seed is not None else int(time.time()) % 10 ** 8
        self.text = {}   # (sess, rnd) -> str
        for s in range(1, sessions + 1):
            base_seed = self.seed if shared else self.seed + s * 7919
            base = gen_chars(first_tokens, base_seed)
            acc = base
            for r in range(1, rounds + 1):
                suf = gen_chars(step_tokens, base_seed + s * 131 + r)
                acc = acc + ' ' + suf
                self.text[(s, r)] = acc

    def get(self, sess, rnd):
        return self.text.get((sess, rnd), '')


def calibrate(url, model):
    """Calibrate the chars/token ratio during self-check (determines the accuracy of the
    128K target length)"""
    probe = gen_chars(2000, 424242)
    ttft, usage, err = chat_full(url, model, probe, max_tokens=1, timeout=300)
    pt, _ = usage_hit(usage)
    if pt and pt > 500:
        _CHAR_PER_TOK['v'] = max(1.5, len(probe) / pt)
    return _CHAR_PER_TOK['v'], (pt or 0), err


# ---------------- State ----------------
