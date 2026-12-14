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
def base_state(tl=None):
    return dict(phase=0, awaiting=True, note=lambda: IDLE_NOTE, pods=[],
                store=None, obs=None, eng={}, rows=[], done=False,
                cfg='', elapsed=0, ext_est=0, kps_cold=None,
                timeline=tl if tl is not None else [])


def fixture_state():
    st = base_state([])
    st.update(awaiting=False, phase=2, elapsed=268,
              note=lambda: 'Sequential round 3/5 (139264 tok)',
              cfg='Sequential 5 rounds · first 131072 tok · +4096 tok/round · prefix caching off',
              store=dict(total=429496729600.0, seg_total=429496729600.0,
                         seg_used=12348030976.0, master_alloc=12348030976.0,
                         evicted=0.0, evicted_bytes=0.0,
                         segs={'10.0.0.11:13247': dict(total_capacity=214748364800.0,
                                                       allocated=12348030976.0),
                               '10.0.0.43:13375': dict(total_capacity=214748364800.0,
                                                       allocated=0.0)},
                         ts=time.time()),
              obs=dict(queries=2212741.0, hits=2099228.0,
                       ext_queries=41700.0, ext_hits=38528.0, kv_usage=0.31,
                       ext_keys=1204.0, ext_gets=27.0, delayed_req=96.0,
                       delayed_blk=1204.0, store_keys=24060.0, mem_hit=0.0,
                       file_hit=0.0, evicted=0.0),
              eng={'P-0': (0.961, 2212741.0, 2099228.0)},
              ext_est=38528.0,
              rows=[
                  dict(tag='Warmup', ln='131,072', hit='0.0%', ihit='0.0%', ehit='0.0%', ttft='41.2s', tp='3.2K/s', mk='cold'),
                  dict(tag='Round 1', ln='135,168', hit='96.7%', ihit='0.0%', ehit='96.7%', ttft='2.3s', tp='58.2K/s', mk='pool'),
                  dict(tag='Round 2', ln='139,264', hit='96.5%', ihit='0.0%', ehit='96.5%', ttft='2.4s', tp='57.1K/s', mk='pool'),
                  dict(tag='Round 3', ln='143,360', hit='96.3%', ihit='0.0%', ehit='96.3%', ttft='2.5s', tp='56.0K/s', mk='pool'),
                  dict(tag='Round 4', ln='147,456', hit='96.1%', ihit='0.0%', ehit='96.1%', ttft='2.6s', tp='55.0K/s', mk='pool'),
                  dict(tag='Round 5', ln='151,552', hit='95.9%', ihit='0.0%', ehit='95.9%', ttft='2.7s', tp='54.1K/s', mk='pool'),
              ])
    st['timeline'] = [
        ('14:32:05', 'Self-check passed: 1 prefill pod'),
        ('14:33:05', 'Warmup done: hit 0.0% · TTFT 41.2s'),
        ('14:35:10', 'Round 1 done: hit 96.7% · TTFT 2.3s'),
        ('14:36:40', 'Sequential done: 5/5 rounds ok · avg hit 96.3%'),
    ]
    return st


# ---------------- Rendering ----------------
def _tl_cap(H):
    return max(2, H - 26)


def _tl_base(level):
    return [4, 4, 3, 3, 2, 2, 1, 1, 0][min(level, 9)] if level < 9 else 0


def store_line(st, inner):
    s = st.get('store')
    if not s or not s.get('total'):
        return pad(paint('  mooncake store  ', fg=244) + paint('metrics unavailable (waiting)', fg=226), inner)
    used = s.get('master_alloc')
    if not used:
        used = s.get('seg_used') or 0.0
    frac = (used or 0.0) / s['total'] if s['total'] else 0.0
    col = 46 if frac < 0.7 else (226 if frac < 0.9 else 196)
    ev_n = int(s.get('evicted') or 0)
    ev_s = ' · evicted %d (%s)' % (ev_n, fmt_gb(s.get('evicted_bytes'))) if ev_n else ''
    return pad(paint(' mooncake store ', fg=244)
               + paint(' total ', fg=244) + paint(fmt_gb(s['total']), fg=231, bold=True)
               + paint(' │ used ', fg=244) + paint(fmt_gb(used), fg=231, bold=True)
               + paint(' (%.1f%%) ' % (frac * 100), fg=col)
               + paint(bar(frac, 8), fg=col)
               + paint(ev_s, fg=244), inner)


def seg_line(st, inner):
    s = st.get('store')
    if not s or not s.get('segs'):
        return pad(paint(' segment    ', fg=244) + paint('-', fg=244), inner)
    amap = st.get('seg_alias') or {}
    parts = []
    for addr in sorted(s['segs']):
        d = s['segs'][addr]
        ip = addr.split(':')[0]
        a = amap.get(ip, ip)
        parts.append(paint('%s %s/%s' % (a, fmt_gb(d.get('allocated') or 0),
                                         fmt_gb(d.get('total_capacity'))), fg=231))
    return pad(paint(' segment    ', fg=244) + ' · '.join(parts), inner)


def obs_lines(st, inner):
    o = st.get('obs')
    rows = []
    if not o:
        rows.append(pad(paint(' prefix cache hit rate ', fg=244) + paint('obs port unavailable', fg=226), inner))
        return rows
    q, h = o.get('queries') or 0, o.get('hits') or 0
    rate = (h / q * 100) if q else 0.0
    rows.append(pad(paint(' prefix cache hit rate ', fg=244)
                    + paint('%.1f%%' % rate, fg=hit_col(rate / 100), bold=True)
                    + paint(' (%s/%s tok)' % (fmt_k(h), fmt_k(q)), fg=244)
                    + paint(' │ KV usage ', fg=244)
                    + paint('%.1f%%' % ((o.get('kv_usage') or 0) * 100), fg=231), inner))
    eq, eh = o.get('ext_queries') or 0, o.get('ext_hits') or 0
    erate = (eh / eq * 100) if eq else 0.0
    rows.append(pad(paint(' external prefix cache hit rate ', fg=244)
                    + paint('%.1f%%' % erate, fg=hit_col(erate / 100), bold=True)
                    + paint(' (%s/%s tok)' % (fmt_k(eh), fmt_k(eq)), fg=244)
                    + paint(' │ store keys ', fg=244)
                    + paint(fmt_int(o.get('store_keys')), fg=231), inner))
    return rows


def eng_line(st, inner):
    e = st.get('eng') or {}
    if not e:
        return pad(paint(' prefix cache hit rate  ', fg=244) + paint('-', fg=244), inner)
    parts = []
    for a in sorted(e):
        r, q, h = e[a]
        parts.append(paint('%s %.1f%%' % (a, r * 100), fg=hit_col(r)))
    return pad(paint(' prefix cache hit rate  ', fg=244) + ' · '.join(parts), inner)


def req_table(st, inner, max_rows):
    rows = st.get('rows') or []
    out = [section_rule('Request Details', inner)]
    if not rows:
        out.append(pad(paint('  (waiting)  warming up, then sequential rounds appending tokens', fg=244), inner))
        return out
    G = '  '
    # All columns (headers and values) are left-aligned and equally wide, so each header and its
    # value start in the same column
    head = (paint(' ' + pad('Request', 8), fg=244) + G
            + paint(pad('Length(tok)', 11), fg=244) + G
            + paint(pad('KV hit', 8), fg=244) + G
            + paint(pad('prefix cache hit rate', 21), fg=244) + G
            + paint(pad('external prefix cache hit rate', 30), fg=244) + G
            + paint(pad('TTFT', 7), fg=244) + G
            + paint(pad('Throughput', 10), fg=244) + G
            + paint('Note', fg=244))
    out.append(pad(head, inner))
    for r in rows[-max_rows:]:
        try:
            hc = hit_col(float(r['hit'].rstrip('%')) / 100)
        except ValueError:
            hc = 231
        try:
            ec = 45 if float((r.get('ehit') or '0').rstrip('%')) > 0 else 244
        except ValueError:
            ec = 244
        mk = r.get('mk') or ''
        out.append(pad(paint(' ' + pad(r['tag'], 8), fg=231) + G
                       + paint(pad(r['ln'], 11), fg=244) + G
                       + paint(pad(r['hit'], 8), fg=hc, bold=True) + G
                       + paint(pad(r.get('ihit', '-'), 21), fg=244) + G
                       + paint(pad(r.get('ehit', '-'), 30), fg=ec, bold=(ec == 45)) + G
                       + paint(pad(r['ttft'], 7), fg=244) + G
                       + paint(pad(r.get('tp', '-'), 10), fg=244) + G
                       + (paint(mk, fg=45, bold=True) if mk else ' '), inner))
    return out


def ready_content(st, inner):
    """Ready state: start button (right under the ready line) + action hint + flow + config +
    environment"""
    rows = []
    rows.append('')
    label = '  ▶  S T A R T   T E S T  (Enter)  '
    btn = paint(label, fg=231, bg=45, bold=True)
    rows.append(pad(' ' + btn, inner))
    rows.append('')
    rows.append(pad(paint('  ' + '─' * (inner - 4), fg=238), inner))
    rows.append('')
    rows.append(pad(paint('  Flow      ', fg=244)
                    + paint(st.get('flow') or 'Self-check ▶ Warmup ▶ Sequential rounds', fg=231), inner))
    if st.get('cfg'):
        rows.append(pad(paint('  Config    ', fg=244) + paint(st['cfg'], fg=231), inner))
    sm = st.get('store')
    if sm and sm.get('total'):
        used = sm.get('master_alloc') or sm.get('seg_used') or 0.0
        rows.append(pad(paint('  Pool env  ', fg=244)
                        + paint('store %s / %s (%.1f%%)' % (fmt_gb(used), fmt_gb(sm['total']),
                                                             used / sm['total'] * 100), fg=231), inner))
    pods = st.get('pods') or []
    if pods:
        rows.append(pad(paint('            ', fg=244)
                        + paint('prefill pods: ' + ' '.join(alias(p['name']) for p in pods), fg=231), inner))
    rows.append('')
    return rows


def build_content(st, W, level, tl_n):
    inner = W - 2
    rows = []
    rows.append(phase_line(st, inner))
    if st.get('awaiting'):
        rows += ready_content(st, inner)
        return rows
    if st.get('note')():
        rows.append(pad(paint(' ' + st['note'](), fg=250, bold=True), inner))
    rows.append(section_rule('Mooncake KV Store', inner))
    rows.append(store_line(st, inner))
    rows += obs_lines(st, inner)
    # Config
    if st.get('cfg'):
        rows.append(section_rule('Test Config', inner))
        rows.append(pad(paint(' ' + st['cfg'], fg=231), inner))
    # Request details
    max_rows = max(2, 10 - level)
    rows += req_table(st, inner, max_rows)
    # Event stream
    if tl_n > 0:
        rows.append(section_rule('Events', inner))
        tl = st.get('timeline') or []
        for ts, msg in tl[-tl_n:]:
            rows.append(pad(paint(' %s ' % ts, fg=244) + paint(clip(msg, inner - 12), fg=231), inner))
    return rows


def status_line(st, W):
    if st.get('awaiting'):
        left = 'Press Enter / Space to start   ·   Q to quit'
    elif st.get('done'):
        left = 'Done — Q / Esc to quit'
    else:
        left = 'Q to quit'
    t = paint(time.strftime('%H:%M:%S'), fg=244)
    if vwidth(left) + 12 <= W:
        return pad(paint(left, fg=244) + ' ' * max(0, W - vwidth(left) - 11) + t, W)
    return pad(paint(clip(left, W - 11), fg=244) + ' ' * max(0, W - vwidth(clip(left, W - 11)) - 11) + t, W)


def render_frame(st, W, H):
    cap = _tl_cap(H)
    target = max(9, H - 3)
    chosen = None
    for level in range(0, 10):
        tl_n = min(cap, _tl_base(level))
        content = build_content(st, W, level, tl_n)
        lines = box('KVCache Offloading · Mooncake KV Store', content, W)
        if len(lines) + 1 <= target:
            chosen = (level, lines)
            break
    if chosen is None:
        content = build_content(st, W, 9, 0)
        lines = box('KVCache Offloading · Mooncake KV Store', content, W)
        chosen = (9, lines)
    level, lines = chosen
    available = max(0, H - 1)
    if len(lines) > available:
        lines = lines[:available]
    extra = available - len(lines)
    top = extra // 2
    bottom = extra - top
    lines = [pad(x, W) for x in lines]
    return [' ' * W] * top + lines + [' ' * W] * bottom + [status_line(st, W)]


def draw(st, start_t):
    st['elapsed'] = int(time.time() - start_t)
    W, H, left = term_size()
    lines = render_frame(st, W, H)
    if left:
        lines = [' ' * left + x for x in lines]
    body = '\n'.join(x + '\033[K' for x in lines)
    sys.stdout.write('\033[H' + body + '\033[J')
    sys.stdout.flush()


# ---------------- Sampling loop ----------------
def poll_metrics(st):
    """Background sampling of store + obs + per-instance prefix every TICK"""
    cfg = st['poll_cfg']
    while not st['poll_stop'].is_set():
        sm = store_metrics()
        if sm:
            st['store'] = sm
        om = obs_metrics(cfg['obs_url'])
        if om:
            st['obs'] = om
            if om.get('ext_keys') is not None:
                st['ext_est'] = om['ext_keys'] * cfg['tpk']
        eng = {}
        for p in get_engine_pods('prefill'):
            r = engine_prefix(p['ip']) if p.get('ready') else None
            if r:
                eng[alias(p['name'])] = r
        if eng:
            st['eng'] = eng
        st['seg_alias'] = seg_alias_map()
        st['poll_stop'].wait(cfg['tick'])


# ---------------- Self-check ----------------
def run_check():
    sizes = [(60, 24), (80, 30), (118, 40), (160, 50), (118, 24), (80, 20)]
    cases = [('idle', base_state([])), ('full', fixture_state())]
    bad = 0
    for name, st in cases:
        for W, H in sizes:
            lines = render_frame(st, W, H)
            issues = []
            if len(lines) != H:
                issues.append('lines %d != %d' % (len(lines), H))
            for i, ln in enumerate(lines):
                if vwidth(ln) != W:
                    issues.append('line %d width %d != %d' % (i + 1, vwidth(ln), W))
                    break
            if issues:
                bad += 1
                print('FAIL %-5s %3dx%-3d  %s' % (name, W, H, '; '.join(issues)))
            else:
                print('OK   %-5s %3dx%-3d  lines=%d' % (name, W, H, len(lines)))
    print('check done: %d cases, %d failed' % (len(cases) * len(sizes), bad))
    return 0 if bad == 0 else 1


def wait_start(st, start_t):
    """On entry the UI stays in the ready state; the test starts only on Enter/Space"""
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd) if (termios and not EMBEDDED) else None
    if termios and not EMBEDDED:
        tty.setcbreak(fd)
    try:
        st['pods'] = get_engine_pods('prefill')
        st['store'] = store_metrics()
        st['obs'] = obs_metrics(st['poll_cfg']['obs_url'])
        st['note'] = lambda: IDLE_NOTE
        while True:
            draw(st, start_t)
            if termios:
                r, _, _ = select.select([fd], [], [], 2.0)
                if not r:
                    st['pods'] = get_engine_pods('prefill') or st['pods']
                    st['store'] = store_metrics() or st['store']
                    continue
                ch = os.read(fd, 1)
                if ch in (b'\r', b'\n', b' '):
                    return True
                if ch in (b'q', b'Q', b'\x1b'):
                    return False
            else:
                line = sys.stdin.readline().strip().lower()
                return line not in ('q', 'quit')
    finally:
        if old is not None:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)


# ---------------- Main flow ----------------
def main():
    global COLOR_ON, OVERRIDE_W, OVERRIDE_H, EMBEDDED
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', default=DEF_URL)
    ap.add_argument('--obs-url', default=DEF_OBS, help='coordinator observability metrics endpoint')
    ap.add_argument('--model', default=MODEL_ID)
    ap.add_argument('--rounds', type=int, default=5, help='number of sequential rounds after warmup')
    ap.add_argument('--first-tokens', type=int, default=131072, help='first-round length L0 (tokens)')
    ap.add_argument('--step-tokens', type=int, default=4096, help='tokens appended to the previous round each round')
    ap.add_argument('--max-tokens', type=int, default=16, help='tokens generated per request')
    ap.add_argument('--timeout', type=int, default=900, help='per-request timeout (s)')
    ap.add_argument('--tokens-per-key', type=int, default=32, help='external key-to-token estimate factor')
    ap.add_argument('--inter-round-wait', type=float, default=12.0,
                    help='seconds between rounds (wait for async AscendStoreConnector puts, default 12s)')
    ap.add_argument('--snapshot', action='store_true', help='render one frame and exit')
    ap.add_argument('--fixture', action='store_true', help='render full sample with --snapshot')
    ap.add_argument('--check', action='store_true', help='multi-size rendering self-check')
    ap.add_argument('--embedded', action='store_true', help='embedded invocation from main.py')
    ap.add_argument('--lang', choices=['en', 'zh'], default='en', help='accepted for main.py launcher')
    ap.add_argument('--width', type=int, default=0)
    ap.add_argument('--height', type=int, default=0)
    ap.add_argument('--no-color', action='store_true')
    a = ap.parse_args()

    COLOR_ON = (not a.no_color) and os.environ.get('NO_COLOR') is None
    OVERRIDE_W, OVERRIDE_H = a.width, a.height
    EMBEDDED = a.embedded

    if a.check:
        return run_check()
    if a.fixture and not a.snapshot:
        print('--fixture is only for --snapshot / --check', file=sys.stderr)
        return 2

    if a.snapshot:
        if a.fixture:
            st = fixture_state()
        else:
            st = base_state([])
            st['elapsed'] = 0
            st['pods'] = get_engine_pods('prefill')
            st['store'] = store_metrics()
            st['obs'] = obs_metrics(a.obs_url)
            if st['obs'] and st['obs'].get('ext_keys') is not None:
                st['ext_est'] = st['obs']['ext_keys'] * a.tokens_per_key
            eng = {}
            for p in st['pods']:
                r = engine_prefix(p['ip']) if p.get('ready') else None
                if r:
                    eng[alias(p['name'])] = r
            if eng:
                st['eng'] = eng
            st['seg_alias'] = seg_alias_map()
            st['cfg'] = ('Sequential %d rounds · first %s tok · +%d tok/round · prefix caching %s'
                         % (a.rounds, fmt_int(a.first_tokens), a.step_tokens, 'off'))
            st['flow'] = ('Self-check ▶ Warmup ▶ Sequential %d rounds (+%d tok/round)'
                          % (a.rounds, a.step_tokens))
        W, H, left = term_size()
        lines = render_frame(st, W, H)
        if left:
            lines = [' ' * left + x for x in lines]
        sys.stdout.write('\n'.join(lines) + '\n')
        return

    if not sys.stdin.isatty() and not EMBEDDED:
        print('interactive terminal required; use --snapshot to preview.', file=sys.stderr)
        return

    old = None
    if not EMBEDDED:
        if termios is None:
            print('interactive terminal unsupported; use --snapshot to preview.', file=sys.stderr)
            return
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        tty.setcbreak(fd)
        sys.stdout.write('\033[?1049h\033[?25l\033[2J')
        sys.stdout.flush()
    start = time.time()
    st = base_state(timeline)
    st['poll_cfg'] = dict(obs_url=a.obs_url, tpk=a.tokens_per_key, tick=TICK)
    st['poll_stop'] = threading.Event()
    st['cfg'] = ('Sequential %d rounds · first %s tok · +%d tok/round · prefix caching %s'
                 % (a.rounds, fmt_int(a.first_tokens), a.step_tokens, 'off'))
    st['flow'] = ('Self-check ▶ Warmup ▶ Sequential %d rounds (+%d tok/round)'
                  % (a.rounds, a.step_tokens))
    try:
        if not wait_start(st, start):
            return
        st['awaiting'] = False
        start = time.time()
        ev('start: pooling test')
        st['poll_stop'].clear()
        threading.Thread(target=poll_metrics, args=(st,), daemon=True).start()

        # ---- Phase 0: environment self-check ----
        st['phase'] = 0
        t0 = time.time()
        pods = []
        while time.time() - t0 < 300:
            st['note'] = lambda: 'self-check: prefill pods + store obs port (%.0fs)' % (time.time() - t0)
            pods = get_engine_pods('prefill')
            st['pods'] = pods
            draw(st, start)
            if pods and st['store'] and st['obs']:
                break
            time.sleep(TICK)
        if not pods:
            ev('self-check failed: no ready prefill pod, exit')
            return
        ev('self-check passed: %d prefill pods: %s' % (
            len(pods), ' '.join(alias(p['name']) for p in pods)))
        # Calibrate chars/token (silently)
        st['note'] = lambda: 'calibrating chars/token'
        c0, pt0, err = calibrate(a.url, a.model)
        if err and not pt0:
            ev('calibration failed: %s, exit' % err)
            return
        draw(st, start)

        # ---- Phase 1: pool warmup (1 round, base prefix only) ----
        st['phase'] = 1
        url, model = a.url, a.model
        seed = int(time.time()) % 10 ** 8
        warm = PromptKit(a.first_tokens, 0, 1, 1, seed=seed)
        st['note'] = lambda: 'warmup (%s tok)' % fmt_int(a.first_tokens)
        draw(st, start)
        s0 = hits_snapshot(st.get('pods'))
        ttft, usage, err = chat_full(url, model, warm.get(1, 1), a.max_tokens, a.timeout)
        pt, _ = usage_hit(usage)
        s1 = hits_snapshot(st.get('pods'))
        local_tok, ext_tok = hits_delta(s0, s1)
        if err:
            ev('warmup failed: %s' % clip(err, 80))
            st['rows'].append(dict(tag='Warmup', ln='-', hit='ERR',
                                   ihit='-', ehit='-', ttft='-', tp='-', mk='fail'))
        else:
            row = mk_row(st, 'Warmup', pt, local_tok, ext_tok, ttft)
            st['rows'].append(row)
            ev('warmup done: hit %s · TTFT %s' % (row['hit'], row['ttft']))
        draw(st, start)
        time.sleep(a.inter_round_wait)   # wait for the async AscendStoreConnector write to finish

        # ---- Phase 2: single-concurrency rounds (each round appends step tokens to the
        # end of the previous round's prompt) ----
        st['phase'] = 2
        R = a.rounds
        seq = PromptKit(a.first_tokens, a.step_tokens, 1, R, seed=seed)
        rates = []
        for r in range(1, R + 1):
            toks = a.first_tokens + r * a.step_tokens
            st['note'] = lambda r=r, toks=toks: 'sequential round %d/%d (%s tok)' % (
                r, R, fmt_int(toks))
            draw(st, start)
            s0 = hits_snapshot(st.get('pods'))
            ttft, usage, err = chat_full(url, model, seq.get(1, r), a.max_tokens, a.timeout)
            pt, _ = usage_hit(usage)
            s1 = hits_snapshot(st.get('pods'))
            local_tok, ext_tok = hits_delta(s0, s1)
            if err:
                ev('round %d/%d failed: %s' % (r, R, clip(err, 80)))
                st['rows'].append(dict(tag='Round %d' % r, ln='-', hit='ERR',
                                       ihit='-', ehit='-', ttft='-', tp='-', mk='fail'))
            else:
                row = mk_row(st, 'Round %d' % r, pt, local_tok, ext_tok, ttft)
                rates.append(float(row['hit'].rstrip('%') or 0))
                st['rows'].append(row)
                ev('round %d/%d done: hit %s · TTFT %s' % (r, R, row['hit'], row['ttft']))
            draw(st, start)
            if r < R:
                time.sleep(a.inter_round_wait)   # wait for the async pool write
        ev('sequential done: %d/%d rounds ok · avg hit %s%%'
           % (len(rates), R, ('%.1f' % (sum(rates) / len(rates))) if rates else '-'))

        # ---- Done (no summary); wait for a key press to exit ----
        st['note'] = lambda: 'done'
        st['done'] = True
        draw(st, start)
        try:
            fd = sys.stdin.fileno()
            while True:
                r, _, _ = select.select([fd], [], [], 5.0)
                if not r:
                    continue
                ch = os.read(fd, 1)
                if ch in (b'q', b'Q', b'\x1b', b'\x03'):
                    break
        except Exception:
            pass
    finally:
        st['poll_stop'].set()
        if old is not None:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
            sys.stdout.write('\033[?1049l\033[?25h')
            sys.stdout.flush()


if __name__ == '__main__':
    sys.exit(main() or 0)
