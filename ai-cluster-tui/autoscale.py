#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MindIE-Motor autoscaling (TUI)
Phases: environment self-check → steady baseline → load injection · scale-out
        → full-load observation → stop load · scale-in → summary
Load generator: runs `vllm bench serve` inside the container (HF_HUB_OFFLINE + local tokenizer)

Usage:
  python3 autoscale.py                 Standalone run (Ctrl-C to exit)
"""
import argparse
import json
import os
import re
import select
import subprocess
import sys
import threading
import time
import unicodedata
from collections import deque
from urllib import request as ureq
_NO_PROXY = ureq.build_opener(ureq.ProxyHandler({}))  # bypass HTTP_PROXY when reaching Pod IPs

try:
    import termios
    import tty
except ImportError:          # under Windows / non-POSIX this is only needed for snapshot
    termios = None
    tty = None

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
    'prefill_pod',
    'prefill_scaler',
    'decode_scaler',
    'tokenizer_path',
    'load_dataset_pod',
    'model_id',
    'coordinator_host',
    'coordinator_port',
    'observability_url',
    'engine_metrics_port',
    'autoscale_bench_log',
    'autoscale_report',
)
_CFG = _cfg_load()
_CFG_MISSING = [k for k in _CFG_REQUIRED if k not in _CFG]
if _CFG_MISSING:
    raise SystemExit('config.toml: missing keys: %s' % ', '.join(_CFG_MISSING))

NS = _CFG['namespace']
PREFILL_POD = _CFG['prefill_pod']
TOK_PATH = _CFG['tokenizer_path']
COORD_HOST = _CFG['coordinator_host']
COORD_PORT = _CFG['coordinator_port']
COORD_URL = 'http://%s:%d' % (COORD_HOST, COORD_PORT)
OBS_URL = _CFG['observability_url']
MODEL_ID = _CFG['model_id']
BENCH_LOG = _cfg_resolve(_CFG['autoscale_bench_log'])
REPORT = _cfg_resolve(_CFG['autoscale_report'])
PREFILL_SCALER = _CFG['prefill_scaler']
DECODE_SCALER = _CFG['decode_scaler']
BASE_DIR = _HERE
LOAD_DATASET_LOCAL = os.path.join(BASE_DIR, 'load_dataset.jsonl')
LOAD_DATASET_POD = _CFG['load_dataset_pod']
for _p in (BENCH_LOG, REPORT):
    try:
        os.makedirs(os.path.dirname(_p) or '.', exist_ok=True)
    except OSError:
        pass
TICK = 0.25
LANG = 'en'


def T(zh, en):
    return en if LANG == 'en' else zh


PHASES = ['环境自检', '稳态基线', '负载注入·等待扩容', '满载观察', '停载·等待缩容', '运行总结']
PHASES_EN = ['Environment Check', 'Baseline', 'Load Injection · Waiting Scale-out',
             'Full-load Observation', 'Stop Load · Waiting Scale-in', 'Summary']
PHASE_SHORT = ['自检', '稳态', '扩容', '满载', '缩容', '总结']
PHASE_SHORT_EN = ['Check', 'Baseline', 'Scale-out', 'Full Load', 'Scale-in', 'Summary']


def phase_name(i):
    return PHASES_EN[i] if LANG == 'en' else PHASES[i]


def phase_short(i):
    return PHASE_SHORT_EN[i] if LANG == 'en' else PHASE_SHORT[i]
LB_PORT = _CFG['engine_metrics_port']   # engine (vllm serve) metrics port, bound to the Pod IP
MODEL_FULL = 'DeepSeek-V4.1-Flash-1017'
NO_BENCH = (None, None, None, None, [])

NPU_CACHE = {}
NPU_LOCK = threading.Lock()
NPU_STOP = threading.Event()
LB_CACHE = {}
LB_TS = 0.0
LB_LOCK = threading.Lock()

MAX_W = 160
MIN_W = 60
COLOR_ON = True
OVERRIDE_W = 0
OVERRIDE_H = 0
EMBEDDED = False

timeline = []          # (t, msg)
lb_win = deque()       # (ts, {pod: cumulative successes}) rolling window for the last ~30s rates
ANSI_RE = re.compile(r'\x1b\[[0-9;]*m')


def ev(msg):
    timeline.append((time.strftime('%H:%M:%S'), msg))
    try:
        with open(REPORT, 'a') as f:
            f.write('%s %s\n' % (timeline[-1][0], msg))
    except Exception:
        pass


def read_report_timeline(n=7):
    try:
        lines = open(REPORT, errors='ignore').read().splitlines()
    except Exception:
        return []
    out = []
    for line in lines[-n:]:
        m = re.match(r'(\d\d:\d\d:\d\d)\s+(.*)', line)
        if m:
            out.append((m.group(1), m.group(2)))
    return out


def run(args, timeout=15):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=timeout).stdout
    except Exception:
        return ''


def curl(url, timeout=6):
    try:
        return _NO_PROXY.open(url, timeout=timeout).read().decode()
    except Exception:
        return ''


# ---------------- Colors and width ----------------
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
    if not codes:
        return s
    return '\x1b[' + ';'.join(codes) + 'm' + s + '\x1b[0m'


def cw(ch):
    return 2 if unicodedata.east_asian_width(ch) in ('W', 'F') else 1


def vwidth(s):
    return sum(cw(ch) for ch in ANSI_RE.sub('', s))


def pad(s, w):
    return s + ' ' * max(0, w - vwidth(s))


def lpad(s, w):
    return ' ' * max(0, w - vwidth(s)) + s


def center(s, w):
    d = max(0, w - vwidth(s))
    left = d // 2
    return ' ' * left + s + ' ' * (d - left)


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
    """When the content is too wide, fall back to colorless clipping so the border never breaks"""
    if vwidth(s) <= w:
        return s
    return clip(ANSI_RE.sub('', s), w)


def rpad(s, w):
    """Keep at least one cell between right-column content and the border"""
    return pad(fit(s, max(0, w - 1)) + ' ', w)


def wrap_plain(s, w):
    lines, cur, curw = [], [], 0
    for ch in s:
        c = cw(ch)
        if curw + c > w:
            lines.append(''.join(cur))
            cur, curw = [], 0
        cur.append(ch)
        curw += c
    if cur:
        lines.append(''.join(cur))
    return lines or ['']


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


def flow(segs, width):
    """Wrap colored segments into multiple lines by display width"""
    lines, cur = [], ''
    for seg in segs:
        piece = ('   ' if cur else '') + seg
        if cur and vwidth(cur) + vwidth(piece) > width - 2:
            lines.append(cur)
            cur = ' ' + seg
        else:
            cur += piece
    if cur:
        lines.append(cur)
    return lines or ['']


def seg(label, value, fg=231):
    return paint(label, fg=244) + ' ' + paint(value, fg=fg, bold=True)


def fmt(v, spec='%.1f'):
    return spec % v if isinstance(v, (int, float)) else '-'


def tps(v):
    if not isinstance(v, (int, float)):
        return '-'
    return '%.1fk' % (v / 1000.0) if v >= 1000 else '%.0f' % v


def sz(gb):
    return '%.1fT' % (gb / 1000.0) if gb >= 1000 else '%.0fG' % gb


def model_label(model_id):
    return MODEL_FULL if model_id == MODEL_ID else (model_id or '-')


# ---------------- Drawing primitives ----------------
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


def hjoin(blocks, gap=1):
    h = max(len(b) for b in blocks)
    widths = [max(vwidth(x) for x in b) for b in blocks]
    out = []
    for i in range(h):
        row = [pad(b[i] if i < len(b) else '', w) for b, w in zip(blocks, widths)]
        out.append((' ' * gap).join(row))
    return out


def bar(frac, w=8):
    frac = max(0.0, min(1.0, frac))
    f = int(round(frac * w))
    return '█' * f + '░' * (w - f)


def section_rule(label, width, fg=238):
    t = ' ' + label + ' '
    return paint(t, fg=250, bold=True) + paint('─' * max(0, width - vwidth(t)), fg=fg)


# ---------------- Data collection ----------------
def _num(v):
    try:
        return float(v)
    except Exception:
        return None


def get_hpas():
    try:
        j = json.loads(run(['kubectl', 'get', 'hpa', '-n', NS, '-o', 'json']) or '{}')
    except Exception:
        return {}
    out = {}
    for it in j.get('items', []):
        st, sp = it.get('status', {}), it.get('spec', {})
        ext_spec = {}
        for m in (sp.get('metrics') or []):
            if 'external' in m:
                ext_spec = m['external']
                break
        tgt = _num((ext_spec.get('target') or {}).get('averageValue'))
        if tgt is None:
            tgt = _num((ext_spec.get('target') or {}).get('value'))
        metric = (ext_spec.get('metric') or {}).get('name', '')
        cur = None
        cms = st.get('currentMetrics') or []
        if cms:
            ext = cms[0].get('external', {})
            c = ext.get('current') or {}
            cur = _num(c.get('averageValue'))
            if cur is None:
                cur = _num(c.get('value'))
            if not metric:
                metric = (ext.get('metric') or {}).get('name', '')
        out[it['metadata']['name']] = dict(
            cur_rep=st.get('currentReplicas'), des_rep=st.get('desiredReplicas'),
            mn=sp.get('minReplicas'), mx=sp.get('maxReplicas'),
            m_cur=cur, m_tgt=tgt, metric=metric,
            cond=(st.get('conditions') or [{}])[-1].get('reason', ''))
    return out


ENG_UP = {}   # pod -> (restartCount, engine ready)


def engine_up(name, ip, rc):
    """Real readiness signal: the instance metrics endpoint podIP:10000/metrics is reachable
    (the vLLM api-server serves only after engine init, so 200 means the engine is usable)"""
    c = ENG_UP.get(name)
    if c and c[0] == rc and c[1]:
        return True
    up = bool(ip) and bool(curl('http://%s:%d/metrics' % (ip, LB_PORT), 2))
    ENG_UP[name] = (rc, up)
    return up


def get_pods():
    try:
        j = json.loads(run(['kubectl', 'get', 'pods', '-n', NS, '-o', 'json']) or '{}')
    except Exception:
        return []
    pods = []
    for it in j.get('items', []):
        name = it['metadata']['name']
        if not re.match(r'vllm-0-(prefill|decode)-\d+-\d+$', name):
            continue
        ann = it['metadata'].get('annotations', {})
        cs = (it.get('status', {}).get('containerStatuses') or [{}])
        st = it.get('status', {})
        rk = bool(cs and cs[0].get('ready'))
        rc = cs[0].get('restartCount', 0) if cs else 0
        up = engine_up(name, st.get('podIP', ''), rc) if rk else False
        pods.append(dict(
            name=name, phase=st.get('phase', '?'),
            ready=bool(rk and up), ready_k8s=rk,
            age=st.get('startTime', '?')[11:16] if st.get('startTime') else '?',
            devices=ann.get('huawei.com/npu', '-'),
            ip=st.get('podIP', '')))
    return sorted(pods, key=lambda p: p['name'])


def get_npu_raw():
    lines = run(['npu-smi', 'info'], 20).splitlines()
    npus, i = {}, 0
    while i < len(lines):
        m = re.match(r'^\|\s*(\d+)\s*\|\s*(\S+)\s*\|\s*(\S+)\s*\|', lines[i])
        if m and 'Ascend' in lines[i]:
            nid, health = int(m.group(1)), m.group(3)
            power = temp = None
            m3 = re.match(r'^\|\s*\d+\s*\|\s*\S+\s*\|\s*\S+\s*\|\s*([\d.]+)\s+([\d.]+)', lines[i])
            if m3:
                power, temp = float(m3.group(1)), float(m3.group(2))
            util = hu = ht = 0
            if i + 1 < len(lines):
                m2 = re.search(r'NA\s*\|\s*(\d+)\s+(\d+)\s*/\s*(\d+)\s+(\d+)\s*/\s*(\d+)', lines[i + 1])
                if m2:
                    util = int(m2.group(1))
                    hu = int(m2.group(4))
                    ht = int(m2.group(5))
            npus[nid] = dict(util=util, hu=hu, ht=ht, health=health, power=power, temp=temp)
            i += 2
        else:
            i += 1
    return npus


def get_npu():
    global NPU_CACHE
    with NPU_LOCK:
        if NPU_CACHE:
            return dict(NPU_CACHE)
    data = get_npu_raw()
    with NPU_LOCK:
        NPU_CACHE = data
    return data


def npu_loop(stop):
    global NPU_CACHE
    while not stop.is_set():
        try:
            data = get_npu_raw()
            with NPU_LOCK:
                NPU_CACHE = data
        except Exception:
            pass
        stop.wait(1.5)


def get_load():
    d = {}
    txt = curl(OBS_URL, 5)  # local port-forward to the metrics endpoint
    for k in ('motor:request_rate', 'motor:prompt_tokens_per_second',
              'motor:generation_tokens_per_second', 'vllm:num_requests_waiting'):
        m = re.search(r'^' + re.escape(k) + r'(?:\{[^}]*\})?\s+([\d.eE+-]+)', txt, re.M)
        d[k] = float(m.group(1)) if m else None
    d['waiting_all'] = d.get('vllm:num_requests_waiting')
    d['rps'] = d.get('motor:request_rate')
    d['ptps'] = d.get('motor:prompt_tokens_per_second')
    d['gtps'] = d.get('motor:generation_tokens_per_second')
    d['waiting'] = d.get('vllm:num_requests_waiting')
    try:
        j = json.loads(curl(COORD_URL + '/v1/models', 5))  # local port-forward to the Coordinator
        dd = j['data'][0]
        d['p_inst'], d['d_inst'] = dd['p_instances_num'], dd['d_instances_num']
        d['model'] = dd.get('id', '-')
    except Exception:
        d['p_inst'] = d['d_inst'] = None
        d['model'] = '-'
    return d


def bench_info(proc):
    alive = proc is not None and proc.poll() is None
    sent = total = done = None
    tail = []
    try:
        txt = open(BENCH_LOG, errors='ignore').read()
        m = re.findall(r'(\d+)/(\d+)\s*\[', txt)
        if m:
            sent, total = int(m[-1][0]), int(m[-1][1])
        m2 = re.search(r'Successful requests:\s*(\d+)', txt)
        if m2:
            done = int(m2.group(1))
        tail = [l for l in txt.splitlines() if l.strip()][-2:]
    except Exception:
        pass
    return alive, sent, total, done, tail


def bench_finished(bench):
    if not bench or bench[0] is None:
        return False
    alive, sent, total, done, tail = bench
    if not alive or done is not None:
        return True
    return bool(total and sent is not None and sent >= total)


def reset_prefix_cache():
    """Try to clear each engine's prefix cache (requires VLLM_SERVER_DEV_MODE=1)"""
    out = []
    for p in get_pods():
        if '-prefill-' not in p.get('name', ''):
            continue
        ip = p.get('ip') or ''
        if not ip:
            continue
        state = 'off'
        for _ in range(4):
            try:
                req = ureq.Request(
                    'http://%s:%d/reset_prefix_cache'
                    '?reset_external=true&reset_running_requests=true' % (ip, LB_PORT),
                    data=b'', method='POST')
                with _NO_PROXY.open(req, timeout=3) as r:
                    txt = r.read().decode()
                state = 'ok' if 'true' in txt else 'busy'
                if state == 'ok':
                    break
            except Exception:
                state = 'off'
            time.sleep(1.0)
        out.append('%s:%s' % (alias(p['name']), state))
    return out


def get_lb(pods):
    """Scrape vllm metrics per engine instance (PodIP:10000/metrics) to judge scheduling balance"""
    global LB_CACHE, LB_TS
    now = time.time()
    names_now = {p['name'] for p in pods}
    with LB_LOCK:
        if LB_CACHE and now - LB_TS < 2.0 and set(LB_CACHE) == names_now:
            return dict(LB_CACHE)
    out = {}
    for p in pods:
        if not p.get('ip'):
            continue
        txt = curl('http://%s:%d/metrics' % (p['ip'], LB_PORT), 3)
        if not txt:
            out[p['name']] = None
            continue

        def g(metric):
            vals = re.findall(r'^' + metric + r'\{[^}]*\}\s+([\d.eE+-]+)', txt, re.M)
            return sum(float(v) for v in vals) if vals else 0.0

        out[p['name']] = dict(
            running=g('vllm:num_requests_running'),
            waiting=g('vllm:num_requests_waiting'),
            success=g('vllm:request_success_total'),
            ptok=g('vllm:prompt_tokens_total'),
            gtok=g('vllm:generation_tokens_total'))
    ready = {p['name']: p['ready'] for p in pods}
    lb_push({k: v for k, v in out.items() if ready.get(k)})
    with LB_LOCK:
        LB_CACHE = out
        LB_TS = now
    return out


def lb_push(lb):
    t = time.time()
    lb_win.append((t, {
        k: (dict(success=v['success'], ptok=v['ptok'], gtok=v['gtok'])
            if v else None)
        for k, v in lb.items()}))
    while lb_win and t - lb_win[0][0] > 30:
        lb_win.popleft()


def lb_rates():
    """Per-instance request rate (rps) over the recent window"""
    if len(lb_win) < 2:
        return {}
    t0, c0 = lb_win[0]
    t1, c1 = lb_win[-1]
    dt = t1 - t0
    if dt < 1:
        return {}
    rates = {}
    for n in set(c0) | set(c1):
        a = c0.get(n) or {}
        b = c1.get(n) or {}
        rates[n] = max(0.0, b.get('success', 0) - a.get('success', 0)) / dt
    return rates


def lb_flow():
    """Overall traffic in the window: request rps, prefill tok/s, decode tok/s (counter deltas)"""
    if len(lb_win) < 2:
        return {}
    t0, c0 = lb_win[0]
    t1, c1 = lb_win[-1]
    dt = t1 - t0
    if dt < 1:
        return {}
    rps = ptps = gtps = 0.0
    for n in set(c0) | set(c1):
        a = c0.get(n) or {}
        b = c1.get(n) or {}
        if '-prefill-' in n:
            rps += max(0.0, b.get('success', 0) - a.get('success', 0)) / dt
            ptps += max(0.0, b.get('ptok', 0) - a.get('ptok', 0)) / dt
        elif '-decode-' in n:
            gtps += max(0.0, b.get('gtok', 0) - a.get('gtok', 0)) / dt
    return dict(rps=rps, ptps=ptps, gtps=gtps)


def lb_verdict(rates, names):
    """Judge balance from each instance's share of the traffic"""
    vals = [rates.get(n, 0.0) for n in names]
    s = sum(vals)
    if s < 0.05:
        return None, []
    shares = [v / s for v in vals]
    mx = max(shares)
    mn = min(shares)
    if mn <= 0.01:
        return T('失衡(有实例近乎零流量)', 'Imbalanced (an instance has near-zero traffic)'), shares
    r = mx / mn
    if r <= 1.3:
        return T('均衡 · max/min=%.2f', 'Balanced · max/min=%.2f') % r, shares
    if r <= 2.0:
        return T('轻度不均 · max/min=%.2f', 'Slightly uneven · max/min=%.2f') % r, shares
    return T('明显失衡 · max/min=%.2f', 'Clearly imbalanced · max/min=%.2f') % r, shares


def _vshort(vd):
    """Compact verdict: keep only the verdict text and leave width for per-node rates"""
    if not vd:
        return 'n/a'
    if vd.startswith(('均衡', 'Balanced')):
        return '✓' + vd.rsplit('=', 1)[-1].strip()
    if vd.startswith(('轻度', 'Slightly')):
        return '~' + vd.rsplit('=', 1)[-1].strip()
    if vd.startswith(('明显', 'Clearly')):
        return '✗' + vd.rsplit('=', 1)[-1].strip()
    return '✗'


def collect_state(bench=NO_BENCH, push=True):
    hpas, pods, npus, load = get_hpas(), get_pods(), get_npu(), get_load()
    lb = get_lb(pods)
    vals = [(v.get('success'), v.get('running'), v.get('waiting'))
            for v in lb.values() if v]
    lb_shared = (len(vals) >= 2 and len(set(vals)) == 1
                 and (vals[0][0] > 0 or vals[0][1] > 0))
    return dict(hpas=hpas, pods=pods, npus=npus, load=load, lb=lb,
                lb_shared=lb_shared, rates=lb_rates(), flow=lb_flow(),
                bench=bench, timeline=list(timeline), ts=time.time())


# ---------------- Fixed fixtures (style acceptance / self-check) ----------------
def _npu(util, hbm_pct, ht, power, temp):
    # fixtures are given in npu-smi MB units, assuming 64GB per card
    ht = ht if ht > 100 else 65536
    return dict(util=util, hu=int(ht * hbm_pct / 100.0), ht=ht,
                health='OK', power=power, temp=temp)


def _pod(name, ready, phase, devices, ip):
    return dict(name=name, phase=phase, ready=ready, devices=devices, ip=ip,
                age='12:04')


def fixture_state(kind='steady'):
    """Deterministic fixture that touches no cluster; used by --snapshot / --check"""
    if kind == 'scaling':
        pods = [
            _pod('vllm-0-decode-0-0', True, 'Running', 'npu-2,npu-3', '10.0.0.12'),
            _pod('vllm-0-decode-1-0', False, 'ContainerCreating', 'npu-6,npu-7', ''),
            _pod('vllm-0-prefill-0-0', True, 'Running', 'npu-0,npu-1', '10.0.0.11'),
            _pod('vllm-0-prefill-1-0', False, 'Running', 'npu-4,npu-5', '10.0.0.15'),
            _pod('vllm-0-decode-2-0', False, 'ContainerCreating', 'npu-2,npu-3', ''),
            _pod('vllm-0-decode-3-0', False, 'ContainerCreating', 'npu-6,npu-7', ''),
            _pod('vllm-0-prefill-2-0', False, 'ContainerCreating', 'npu-0,npu-1', ''),
            _pod('vllm-0-prefill-3-0', False, 'ContainerCreating', 'npu-4,npu-5', ''),
        ]
        hpas = {
            'vllm-0-prefill-scaler': dict(cur_rep=1, des_rep=4, mn=1, mx=4,
                                          m_cur=1.8, m_tgt=1.0, cond='ScalingActive'),
            'vllm-0-decode-scaler': dict(cur_rep=1, des_rep=4, mn=1, mx=4,
                                         m_cur=1.4, m_tgt=1.0, cond='ScalingActive'),
        }
        load = dict(rps=12.4, ptps=8200.0, gtps=1900.0, waiting=7,
                    p_inst=2, d_inst=2, model='deepseek_v2_lite_chat')
        rates = {'vllm-0-prefill-0-0': 8.1, 'vllm-0-prefill-1-0': 3.2,
                 'vllm-0-prefill-2-0': 2.6, 'vllm-0-prefill-3-0': 2.2,
                 'vllm-0-decode-0-0': 7.8, 'vllm-0-decode-1-0': 2.9,
                 'vllm-0-decode-2-0': 2.4, 'vllm-0-decode-3-0': 2.0}
        lb = {
            'vllm-0-prefill-0-0': dict(running=16, waiting=4, success=1840, ptok=0, gtok=0),
            'vllm-0-prefill-1-0': dict(running=6, waiting=3, success=420, ptok=0, gtok=0),
            'vllm-0-prefill-2-0': dict(running=0, waiting=0, success=0, ptok=0, gtok=0),
            'vllm-0-prefill-3-0': dict(running=0, waiting=0, success=0, ptok=0, gtok=0),
            'vllm-0-decode-0-0': dict(running=15, waiting=0, success=1790, ptok=0, gtok=0),
            'vllm-0-decode-1-0': dict(running=5, waiting=0, success=390, ptok=0, gtok=0),
            'vllm-0-decode-2-0': dict(running=0, waiting=0, success=0, ptok=0, gtok=0),
            'vllm-0-decode-3-0': dict(running=0, waiting=0, success=0, ptok=0, gtok=0),
        }
        bench = (True, 613, 5000, 0, ['[  12%] 613/5000  elapsed 02:18  rps 13.3'])
        ph, el, remain = 2, 138, 462
        note = T('已注入负载 138s — 等待 HPA 扩容 + 实例就绪(2/8 Ready)', 'Load injected 138s — waiting for scale-out and readiness (2/8 Ready)')
        tl = [('14:30:12', T('运行开始', 'Run start')),
              ('14:30:18', T('自检通过: HPA×4 Pod×4 NPU×8 Coordinator=OK', 'Self-check: HPA×4 Pod×4 NPU×8 Coordinator=OK')),
              ('14:30:33', T('启动负载: 并发128/输入4096/输出128/5000条', 'Start load: conc 128 / in 4096 / out 128 / 5000')),
              ('14:31:02', T('HPA prefill 副本 → 2', 'HPA prefill replicas → 2')),
              ('14:31:05', T('HPA decode 副本 → 2', 'HPA decode replicas → 2')),
              ('14:31:41', T('Pod 启动: vllm-0-prefill-1-0', 'Pod started: vllm-0-prefill-1-0')),
              ('14:31:44', T('Pod 启动: vllm-0-decode-1-0', 'Pod started: vllm-0-decode-1-0'))]
        npus = {0: _npu(92, 58, 64, 241, 68), 1: _npu(90, 57, 64, 238, 67),
                2: _npu(76, 41, 64, 205, 63), 3: _npu(74, 40, 64, 201, 62),
                4: _npu(58, 22, 64, 168, 58), 5: _npu(55, 21, 64, 164, 57),
                6: _npu(41, 12, 64, 132, 54), 7: _npu(39, 11, 64, 129, 53)}
    elif kind == 'scaled':
        pods = [
            _pod('vllm-0-decode-0-0', True, 'Running', 'npu-2,npu-3', '10.0.0.12'),
            _pod('vllm-0-decode-1-0', True, 'Running', 'npu-6,npu-7', '10.0.0.16'),
            _pod('vllm-0-prefill-0-0', True, 'Running', 'npu-0,npu-1', '10.0.0.11'),
            _pod('vllm-0-prefill-1-0', True, 'Running', 'npu-4,npu-5', '10.0.0.15'),
            _pod('vllm-0-decode-2-0', True, 'Running', 'npu-2,npu-3', '10.0.0.18'),
            _pod('vllm-0-decode-3-0', True, 'Running', 'npu-6,npu-7', '10.0.0.19'),
            _pod('vllm-0-prefill-2-0', True, 'Running', 'npu-0,npu-1', '10.0.0.13'),
            _pod('vllm-0-prefill-3-0', True, 'Running', 'npu-4,npu-5', '10.0.0.17'),
        ]
        hpas = {
            'vllm-0-prefill-scaler': dict(cur_rep=4, des_rep=4, mn=1, mx=4,
                                          m_cur=1.9, m_tgt=1.0, cond='ScalingActive'),
            'vllm-0-decode-scaler': dict(cur_rep=4, des_rep=4, mn=1, mx=4,
                                         m_cur=1.6, m_tgt=1.0, cond='ScalingActive'),
        }
        load = dict(rps=24.2, ptps=15800.0, gtps=3800.0, waiting=0,
                    p_inst=4, d_inst=4, model='deepseek_v2_lite_chat')
        rates = {'vllm-0-prefill-0-0': 6.2, 'vllm-0-prefill-1-0': 6.1,
                 'vllm-0-prefill-2-0': 5.8, 'vllm-0-prefill-3-0': 5.6,
                 'vllm-0-decode-0-0': 6.0, 'vllm-0-decode-1-0': 5.9,
                 'vllm-0-decode-2-0': 5.7, 'vllm-0-decode-3-0': 5.5}
        lb = {
            'vllm-0-prefill-0-0': dict(running=12, waiting=0, success=2410, ptok=0, gtok=0),
            'vllm-0-prefill-1-0': dict(running=12, waiting=0, success=2380, ptok=0, gtok=0),
            'vllm-0-prefill-2-0': dict(running=11, waiting=0, success=2350, ptok=0, gtok=0),
            'vllm-0-prefill-3-0': dict(running=11, waiting=0, success=2320, ptok=0, gtok=0),
            'vllm-0-decode-0-0': dict(running=11, waiting=0, success=2350, ptok=0, gtok=0),
            'vllm-0-decode-1-0': dict(running=11, waiting=0, success=2320, ptok=0, gtok=0),
            'vllm-0-decode-2-0': dict(running=10, waiting=0, success=2290, ptok=0, gtok=0),
            'vllm-0-decode-3-0': dict(running=10, waiting=0, success=2260, ptok=0, gtok=0),
        }
        bench = (True, 800, 5000, 0, ['[  16%] 800/5000  elapsed 03:02  rps 24.5'])
        ph, el, remain = 3, 182, 118
        note = T('满载观察(负载均衡窗口) · 剩余 118s', 'Full-load observation (balance window) · 118s left')
        tl = [('14:30:12', T('运行开始', 'Run start')),
              ('14:30:33', T('启动负载: 并发128/输入4096/输出128/5000条', 'Start load: conc 128 / in 4096 / out 128 / 5000')),
              ('14:31:02', T('HPA prefill 副本 → 4', 'HPA prefill replicas → 4')),
              ('14:31:05', T('HPA decode 副本 → 4', 'HPA decode replicas → 4')),
              ('14:31:41', T('Pod 启动: vllm-0-prefill-1-0 / 2-0 / 3-0', 'Pod started: vllm-0-prefill-1-0 / 2-0 / 3-0')),
              ('14:31:44', T('Pod 启动: vllm-0-decode-1-0 / 2-0 / 3-0', 'Pod started: vllm-0-decode-1-0 / 2-0 / 3-0')),
              ('14:33:10', T('扩容完成: Pod P-0/P-1/P-2/P-3 · D-0/D-1/D-2/D-3 Ready', 'Scale-out done: Pod P-0/P-1/P-2/P-3 · D-0/D-1/D-2/D-3 Ready'))]
        npus = {0: _npu(94, 60, 64, 245, 69), 1: _npu(92, 59, 64, 242, 68),
                2: _npu(88, 55, 64, 231, 66), 3: _npu(86, 54, 64, 228, 65),
                4: _npu(91, 58, 64, 240, 68), 5: _npu(89, 57, 64, 236, 67),
                6: _npu(84, 52, 64, 222, 64), 7: _npu(82, 51, 64, 219, 63)}
    elif kind == 'cooldown':
        pods = [
            _pod('vllm-0-decode-0-0', True, 'Running', 'npu-2,npu-3', '10.0.0.12'),
            _pod('vllm-0-prefill-0-0', True, 'Running', 'npu-0,npu-1', '10.0.0.11'),
        ]
        hpas = {
            'vllm-0-prefill-scaler': dict(cur_rep=1, des_rep=1, mn=1, mx=4,
                                          m_cur=0.1, m_tgt=1.0, cond='ScalingActive'),
            'vllm-0-decode-scaler': dict(cur_rep=1, des_rep=1, mn=1, mx=4,
                                         m_cur=0.1, m_tgt=1.0, cond='ScalingActive'),
        }
        load = dict(rps=0.2, ptps=80.0, gtps=20.0, waiting=0,
                    p_inst=1, d_inst=1, model='deepseek_v2_lite_chat')
        rates = {'vllm-0-prefill-0-0': 0.1, 'vllm-0-decode-0-0': 0.1}
        lb = {
            'vllm-0-prefill-0-0': dict(running=0, waiting=0, success=2990, ptok=0, gtok=0),
            'vllm-0-decode-0-0': dict(running=0, waiting=0, success=2985, ptok=0, gtok=0),
        }
        bench = (False, 5000, 5000, 4996, ['Successful requests: 4996'])
        ph, el, remain = 4, 96, 624
        note = T('停载后等待 96s(稳定窗口≈300s, 倒计时上限 624s)', 'Waiting 96s after load (stabilization≈300s, cap 624s)')
        tl = [('14:30:12', T('运行开始', 'Run start')),
              ('14:35:22', T('停止负载发生器', 'Stop load generator')),
              ('14:35:23', T('负载均衡评估[prefill]: P-0=51%, P-1=49% → 均衡', 'Load balance[prefill]: P-0=51%, P-1=49% → balanced')),
              ('14:35:23', T('负载均衡评估[decode]: D-0=50%, D-1=50% → 均衡', 'Load balance[decode]: D-0=50%, D-1=50% → balanced')),
              ('14:35:24', T('负载已停止,等待缩容(稳定窗口 5 分钟 + 副本回落)', 'Load stopped; waiting for scale-in (5 min stabilization + replicas)')),
              ('14:36:40', T('HPA prefill 副本 → 1', 'HPA prefill replicas → 1')),
              ('14:36:44', T('HPA decode 副本 → 1', 'HPA decode replicas → 1'))]
        npus = {0: _npu(18, 8, 64, 96, 48), 1: _npu(16, 7, 64, 94, 47),
                2: _npu(12, 5, 64, 88, 46), 3: _npu(10, 4, 64, 85, 45),
                4: _npu(0, 0, 64, 72, 42), 5: _npu(0, 0, 64, 71, 42),
                6: _npu(0, 0, 64, 70, 41), 7: _npu(0, 0, 64, 70, 41)}
    elif kind == 'summary':
        pods = [
            _pod('vllm-0-decode-0-0', True, 'Running', 'npu-2,npu-3', '10.0.0.12'),
            _pod('vllm-0-prefill-0-0', True, 'Running', 'npu-0,npu-1', '10.0.0.11'),
        ]
        hpas = {
            'vllm-0-prefill-scaler': dict(cur_rep=1, des_rep=1, mn=1, mx=4,
                                          m_cur=0.0, m_tgt=1.0, cond='ScalingActive'),
            'vllm-0-decode-scaler': dict(cur_rep=1, des_rep=1, mn=1, mx=4,
                                         m_cur=0.0, m_tgt=1.0, cond='ScalingActive'),
        }
        load = dict(rps=0.0, ptps=0.0, gtps=0.0, waiting=0,
                    p_inst=1, d_inst=1, model='deepseek_v2_lite_chat')
        rates = {'vllm-0-prefill-0-0': 0.0, 'vllm-0-decode-0-0': 0.0}
        lb = {
            'vllm-0-prefill-0-0': dict(running=0, waiting=0, success=2990, ptok=0, gtok=0),
            'vllm-0-decode-0-0': dict(running=0, waiting=0, success=2985, ptok=0, gtok=0),
        }
        bench = (False, 5000, 5000, 4996, ['Successful requests: 4996'])
        ph, el, remain = 5, 8, 37
        note = T('运行完成 — 时间线已落盘', 'Run complete — timeline saved')
        tl = [('14:35:22', T('停止负载发生器', 'Stop load generator')),
              ('14:35:23', T('负载均衡评估[prefill]: P-0=51%, P-1=49% → 均衡', 'Load balance[prefill]: P-0=51%, P-1=49% → balanced')),
              ('14:35:23', T('负载均衡评估[decode]: D-0=50%, D-1=50% → 均衡', 'Load balance[decode]: D-0=50%, D-1=50% → balanced')),
              ('14:36:44', T('HPA decode 副本 → 1', 'HPA decode replicas → 1')),
              ('14:37:20', T('缩容完成: 回到 1+1 Pod', 'Scale-in done: back to 1+1 Pod')),
              ('14:38:05', T('运行结束', 'Run finished'))]
        npus = {0: _npu(0, 0, 64, 70, 41), 1: _npu(0, 0, 64, 70, 41),
                2: _npu(0, 0, 64, 69, 40), 3: _npu(0, 0, 64, 69, 40),
                4: _npu(0, 0, 64, 68, 40), 5: _npu(0, 0, 64, 68, 40),
                6: _npu(0, 0, 64, 68, 40), 7: _npu(0, 0, 64, 68, 40)}
    else:  # steady
        pods = [
            _pod('vllm-0-decode-0-0', True, 'Running', 'npu-2,npu-3', '10.0.0.12'),
            _pod('vllm-0-prefill-0-0', True, 'Running', 'npu-0,npu-1', '10.0.0.11'),
        ]
        hpas = {
            'vllm-0-prefill-scaler': dict(cur_rep=1, des_rep=1, mn=1, mx=4,
                                          m_cur=0.2, m_tgt=1.0, cond='ScalingActive'),
            'vllm-0-decode-scaler': dict(cur_rep=1, des_rep=1, mn=1, mx=4,
                                         m_cur=0.2, m_tgt=1.0, cond='ScalingActive'),
        }
        load = dict(rps=0.0, ptps=0.0, gtps=0.0, waiting=0,
                    p_inst=1, d_inst=1, model='deepseek_v2_lite_chat')
        rates = {'vllm-0-prefill-0-0': 0.0, 'vllm-0-decode-0-0': 0.0}
        lb = {
            'vllm-0-prefill-0-0': dict(running=0, waiting=0, success=0, ptok=0, gtok=0),
            'vllm-0-decode-0-0': dict(running=0, waiting=0, success=0, ptok=0, gtok=0),
        }
        bench = NO_BENCH
        ph, el, remain = 1, 6, 9
        note = T('空闲稳态 9s — 观察基线(1+1 Pod)', 'Idle baseline 9s — observing 1+1 Pod')
        tl = [('14:30:12', T('运行开始', 'Run start')),
              ('14:30:18', T('自检通过: HPA×4 Pod×4 NPU×8 Coordinator=OK', 'Self-check: HPA×4 Pod×4 NPU×8 Coordinator=OK'))]
        npus = {0: _npu(2, 2, 64, 74, 43), 1: _npu(1, 1, 64, 73, 43),
                2: _npu(2, 2, 64, 74, 43), 3: _npu(1, 1, 64, 73, 43),
                4: _npu(0, 0, 64, 70, 41), 5: _npu(0, 0, 64, 70, 41),
                6: _npu(0, 0, 64, 70, 41), 7: _npu(0, 0, 64, 70, 41)}
    return dict(hpas=hpas, pods=pods, npus=npus, load=load, lb=lb, rates=rates,
                bench=bench, timeline=tl, ts=time.time(),
                ph_idx=ph, phase=phase_name(ph), elapsed=el, remain=remain, note=note)


# ---------------- Rendering ----------------
def alias(name):
    m = re.match(r'vllm-0-(prefill|decode)-(\d+)-\d+$', name)
    if not m:
        return name
    return ('P-' if m.group(1) == 'prefill' else 'D-') + m.group(2)


def role_of(name):
    return 'prefill' if '-prefill-' in name else 'decode'


def metric_label(name):
    return {
        'vllm:num_requests_waiting': T('等待', 'Waiting'),
        'motor:generation_tokens_per_second': T('解码TPS', 'Decode TPS'),
        'motor:prompt_tokens_per_second': T('预填TPS', 'Prefill TPS'),
        'motor:request_rate': T('请求率', 'Req rate'),
    }.get(name or '', (name or '').split(':')[-1])


def phase_line(st, W):
    if st.get('awaiting'):
        left = ''                     # no status label before startup
        right = paint(time.strftime('%H:%M:%S') + ' ', fg=244)
    elif st.get('snapshot'):
        left = paint(T(' 实时状态', ' Live state'), fg=51, bold=True)
        right = paint(time.strftime('%H:%M:%S') + ' ', fg=244)
    else:
        idx = st.get('ph_idx', 0)
        parts = []
        for i in range(len(PHASES)):
            name = phase_short(i)
            if i < idx:
                mark, col = '✓', 46
            elif i == idx:
                mark, col = '●', 51
            else:
                mark, col = '○', 244
            parts.append(paint(mark, fg=col, bold=(i == idx)) + ' '
                         + paint(name, fg=col, bold=(i == idx)))
        left = paint(T(' 阶段 %d/%d  ', ' Phase %d/%d  ') % (idx + 1, len(PHASES)),
                     fg=244) + '  '.join(parts)
        remain = st.get('remain')
        if remain is None:
            right = paint(T('用时 %02d:%02d ', 'time %02d:%02d ') % (
                st.get('elapsed', 0) // 60, st.get('elapsed', 0) % 60), fg=244)
        else:
            right = paint(T('剩余 %3ds ', 'left %3ds ') % max(0, int(remain)), fg=226)
    if vwidth(left) + vwidth(right) + 1 <= W:
        return pad(left + ' ' * (W - vwidth(left) - vwidth(right)) + right, W)
    compact = paint(T(' 阶段 %d/%d  ', ' Phase %d/%d  ') % (
        st.get('ph_idx', 0) + 1, len(PHASES)), fg=244) + paint(
        phase_short(st.get('ph_idx', 0)), fg=51, bold=True)
    return pad(fit(compact, W), W)


def hpa_lines(st, W, level):
    hpas = st.get('hpas') or {}
    rows = []
    for role in ('prefill', 'decode'):
        h = hpas.get('vllm-0-%s-scaler' % role)
        if not h:
            continue
        cur, des = h.get('cur_rep'), h.get('des_rep')
        mn, mx = h.get('mn'), h.get('mx')
        mc, mt = h.get('m_cur'), h.get('m_tgt')
        arrow = ('%s→%s' % (cur, des)) if cur != des else str(cur if cur is not None else '-')
        role_s = paint(pad(role, 8), fg=(51 if role == 'prefill' else 213), bold=True)
        arrow_s = paint(pad(arrow, 7), fg=231, bold=True)
        base = ' HPA  ' + role_s + arrow_s + paint('min%s/max%s' % (mn, mx), fg=244)
        metric = '%s/%s' % (fmt(mc, '%.1f'), fmt(mt, '%.1f'))
        label = metric_label(h.get('metric'))
        label_s = paint(label + ' ', fg=244) if label else ''
        if mc is not None and mt:
            frac = mc / mt if mt else 0
            col = 46 if frac <= 1.0 else (226 if frac <= 1.5 else 196)
            barw = 8 if W >= 100 else 6
            metric_s = (label_s + paint(metric, fg=244) + ' '
                        + paint(bar(min(1.0, frac), barw), fg=col)
                        + (paint('↑', fg=226, bold=True) if frac > 1.0 else ''))
        else:
            metric_s = label_s + paint(metric, fg=244)
        line = base + '  ' + metric_s
        if level <= 1 and h.get('cond') and vwidth(line) + vwidth(h['cond']) + 3 <= W:
            line += '  ' + paint('· ' + h['cond'], fg=244)
        if vwidth(line) > W:
            line = base + '  ' + paint(metric, fg=244)
        rows.append(pad(line, W))
    return rows or [paint(T(' (未发现 HPA)', ' (no HPA found)'), fg=244)]


def pod_load(p, npus):
    ids = [int(x) for x in re.findall(r'npu-(\d+)', p.get('devices', '') or '')]
    vals = [npus[i] for i in ids if i in (npus or {})]
    if not vals:
        return None, None
    ai = sum(n.get('util', 0) for n in vals) / float(len(vals))
    hbm = sum((n.get('hu', 0) / n['ht']) if n.get('ht') else 0 for n in vals) / float(len(vals))
    return ai, hbm


def _load_col(pct):
    return 51 if pct < 80 else (226 if pct < 95 else 196)


def _hbm_col(frac):
    return 46 if frac < 0.7 else (226 if frac < 0.9 else 196)


def _bar_line(label, frac, pct, barw, inner):
    if frac is None:
        return pad(paint(' %-5s ' % label, fg=244) + paint('░' * barw, fg=240)
                   + paint('   -', fg=244), inner)
    col = _load_col(pct) if label == 'ai core' else _hbm_col(frac)
    return pad(paint(' %-5s ' % label, fg=244) + paint(bar(frac, barw), fg=col)
               + paint(' %3d%%' % int(round(pct)), fg=231, bold=True), inner)


def pod_card(p, npus, compact=False, seq=1, width=None):
    """Instance card; the border width adapts to the content (width is only a minimum)"""
    name = alias(p['name'])
    role = 'Prefill' if name.startswith('P') else 'Decode'
    ip = p.get('ip') or '-'
    phase = p.get('phase') or '?'
    ready = bool(p.get('ready'))
    missing = bool(p.get('missing'))
    if missing:
        state, col = T('未创建', 'Not created'), 240
    elif ready:
        state, col = '%s · Ready' % phase, 46
    elif phase == 'Running':
        state, col = 'Loading', 226     # container is up, engine not ready yet
    else:
        state, col = phase, (196 if phase in ('Failed', 'Error', 'CrashLoopBackOff') else 226)
    ai, hbm = pod_load(p, npus)
    title = '#%d %s · %s' % (seq, name, role)
    if compact:
        short = ('Not created' if missing else ('Ready' if ready else (T('异常', 'Error') if phase in ('Failed', 'Error', 'CrashLoopBackOff') else 'Loading')))
        l1 = ' ' + paint(clip(ip, 20), fg=231)
        r1 = paint(short, fg=col, bold=ready)

        def seg(label, frac, pct, colr, barw=4):
            lab = label + ' '
            b = bar(frac, barw) if frac is not None else '░' * barw
            return (paint(lab, fg=244) + paint(b, fg=(colr if frac is not None else 240))
                    + ' ' + paint(pct, fg=231))

        ai_pct = '%3d%%' % int(ai) if ai is not None else '   -'
        hbm_pct = '%3d%%' % int(hbm * 100) if hbm is not None else '   -'
        line2 = (' ' + seg('ai core', None if ai is None else ai / 100.0, ai_pct,
                           _load_col(ai) if ai is not None else 240)
                 + '  ' + seg('HBM', hbm, hbm_pct,
                              _hbm_col(hbm) if hbm is not None else 240))
        inner = max(vwidth(l1) + vwidth(r1) + 3, vwidth(line2), vwidth(title) + 6, 24)
        line1 = l1 + ' ' * max(1, inner - vwidth(l1) - vwidth(r1) - 1) + r1 + ' '
        lines = [line1, pad(line2, inner)]
    else:
        lines = []
        if not missing:
            lines.append(paint(' Name  ', fg=244) + paint(p['name'], fg=231, bold=True))
        lines += [
            paint(' IP    ', fg=244) + paint(ip, fg=231),
            paint(' State ', fg=244) + paint(state, fg=col, bold=ready),
        ]
        barw = 10
        ai_s = (' %-5s ' % 'ai core') + (paint(bar(ai / 100.0, barw), fg=_load_col(ai))
                                         + paint(' %3d%%' % int(round(ai)), fg=231, bold=True)
                                         if ai is not None else paint('░' * barw, fg=240) + paint('   -', fg=244))
        hbm_s = (' %-5s ' % 'HBM') + (paint(bar(hbm / 100.0, barw), fg=_hbm_col(hbm / 100.0))
                                      + paint(' %3d%%' % int(round(hbm)), fg=231, bold=True)
                                      if hbm is not None else paint('░' * barw, fg=240) + paint('   -', fg=244))
        lines += [ai_s, hbm_s]
        inner = max([vwidth(x) for x in lines] + [vwidth(title) + 6, 24])
        lines = [pad(x, inner) for x in lines]
    w = inner + 2
    if width:
        w = max(w, width)
        inner = w - 2
        lines = [pad(x, inner) for x in lines]
    return box(title, lines, w, border=238, title_fg=45)


def group_pods(pods):
    """Group by role, keeping only the P/D instances that actually exist"""
    groups = {'prefill': [], 'decode': []}
    for p in pods:
        m = re.match(r'vllm-0-(prefill|decode)-(\d+)-\d+$', p.get('name', ''))
        if m:
            groups[m.group(1)].append((int(m.group(2)), p))
    for k in groups:
        groups[k].sort(key=lambda x: x[0])
    return groups


def pod_row(p, W, npus, seq):
    name = alias(p['name'])
    ip = p.get('ip') or '-'
    phase = p.get('phase') or '?'
    ready = bool(p.get('ready'))
    missing = bool(p.get('missing'))
    if missing:
        short, col = T('未创建', 'Not created'), 240
    elif ready:
        short, col = 'Ready', 46
    elif phase == 'Running':
        short, col = 'Loading', 226     # container is up, engine not ready yet
    else:
        short = (T('异常', 'Error') if phase in ('Failed', 'Error', 'CrashLoopBackOff') else 'Loading')
        col = 196 if phase in ('Failed', 'Error', 'CrashLoopBackOff') else 226
    ai, hbm = pod_load(p, npus)
    ai_bar = bar(ai / 100.0, 3) if ai is not None else '░░░'
    hbm_bar = bar(hbm, 3) if hbm is not None else '░░░'
    ai_pct = '%3d%%' % int(ai) if ai is not None else '  -'
    hbm_pct = '%3d%%' % int(hbm * 100) if hbm is not None else '  -'
    name_s = pad('#%d %s' % (seq, name), 7)
    ip_s = pad(ip, 15)
    state_s = pad(short, 6)
    line = (paint(' ' + name_s + ' ', fg=250)
            + paint(ip_s + ' ', fg=231)
            + paint(state_s + ' ', fg=col, bold=ready)
            + paint('ai core ', fg=244) + paint(ai_bar, fg=(_load_col(ai) if ai is not None else 240))
            + paint(' ' + ai_pct + '  ', fg=231)
            + paint('HBM ', fg=244) + paint(hbm_bar, fg=(_hbm_col(hbm) if hbm is not None else 240))
            + paint(' ' + hbm_pct, fg=231))
    return pad(fit(line, W), W)


def pod_lines(st, W, level):
    pods = st.get('pods') or []
    npus = st.get('npus') or {}
    groups = group_pods(pods)
    items = [(role, idx, p) for role in ('prefill', 'decode') for idx, p in groups[role]]
    n = len(items)
    ready = sum(1 for _, _, p in items if p.get('ready'))
    pn, dn = len(groups['prefill']), len(groups['decode'])
    summary = paint(' Pod %d · Ready %d · P=%d D=%d' % (n, ready, pn, dn), fg=244)
    if not items:
        return [summary, pad(paint(T(' 无 P/D 实例', ' No P/D instances'), fg=240), W)]
    seq = {}
    for i, (_, _, p) in enumerate(items):
        seq[p['name']] = i + 1
    if level >= 5:
        return [summary] + [pod_row(p, W, npus, seq[p['name']])
                            for _, _, p in items]
    out = [summary]
    for role in ('prefill', 'decode'):
        group = groups[role]
        if not group:
            continue
        cards = [pod_card(p, npus, compact=True, seq=seq[p['name']])
                 for _, p in group]
        # size the columns from the real card width: one row if it fits, otherwise wrap
        card_w = max(vwidth(x) for c in cards for x in c)
        cols = min(len(cards), max(1, (W - 1) // (card_w + 1)))
        # when wrapping, never leave a single card alone on the last row; keep two rows even
        if 1 < cols < len(cards) and len(cards) % cols == 1:
            cols -= 1
        rows = []
        for i in range(0, len(cards), cols):
            g = cards[i:i + cols]
            while len(g) < cols:
                g.append([' ' * card_w for _ in range(len(cards[0]))])
            rows += hjoin(g, gap=1)
        out += [pad(x, W) for x in rows]
    return out


def traffic_lines(st, W, level):
    load = st.get('load') or {}
    lb = st.get('lb') or {}
    rates = st.get('rates') or {}
    pods = st.get('pods') or []
    ready = {p['name']: p['ready'] for p in pods}
    two = W >= 110
    lw = (W - 1) // 2 if two else W
    rw = W - 1 - lw if two else W
    metrics, balance, queue, load_rows = [], [], [], []

    fl = st.get('flow') or {}
    rps = fl.get('rps') or load.get('rps')
    ptps = fl.get('ptps') or load.get('ptps')
    gtps = fl.get('gtps') or load.get('gtps')
    waiting = load.get('waiting')
    if waiting is None:
        waiting = sum((v.get('waiting') or 0) for v in lb.values() if v)
    segs = [
        seg(T('请求', 'Req'), '%s rps' % fmt(rps, '%.1f')),
        seg(T('排队', 'Queue'), fmt(waiting, '%.0f')),
        seg(T('预填', 'Prefill'), (tps(ptps) + ' tok/s') if ptps else '-'),
        seg(T('解码', 'Decode'), (tps(gtps) + ' tok/s') if gtps else '-'),
    ]
    if two and lw < 70:
        metrics.append(pad(' ' + segs[0] + '   ' + segs[1], lw))
        metrics.append(pad(' ' + segs[2] + '   ' + segs[3], lw))
    else:
        metrics += [pad(' ' + x, lw) for x in flow(segs, lw)]

    for role in ('prefill', 'decode'):
        names = sorted(n for n in lb if '-%s-' % role in n)
        if len(names) < 2:
            if names:
                balance.append(rpad(paint(T(' 均衡 %-8s 单实例，不评估', ' Balance %-8s single instance, n/a') % role, fg=244), rw))
            continue
        if st.get('lb_shared'):
            balance.append(rpad(paint(T(' 均衡 %-8s 实例指标共享端口，暂不评估', ' Balance %-8s shared metrics port, n/a') % role, fg=244), rw))
            continue
        rnames = [n for n in names if ready.get(n)]
        all_names = [p.get('name') for p in pods if '-%s-' % role in p.get('name', '')]
        if len(rnames) >= 2 and len(rnames) == len(all_names):
            vd, shares = lb_verdict(rates, rnames)
            if vd is None:
                vd_s, vcol = T('当前无负载，暂不评估', 'No load now, n/a'), 244
            else:
                vcol = 46 if vd.startswith(('均衡', 'Balanced')) else (226 if ('轻度' in vd or 'Slightly' in vd) else 196)
                vd_s = vd
        elif len(all_names) > len(rnames):
            vd_s, vcol = T('失衡(%d/%d Ready)' % (len(rnames), len(all_names)),
                            'Imbalanced (%d/%d ready)' % (len(rnames), len(all_names))), 196
        else:
            vd_s, vcol = T('可用实例<2', 'Available instances <2'), 244
        def _mk_parts(with_rps):
            out = []
            for n in names:
                if not ready.get(n):
                    out.append('%s -' % alias(n))
                elif with_rps:
                    out.append('%s %s' % (alias(n), fmt(rates.get(n, 0.0), '%.1f') + 'rps'))
                else:
                    out.append('%s %s' % (alias(n), fmt(rates.get(n, 0.0), '%.1f')))
            return '  '.join(paint(x, fg=250) for x in out)

        full_lbl = paint(T(' 均衡 %-8s ', ' Balance %-8s ') % role, fg=244)
        short_lbl = paint(T(' 均衡 %s ', ' Bal %s ') % ('P' if role == 'prefill' else 'D'), fg=244)
        parts_rps, parts_plain = _mk_parts(True), _mk_parts(False)
        m = re.search(r'max/min=([0-9.]+)', vd_s or '')
        ratio = m.group(1) if m else None
        tc = dict(fg=vcol, bold=(vcol == 46))
        if ratio:
            # graded degradation keeps max/min visible at all times: wide → rps + full label;
            # medium → drop rps; narrow → short label + max/min; narrower still → m/m
            cands = [
                full_lbl + parts_rps + paint('  ' + vd_s, **tc),
                full_lbl + parts_plain + paint('  ' + vd_s, **tc),
                short_lbl + parts_plain + paint('  ' + vd_s, **tc),
                short_lbl + parts_plain + paint('  max/min=' + ratio, **tc),
                short_lbl + parts_plain + paint('  m/m=' + ratio, **tc),
                short_lbl + paint('  m/m=' + ratio, **tc),
            ]
        else:
            cands = [
                full_lbl + parts_rps + paint('  ' + vd_s, **tc),
                full_lbl + parts_plain + paint('  ' + vd_s, **tc),
                short_lbl + parts_plain + paint('  ' + vd_s, **tc),
                short_lbl + parts_plain + paint('  ' + _vshort(vd_s), **tc),
                short_lbl + paint('  ' + _vshort(vd_s), **tc),
            ]
        line = next((c for c in cands if vwidth(c) <= rw - 1), cands[-1])
        balance.append(rpad(line, rw))

    q = []
    for n in sorted(lb, key=lambda x: (0 if alias(x).startswith('P') else 1, alias(x))):
        v = lb[n]
        if v and (v.get('waiting', 0) > 0 or v.get('running', 0) > 0):
            q.append('%s %d/%d' % (alias(n), v.get('running', 0), v.get('waiting', 0)))
    if q and level <= 3:
        if st.get('lb_shared'):
            queue.append(pad(paint(T(' 队列 实例指标共享端口，暂不评估', ' Queue shared metrics port, n/a'), fg=244), lw))
        else:
            line = paint(T(' 队列 ', ' Queue '), fg=244) + paint('   '.join(q), fg=250)
            if vwidth(line) <= lw:
                queue.append(pad(line, lw))
            else:
                queue += [pad(x, lw) for x in flow([paint(T(' 队列 ', ' Queue '), fg=244)]
                                                   + [paint(x, fg=250) for x in q], lw)]

    alive, sent, total, done, tail = st.get('bench') or NO_BENCH
    external = sent is None and done is None and (load.get('waiting') or 0) > 0
    if external:
        st_s, st_col = T('外部负载', 'External load'), 226
    else:
        st_s = (T('运行中', 'Running') if alive else (T('已结束', 'Finished') if done is not None else T('未启动', 'Not started')))
        st_col = 46 if alive else (244 if done is not None else 226)
    prog = '%s/%s' % (sent if sent is not None else '-', total if total is not None else '-')
    frac = (sent / total) if (sent and total) else 0.0
    barw = 12 if lw >= 100 else 8
    line = (paint(T(' 负载 ', ' Load '), fg=244) + paint(bar(frac, barw), fg=51)
            + paint(' ' + prog, fg=231, bold=True)
            + paint(T('  完成 %s', '  done %s') % (done if done is not None else '-'), fg=244)
            + paint('  ' + st_s, fg=st_col, bold=alive))
    load_rows.append(pad(line, lw))

    if two and balance:
        left = metrics + queue + load_rows
        rows = hjoin([left, balance], gap=1)
        return [pad(x, W) for x in rows]
    return metrics + balance + queue + load_rows


def timeline_lines(st, W, level, tl_n=None):
    n = tl_n if tl_n is not None else (7 if level <= 0 else (5 if level == 1 else (3 if level == 2 else 0)))
    if n <= 0:
        return []
    items = (st.get('timeline') or [])[-n:]
    if not items:
        return [paint(T(' (暂无事件)', ' (no events yet)'), fg=244)] + [''] * max(0, n - 1)
    rows = []
    for idx, (t, m) in enumerate(items):
        col = 51 if idx == len(items) - 1 else 250
        line = ' ' + paint(t, fg=244) + '  ' + paint(clip(m, max(0, W - 12)), fg=col)
        rows.append(pad(line, W))
    rows += [''] * max(0, n - len(items))
    return rows


def summary_lines(st, W):
    hpas = st.get('hpas') or {}
    p = hpas.get(PREFILL_SCALER, {})
    d = hpas.get(DECODE_SCALER, {})
    load = st.get('load') or {}
    rates = st.get('rates') or {}
    pods = st.get('pods') or []
    ready = {x['name']: x['ready'] for x in pods}
    verdicts = []
    for role in ('prefill', 'decode'):
        names = [n for n in sorted(rates) if '-%s-' % role in n and ready.get(n)]
        if len(names) >= 2:
            vd, _ = lb_verdict(rates, names)
            if vd:
                verdicts.append('%s %s' % (role, vd))
    rows = [
        pad(paint(' HPA  prefill %s/%s · decode %s/%s' % (
            p.get('cur_rep', '-'), p.get('des_rep', '-'),
            d.get('cur_rep', '-'), d.get('des_rep', '-')), fg=231), W),
        pad(paint(T(' 请求 %s rps · 排队 %s · 实例 P%s/D%s',
                    ' Req %s rps · queue %s · instances P%s/D%s') % (
            fmt(load.get('rps'), '%.1f'), fmt(load.get('waiting'), '%.0f'),
            load.get('p_inst', '-'), load.get('d_inst', '-')), fg=244), W),
    ]
    if verdicts:
        rows.append(pad(paint(T(' 均衡 ', ' Balance ') + ' · '.join(verdicts), fg=46), W))
    return rows


def build_content(st, W, level, tl_n=None):
    inner = W - 2
    rows = [phase_line(st, inner)]
    note = st.get('note') or ''
    if note:
        rows.append(pad(paint(' ' + clip(note, max(0, inner - 1)), fg=244), inner))
    if st.get('ph_idx') == 5:
        rows.append(pad(paint(' ' + clip(T(
            '结论 扩容 1→4 · Pod 4+4；停载回落 1+1，服务不中断',
            'Result: scaled 1→4, Pod 4+4; after load stops it returns to 1+1 with no downtime'),
            max(0, inner - 1)), fg=46, bold=True), inner))
    if st.get('awaiting'):
        btn = paint(T(' ▶ 启动扩缩容 ', ' ▶ Start Scaling '), rev=True, bold=True) + paint(
            T('  按Enter', '  press Enter'), fg=244)
        rows.append(pad(btn, inner))
    if level >= 6:
        return rows + pod_lines(st, inner, level) + summary_lines(st, inner)
    gap = [''] if level <= 3 else []
    rows += gap
    rows += pod_lines(st, inner, level)
    rows += gap
    rows.append(section_rule(T('流量', 'Traffic'), inner))
    rows += traffic_lines(st, inner, level)
    tl = timeline_lines(st, inner, level, tl_n)
    if tl:
        rows += gap
        rows.append(section_rule(T('事件流', 'Events'), inner))
        rows += tl
    return rows


def status_line(st, W):
    load = st.get('load') or {}
    model = model_label(load.get('model'))
    p, d = load.get('p_inst'), load.get('d_inst')
    inst = 'P%s/D%s' % (p if p is not None else '-', d if d is not None else '-')
    if W >= 100:
        left = T(' %s  ·  model %s  ·  实例 %s  ·  ', ' %s  ·  model %s  ·  instances %s  ·  ') % (time.strftime('%Y-%m-%d %H:%M:%S'), model, inst)
    else:
        left = ' %s  %s  %s  ' % (time.strftime('%H:%M:%S'), model, inst)
    hint = (T('q 返回', 'q back') if EMBEDDED else T('Ctrl-C 退出', 'Ctrl-C quit'))   # Enter hint now lives on the button
    if vwidth(left) + vwidth(hint) > W:
        left = clip(left, max(0, W - vwidth(hint) - 2)).rstrip() + ' '
    return pad(paint(left, fg=244) + paint(hint, fg=51), W)


def _tl_base(level):
    return 7 if level <= 0 else (5 if level == 1 else (3 if level == 2 else 0))


def _tl_cap(H):
    return 6 if H < 45 else 8


def render_frame(st, W, H):
    """Return a frame of exactly H lines, each exactly W cells wide (no left centering pad)"""
    cap = _tl_cap(H)
    target = max(9, H - 3)       # leave room above and below; the status bar sits at the bottom
    chosen = None
    for level in range(0, 10):
        base = _tl_base(level)
        tl_n = min(cap, base) if base > 0 else 0
        content = build_content(st, W, level, tl_n)
        lines = box(T('动态扩缩容', 'Dynamic Scaling'), content, W)
        if len(lines) + 1 <= target:
            chosen = (content, level, lines)
            break
    if chosen is None:
        content = build_content(st, W, 9, 0)
        lines = box(T('动态扩缩容', 'Dynamic Scaling'), content, W)
        chosen = (content, 9, lines)
    content, level, lines = chosen
    available = max(0, H - 1)
    if len(lines) > available:
        lines = lines[:available]
    extra = available - len(lines)
    top = extra // 2
    bottom = extra - top
    lines = [pad(x, W) for x in lines]
    return [' ' * W] * top + lines + [' ' * W] * bottom + [status_line(st, W)]


def draw(st):
    W, H, left = term_size()
    lines = render_frame(st, W, H)
    if left:
        lines = [' ' * left + x for x in lines]
    body = '\n'.join(x + '\033[K' for x in lines)
    sys.stdout.write('\033[H' + body + '\033[J')
    sys.stdout.flush()


# ---------------- Keyboard ----------------
def read_key(fd, timeout):
    """Unbuffered read: use os.read directly so stream buffering cannot merge ESC [ B into Esc"""
    if fd is None:
        return None
    try:
        r, _, _ = select.select([fd], [], [], timeout)
        if not r:
            return None
        b = os.read(fd, 1)
        if not b:
            return None
        if b == b'\x1b':
            r2, _, _ = select.select([fd], [], [], 0.02)
            if not r2:
                return 'esc'
            if os.read(fd, 1) == b'[':
                r3, _, _ = select.select([fd], [], [], 0.02)
                if r3:
                    return {b'A': 'up', b'B': 'down', b'C': 'right', b'D': 'left'}.get(os.read(fd, 1))
            return None
        ch = b.decode('utf-8', 'ignore')
        if ch in ('\r', '\n'):
            return 'enter'
        if ch in (' ', 's', 'S'):
            return 'start'
        if ch in ('q', 'Q'):
            return 'quit'
        return None
    except Exception:
        return None


def wait_tick(seconds, fd):
    end = time.time() + seconds
    while time.time() < end:
        if fd is not None:
            k = read_key(fd, min(0.2, max(0.0, end - time.time())))
            if k in ('q', 'esc'):
                return 'quit'
        else:
            time.sleep(min(0.2, max(0.0, end - time.time())))
    return None


def wait_start(fd):
    """Wait in the ready state after entering the UI; start only on Enter/Space"""
    while True:
        st = collect_state(NO_BENCH, push=False)
        st.update(awaiting=True, ph_idx=0, phase=phase_name(0), elapsed=0, remain=None,
                  note='')
        draw(st)
        end = time.time() + TICK
        while time.time() < end:
            k = read_key(fd, min(0.2, max(0.0, end - time.time())))
            if k in ('enter', 'start'):
                return 'start'
            if k in ('quit', 'esc'):
                return 'quit'


# ---------------- Phase engine ----------------
def stop_bench(proc):
    """Stop the load: kill the local exec session first, then leftover processes in the container
    (the bracketed pattern keeps pkill from matching its own command line)"""
    try:
        if proc and proc.poll() is None:
            proc.kill()
    except Exception:
        pass
    try:
        subprocess.run(['kubectl', 'exec', '-n', NS, PREFILL_POD, '--',
                        'pkill', '-9', '-f', 'vllm [b]ench serve'],
                       capture_output=True, timeout=8)
    except Exception:
        pass


def phase_loop(idx, duration, note_fn, fd, bench_fn=None, on_state=None,
               stop_when=None, start=None):
    t0 = time.time()
    while True:
        el = time.time() - t0
        if el >= duration:
            return 'timeout'
        bench = bench_fn() if bench_fn else NO_BENCH
        st = collect_state(bench, push=True)
        st.update(ph_idx=idx, phase=phase_name(idx), elapsed=time.time() - (start or t0),
                  remain=duration - el, note=note_fn(el, st))
        draw(st)
        if on_state:
            on_state(st)
        if stop_when and stop_when(st):
            return 'done'
        if wait_tick(TICK, fd) == 'quit':
            return 'quit'


def live_snapshot():
    st = collect_state(NO_BENCH, push=False)
    st.update(ph_idx=1, phase=phase_name(1), elapsed=6, remain=9, snapshot=True,
              note=T('实时状态', 'Live state'),
              timeline=read_report_timeline())
    return st


def run_check():
    sizes = [(60, 24), (80, 30), (118, 40), (160, 50), (118, 24), (80, 20)]
    kinds = ['steady', 'scaling', 'scaled', 'cooldown', 'summary']
    cases = [(k, False) for k in kinds] + [('await', True)]
    bad = 0
    for kind, awaiting in cases:
        label = 'await' if awaiting else kind
        for W, H in sizes:
            st = fixture_state('steady' if awaiting else kind)
            if awaiting:
                st.update(awaiting=True, ph_idx=0, phase=phase_name(0), elapsed=0,
                          remain=None,
                          note='')
            lines = render_frame(st, W, H)
            issues = []
            if len(lines) != H:
                issues.append('行数 %d != %d' % (len(lines), H))
            for i, ln in enumerate(lines):
                if vwidth(ln) != W:
                    issues.append('第 %d 行宽 %d != %d' % (i + 1, vwidth(ln), W))
                    break
                if '\n' in ln:
                    issues.append('第 %d 行含换行' % (i + 1))
                    break
            if issues:
                bad += 1
                print('FAIL %-8s %3dx%-3d  %s' % (label, W, H, '; '.join(issues)))
            else:
                print('OK   %-8s %3dx%-3d  lines=%d' % (label, W, H, len(lines)))
    print('检查完成: %d 组, 失败 %d 组' % (len(cases) * len(sizes), bad))
    return 0 if bad == 0 else 1


def main():
    global COLOR_ON, OVERRIDE_W, OVERRIDE_H, EMBEDDED, LANG
    ap = argparse.ArgumentParser()
    ap.add_argument('--snapshot', action='store_true', help='仅渲染一帧后退出')
    ap.add_argument('--lang', choices=['en', 'zh'], default='en')
    ap.add_argument('--smoke', action='store_true', help='实时采集 2 帧')
    ap.add_argument('--check', action='store_true', help='多尺寸/多阶段渲染自检')
    ap.add_argument('--embedded', action='store_true', help='由 main.py 同屏嵌入调用')
    ap.add_argument('--fixture', choices=['steady', 'scaling', 'scaled', 'cooldown', 'summary'],
                    default=None, help='使用固定样例(配合 --snapshot/--check)')
    ap.add_argument('--live', action='store_true', help='--snapshot 时实时采样')
    ap.add_argument('--awaiting', action='store_true', help='--snapshot 渲染就绪/启动开关画面')
    ap.add_argument('--no-color', action='store_true')
    ap.add_argument('--width', type=int, default=0)
    ap.add_argument('--height', type=int, default=0)
    a = ap.parse_args()

    COLOR_ON = (not a.no_color) and os.environ.get('NO_COLOR') is None
    OVERRIDE_W, OVERRIDE_H = a.width, a.height
    LANG = a.lang
    EMBEDDED = a.embedded

    if a.check:
        return run_check()

    if a.snapshot:
        if a.live:
            st = live_snapshot()
        else:
            st = fixture_state(a.fixture or 'steady')
        if a.awaiting:
            st.update(awaiting=True, ph_idx=0, phase=phase_name(0), elapsed=0, remain=None,
                      note='')
        W, H, left = term_size()
        lines = render_frame(st, W, H)
        if left:
            lines = [' ' * left + x for x in lines]
        sys.stdout.write('\n'.join(lines) + '\n')
        return 0

    if a.smoke:
        W, H, left = term_size()
        for i in range(2):
            st = collect_state(NO_BENCH, push=False)
            st.update(ph_idx=0, phase=phase_name(0), elapsed=2 + i * 2, remain=4 - i * 2,
                      note=T('实时采集', 'Live sampling'))
            lines = render_frame(st, W, H)
            if left:
                lines = [' ' * left + x for x in lines]
            sys.stdout.write(('\n' if i else '') + '\n'.join(lines) + '\n')
            sys.stdout.flush()
            time.sleep(1)
        return 0

    if a.fixture:
        print('--fixture 仅用于 --snapshot / --check', file=sys.stderr)
        return 2

    # ---- Interactive run ----
    if not sys.stdin.isatty():
        print('需要交互终端；可用 --snapshot 预览界面。', file=sys.stderr)
        return 1

    fd = sys.stdin.fileno()
    old = None
    if not EMBEDDED:
        if termios is None:
            print('当前平台不支持交互终端；可用 --snapshot 预览界面。', file=sys.stderr)
            return 1
        old = termios.tcgetattr(fd)
        tty.setcbreak(fd)
        sys.stdout.write('\033[?1049h\033[?25l\033[2J')
        sys.stdout.flush()

    start = time.time()
    bench_proc = None
    tracker = dict(prev_rep={}, prev_pods=None, pending_start=set(),
                   last_new_ts=0.0, announced=set())
    scaled = dict(prefill=False, decode=False, reg=False)

    def _start_key(n):
        a = alias(n)
        m = re.match(r'([PD])-(\d+)', a)
        if not m:
            return (2, 0, a)
        return (0 if m.group(1) == 'P' else 1, int(m.group(2)), a)

    def _flush_started():
        if tracker['pending_start']:
            for n in sorted(tracker['pending_start'], key=_start_key):
                if n in tracker['announced']:
                    continue
                tracker['announced'].add(n)
                ev(T('Pod 启动: %s', 'Pod started: %s') % n)
            tracker['pending_start'] = set()
            tracker['last_new_ts'] = 0.0

    def track(st):
        for key, nm in ((PREFILL_SCALER, 'prefill'), (DECODE_SCALER, 'decode')):
            cur = (st.get('hpas') or {}).get(key, {}).get('cur_rep')
            if tracker['prev_rep'].get(key) != cur and cur is not None:
                ev(T('HPA %s 副本 → %s', 'HPA %s replicas → %s') % (nm, cur))
                tracker['prev_rep'][key] = cur
        pods = st.get('pods') or []
        if not pods:
            return  # a momentarily empty scrape: skip it so Pods are not falsely reported as gone
        names = {p['name'] for p in pods}
        prev = tracker['prev_pods']
        if prev != names:
            # only Pods not yet announced count as newly started, so a same-name rebuild is not repeated
            new = (names - (prev or set())) - tracker['announced']
            if new:
                tracker['pending_start'] |= new
                tracker['last_new_ts'] = time.time()
            for n in (prev or set()) - names:
                if n in tracker['announced']:
                    tracker['announced'].discard(n)
                    ev(T('Pod 退出: %s', 'Pod exited: %s') % n)
            tracker['prev_pods'] = names
        # emit Pod started in TUI card order (P-0..P-3, D-0..D-3):
        # buffer 2s with no new Pod, then flush sorted; merges starts across polls,
        # and never repeats a same-name rebuild
        if tracker['pending_start'] and tracker['last_new_ts'] \
                and time.time() - tracker['last_new_ts'] >= 2.0:
            _flush_started()

    try:
        threading.Thread(target=npu_loop, args=(NPU_STOP,), daemon=True).start()
        if wait_start(fd) == 'quit':
            return 0
        start = time.time()
        ev(T('运行开始', 'Run start'))
        cache = reset_prefix_cache()
        if cache:
            ev(T('清理 cache: %s', 'Reset cache: %s') % ', '.join(cache))

        # ---- Phase 0: environment self-check ----
        def note_env(el, st):
            load = st.get('load') or {}
            return T('环境自检 · HPA×%d Pod×%d NPU×%d Coordinator=%s', 'Env check · HPA×%d Pod×%d NPU×%d Coordinator=%s') % (
                len(st.get('hpas') or {}), len(st.get('pods') or []),
                len(st.get('npus') or {}),
                'OK' if load.get('p_inst') is not None else T('不可达', 'unreachable'))
        phase_loop(0, 6, note_env, fd, start=start)
        ev(T('自检完成', 'Self-check done'))

        # ---- Phase 1: steady baseline ----
        def note_steady(el, st):
            return T('空闲稳态 %.0fs — 观察基线(1+1 Pod)', 'Idle baseline %.0fs — observing 1+1 Pod') % max(0, 15 - el)
        phase_loop(1, 15, note_steady, fd, start=start)
        if a.smoke:
            return 0
        st0 = collect_state(NO_BENCH, push=False)
        tracker['prev_rep'] = {k: h.get('cur_rep') for k, h in (st0.get('hpas') or {}).items()}
        tracker['prev_pods'] = {p['name'] for p in (st0.get('pods') or [])}

        # ---- Phase 2: load injection · wait for scale-out ----
        ev(T('启动负载: 容器内 vllm bench serve(自定义数据集/5000条)', 'Start load: vllm bench serve (custom dataset / 5000 reqs)'))
        bench_ok = True
        try:
            blog = open(BENCH_LOG, 'w')
            if os.path.exists(LOAD_DATASET_LOCAL):
                dataset_args = '--dataset-name custom --dataset-path %s --random-output-len 128 ' % LOAD_DATASET_POD
            else:
                dataset_args = '--dataset-name random --random-input-len 4096 --random-output-len 128 '
            bench_cmd = ['kubectl', 'exec', '-n', NS, PREFILL_POD, '--', 'bash', '-c',
                         'HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 vllm bench serve --backend vllm --model %s '
                         '--tokenizer %s %s--num-prompts 5000 --max-concurrency 128 '
                         '--host %s --port %d' % (
                             MODEL_ID, TOK_PATH, dataset_args, COORD_HOST, COORD_PORT)]
            bench_proc = subprocess.Popen(bench_cmd, stdout=blog, stderr=subprocess.STDOUT)
        except Exception as e:
            bench_ok = False
            ev(T('负载启动失败: %s', 'Load start failed: %s') % e)

        def note_scale(el, st):
            ready = sum(1 for p in (st.get('pods') or []) if p.get('ready'))
            return T('已注入负载 %.0fs — 等待 HPA 扩容 + 实例就绪(%d/8 Ready)', 'Load injected %.0fs — waiting for scale-out and readiness (%d/8 Ready)') % (el, ready)

        def on_scale(st):
            track(st)
            for key, nm in ((PREFILL_SCALER, 'prefill'), (DECODE_SCALER, 'decode')):
                if (st.get('hpas') or {}).get(key, {}).get('cur_rep') >= 2:
                    scaled[nm] = True
            load = st.get('load') or {}
            if load.get('p_inst') >= 2 and load.get('d_inst') >= 2:
                scaled['reg'] = True

        def done_scale(st):
            if bench_finished(st.get('bench')):
                ev(T('负载已跑完，结束扩容观察', 'Load finished; end scale-out observation'))
                _flush_started()
                return True
            ready = sum(1 for p in (st.get('pods') or []) if p.get('ready'))
            if scaled['prefill'] and scaled['decode'] and scaled['reg'] and ready == 8:
                _flush_started()
                return True
            # fallback: prefill has scaled and >=5 instances are Ready, so stop waiting on decode too
            if scaled['prefill'] and ready >= 5:
                _flush_started()
                return True
            return False

        if bench_ok:
            phase_loop(2, 900, note_scale, fd,
                       bench_fn=lambda: bench_info(bench_proc),
                       on_state=on_scale, stop_when=done_scale, start=start)
        else:
            time.sleep(2)

        # ---- Phase 3: full-load observation (wait for the load to finish on its own) ----
        def note_full(el, st):
            b = st.get('bench') or NO_BENCH
            alive, sent, total, done, tail = b
            if total:
                sent = sent or 0
                return T('满载观察 · 负载 %d/%d (%d%%)', 'Full load · %d/%d (%d%%)') % (
                    sent, total, sent * 100 // total)
            return T('满载观察 · 等待负载跑完', 'Full load · waiting for load to finish')

        phase_loop(3, 7200, note_full, fd,
                   bench_fn=lambda: bench_info(bench_proc),
                   stop_when=lambda st: bench_finished(st.get('bench')), start=start)

        _b = bench_info(bench_proc)
        if bench_finished(_b):
            time.sleep(2)
            bench_info(bench_proc)
            ev(T('负载已跑完', 'Load finished'))
        else:
            ev(T('负载观察超时，停止负载', 'Load observation timed out; stopping load'))
        stop_bench(bench_proc)
        try:
            blog.close()
        except Exception:
            pass
        st_end = collect_state(NO_BENCH, push=False)
        rates = st_end.get('rates') or {}
        ready_end = {p['name']: p['ready'] for p in (st_end.get('pods') or [])}
        for role in ('prefill', 'decode'):
            names = sorted(n for n in (st_end.get('lb') or {})
                           if '-%s-' % role in n and ready_end.get(n))
            if len(names) >= 2:
                vd, sh = lb_verdict(rates, names)
                seg_ = ', '.join('%s=%.0f%%' % (alias(n), s * 100) for n, s in zip(names, sh)) if sh else ''
                ev(T('负载均衡评估[%s]: %s', 'Load balance[%s]: %s') % (role, ('%s → %s' % (seg_, vd)) if vd else T('窗口内无负载', 'no load in window')))

        # ---- Phase 4: stop load · wait for scale-in ----
        ev(T('负载已跑完,等待缩容(稳定窗口 5 分钟 + 副本回落)', 'Load finished; waiting for scale-in (5 min stabilization + replicas)'))

        def note_cooldown(el, st):
            return T('负载跑完后等待 %.0fs(稳定窗口≈300s, 倒计时上限 %.0fs)', 'Waiting %.0fs after load (stabilization≈300s, cap %.0fs)') % (el, max(0, 720 - el))

        def done_cooldown(st):
            h = st.get('hpas') or {}
            return (h.get(PREFILL_SCALER, {}).get('cur_rep') == 1 and
                    h.get(DECODE_SCALER, {}).get('cur_rep') == 1 and
                    len(st.get('pods') or []) == 2)

        phase_loop(4, 720, note_cooldown, fd,
                   bench_fn=lambda: bench_info(None),
                   on_state=track, stop_when=done_cooldown, start=start)

        # ---- Phase 5: summary ----
        def note_summary(el, st):
            return T('运行完成 — ', 'Run complete — ') + (T('按 q 返回主界面', 'press q to return') if EMBEDDED else T('45s 后自动退出', 'auto exit in 45s'))
        phase_loop(5, 45, note_summary, fd,
                   bench_fn=lambda: bench_info(None), start=start)
        ev(T('运行结束', 'Run finished'))
    except KeyboardInterrupt:
        ev(T('用户中断(Ctrl-C)', 'Interrupted by user (Ctrl-C)'))
    finally:
        NPU_STOP.set()
        stop_bench(bench_proc)
        if not EMBEDDED:
            if termios is not None and old is not None:
                termios.tcsetattr(fd, termios.TCSADRAIN, old)
            sys.stdout.write('\033[?25h\033[?1049l')
            sys.stdout.flush()
            print('运行已退出，事件时间线保存在 %s' % REPORT)
    return 0


if __name__ == '__main__':
    sys.exit(main())
