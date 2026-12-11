#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MindIE-Motor autoscaling (TUI)
Phases: environment self-check → steady baseline → load injection · scale-out
        → full-load observation → stop load · scale-in → summary
Load generator: runs `vllm bench serve` inside the container (HF_HUB_OFFLINE + local tokenizer)

Usage:
  python3 autoscale.py                 Standalone run (Ctrl-C to exit)
  python3 autoscale.py --embedded      Embedded in the same screen by main.py (q/Esc returns)
  python3 autoscale.py --snapshot [--fixture scaling] [--width 118] [--height 40] [--no-color]
  python3 autoscale.py --check         Render self-check over sizes/phases; no cluster access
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
# Environment settings.
# Every value below is a placeholder taken from the lab where this tool was
# written; change them to match your own cluster before running. The addresses
# in 192.0.2.0/24 are RFC 5737 documentation addresses on purpose, so they can
# never point at somebody else's machine.
# ---------------------------------------------------------------------------
NS = 'mindie-motor'                    # TODO(env): namespace that holds the inference service
PREFILL_POD = 'vllm-0-prefill-0-0'     # TODO(env): one prefill pod used to run the benchmark
TOK_PATH = '/mnt/sp4-home/weights/DeepSeek-V2-Lite-Chat'  # TODO(env): tokenizer path in the pod; use your real weights path
COORD_HOST = '192.0.2.10'              # TODO(env): node IP exposing the Coordinator (RFC 5737 placeholder)
COORD_PORT = 31015                     # TODO(env): NodePort of the Coordinator (forwards to infer :1025)
BENCH_LOG = '/root/autoscale_bench.log'          # TODO(env): writable path for the benchmark log
REPORT = '/root/autoscale_report.log'  # TODO(env): writable path for the run report
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOAD_DATASET_LOCAL = os.path.join(BASE_DIR, 'load_dataset.jsonl')
LOAD_DATASET_POD = '/mnt/sp4-home/aidc-3.4.0/load_dataset.jsonl'  # TODO(env): dataset path in the pod; match the local file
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
LB_PORT = 10000          # engine (vllm serve) metrics port, bound to the Pod IP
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
    return MODEL_FULL if model_id == 'deepseek_v2_lite_chat' else (model_id or '-')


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
    up = bool(ip) and bool(curl('http://%s:10000/metrics' % ip, 2))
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
    txt = curl('http://127.0.0.1:31017/metrics', 5)  # TODO(env): assume a local port-forward to the metrics endpoint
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
        j = json.loads(curl('http://127.0.0.1:31015/v1/models', 5))  # TODO(env): assume a local port-forward to the Coordinator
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
                    'http://%s:10000/reset_prefix_cache'
                    '?reset_external=true&reset_running_requests=true' % ip,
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


