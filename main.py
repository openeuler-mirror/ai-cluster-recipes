#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
openEuler · AI Infra inference cluster console (main TUI screen)
Layout: big logo → environment check → node info → feature selection → status bar
- Environment check: six items, each explaining what is checked and its current value
- Node info: per-card AI/HBM/temperature/power/resident instance, host resources at the bottom
- Feature selection: expanded feature descriptions plus current load, KV pool and operation hints
Window fit: width fills up to 240 cols; short height compresses in stages, spare height centers.
Usage: python3 main.py           interactive run (↑↓ select, Enter open, q quit)
"""
import argparse
import datetime
import json
import os
import re
import select
import subprocess
import sys
import termios
import threading
import time
import tty
import unicodedata
from urllib import request as ureq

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
    'coordinator_host',
    'coordinator_port',
    'observability_url',
    'engine_metrics_port',
    'model_id',
    'data_mount',
    'cann_root',
    'motor_image_key',
    'deploy_dir',
    'deploy_log',
)
_CFG = _cfg_load()
_CFG_MISSING = [k for k in _CFG_REQUIRED if k not in _CFG]
if _CFG_MISSING:
    raise SystemExit('config.toml: missing keys: %s' % ', '.join(_CFG_MISSING))

BASE_DIR = _HERE
NS = _CFG['namespace']
PREFILL_POD = _CFG['prefill_pod']
COORD = 'http://%s:%d' % (_CFG['coordinator_host'], _CFG['coordinator_port'])
OBS = _CFG['observability_url']
COORD_PORT = _CFG['coordinator_port']
ENGINE_METRICS_PORT = _CFG['engine_metrics_port']
MODEL_ID = _CFG['model_id']
DATA_MOUNT = _CFG['data_mount']
CANN_ROOT = _CFG['cann_root']
MOTOR_IMAGE_KEY = _CFG['motor_image_key']
_NODE_IP = None


def baremetal_ip():
    """Bare-metal IP: prefer the host's global NIC, fall back to the COORD host name"""
    global _NODE_IP
    if _NODE_IP is None:
        try:
            out = subprocess.run(['hostname', '-I'], capture_output=True,
                                 text=True, timeout=3).stdout.split()
            cand = [ip for ip in out if '.' in ip and not ip.startswith(
                ('127.', '192.168.', '172.17.', '10.244.'))]
            _NODE_IP = cand[0] if cand else (out[0] if out else '')
        except Exception:
            _NODE_IP = ''
        if not _NODE_IP:
            _NODE_IP = COORD.split('://', 1)[1].split(':', 1)[0]
    return _NODE_IP
REFRESH = 1.0
APP_VERSION = '1.0'
MODEL_FULL = 'DeepSeek-V4.1-Flash-1017'
LANG = 'en'          # default English; toggled with L on the main screen, not persisted
_NO_PROXY = ureq.build_opener(ureq.ProxyHandler({}))  # Pod IP probes bypass HTTP_PROXY


def T(zh, en):
    return en if LANG == 'en' else zh


def model_label(model_id):
    return MODEL_FULL if model_id == MODEL_ID else (model_id or '-')

FEATURES = [
    dict(name='动态扩缩容/负载均衡',
         name_en='Dynamic Scaling / Load Balancing',
         desc='负载上升自动扩缩容 · 观察请求均衡',
         desc_en='Auto scale P/D under load · watch request balance',
         script='autoscale.py', ready=True, embedded=True),
    dict(name='亲和性调度',
         name_en='Affinity Scheduling',
         desc='相同前缀请求复用 KV，落在同一实例',
         desc_en='Same-prefix requests reuse KV on the same instance',
         script='kv_affinity.py', ready=True, embedded=True),
    dict(name='内存池化',
         name_en='Memory Pooling',
         desc='KV 下沉到 Mooncake 池，跨请求跨实例复用',
         desc_en='KV offloaded to Mooncake pool, reused across requests',
         script='mooncake_pool.py', ready=True, embedded=True),
    dict(name='benchmark测试',
         name_en='Benchmark Test',
         desc='输入长度 × 并发组合 · 输出 TTFT/TPOT/端到端',
         desc_en='Input length × concurrency · TTFT/TPOT/E2E',
         script='benchmark.py', ready=True, embedded=True),
]

FEATURE_DETAILS = [
    [
        '负载上升时 Motor 自动扩缩容 P/D 副本。',
        '观察 HPA 副本变化与 P/D 请求分配是否均衡。',
        '负载结束后 HPA 自动缩容回 1+1，服务不中断。',
    ],
    [
        '相同前缀的请求复用已有 KV，被调度到持有该前缀的实例。',
        '监控：coordinator 调度日志的 policy / matched / committed。',
        '效果：会话1持续命中持有实例，会话2分流到空闲实例。',
    ],
    [
        '池化测试：预热 1 轮建池，再并发发送请求观察 KV 复用。',
        '监控：prefix cache hit rate、external prefix cache hit rate、TTFT。',
        '界面：开始测试按钮、请求明细与事件流。',
    ],
    [
        '选择输入长度和并发数，按笛卡尔积逐组执行 benchmark。',
        '输出长度固定 128，每组 10 条请求。',
        '结果表：TTFT、TPOT、端到端时间。',
    ],
]

FEATURE_DETAILS_EN = [
    [
        'Motor auto-scales P/D replicas when load rises.',
        'Watch HPA replica changes and whether P/D requests stay balanced.',
        'After the load ends, HPA scales back to 1+1 without interrupting service.',
    ],
    [
        'Requests with the same prefix reuse existing KV and land on the instance holding it.',
        'Monitor: coordinator scheduling log fields policy / matched / committed.',
        'Effect: session 1 keeps hitting its instance; session 2 spreads to an idle one.',
    ],
    [
        'Pooling test: one warmup round builds the pool, then concurrent requests reuse KV.',
        'Monitor: prefix cache hit rate, external prefix cache hit rate, TTFT.',
        'UI: start button, request details and event stream.',
    ],
    [
        'Pick input lengths and concurrency; run the Cartesian product group by group.',
        'Output length is fixed at 128 with 10 requests per group.',
        'Result table: TTFT, TPOT and end-to-end time.',
    ],
]


def feature_name(f):
    return T(f['name'], f.get('name_en', f['name']))


def feature_desc(f):
    return T(f['desc'], f.get('desc_en', f['desc']))


def feature_detail(i):
    return FEATURE_DETAILS_EN[i] if LANG == 'en' else FEATURE_DETAILS[i]


DEPLOY_DIR = _CFG['deploy_dir']          # dir holding deploy.py (Motor deployment)
DEPLOY_CONFIG_DIR = _CFG.get('deploy_config_dir') or (DEPLOY_DIR + '/deepseek_config')  # Motor configuration path (--config_dir)
DEPLOY_LOG = _CFG['deploy_log']
SERVICE = dict(proc=None, logfile=None, starting=False, error=None,
               started_at=0.0, deploy_done=False)

# ---------------- Colors and width ----------------
COLOR_ON = True
WIDTH = 118
HEIGHT = 40
MAX_W = 160
OVERRIDE_W = 0
OVERRIDE_H = 0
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
        w = max(60, OVERRIDE_W)
        pad = 0
    else:
        w = max(60, min(MAX_W, cols - 1))
        pad = max(0, (cols - 1 - w) // 2)
    h = OVERRIDE_H or rows
    return w, max(9, h), pad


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


def sz(gb):
    return '%.1fT' % (gb / 1000.0) if gb >= 1000 else '%.0fG' % gb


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


# ---------------- Big logo ----------------
GLYPHS = {
    'O': [" ██████╗ ", "██╔═══██╗", "██║   ██║", "██║   ██║", "╚██████╔╝", " ╚═════╝ "],
    'P': ["██████╗ ", "██╔══██╗", "██████╔╝", "██╔═══╝ ", "██║     ", "╚═╝     "],
    'E': ["███████╗", "██╔════╝", "█████╗  ", "██╔══╝  ", "███████╗", "╚══════╝"],
    'N': ["███╗   ██╗", "████╗  ██║", "██╔██╗ ██║", "██║╚██╗██║", "██║ ╚████║", "╚═╝  ╚═══╝"],
    'U': ["██╗   ██╗", "██║   ██║", "██║   ██║", "██║   ██║", "╚██████╔╝", " ╚═════╝ "],
    'L': ["██╗     ", "██║     ", "██║     ", "██║     ", "███████╗", "╚══════╝"],
    'R': ["██████╗ ", "██╔══██╗", "██████╔╝", "██╔══██╗", "██║  ██║", "╚═╝  ╚═╝"],
}
LOGO_PALETTE = [46, 47, 51, 45, 39, 33]

NAME_W = max(vwidth(f['name']) for f in FEATURES) + 2
DESC_W = max(vwidth(f['desc']) for f in FEATURES)
EXPLAIN = '检查内容：组件版本与实例状态'


def big_text(s, gap=2):
    gl = [GLYPHS[ch] for ch in s]
    return [(' ' * gap).join(g[r] for g in gl) for r in range(6)]


# Half-height (3-row) small art text, standard 3x3 glyphs, for the AI INFRA subtitle
SMALL_GLYPHS = {
    'A': ["█▀█", "█▀█", "▀ ▀"],
    'I': ["▀█▀", " █ ", "▀▀▀"],
    'F': ["█▀▀", "█▀ ", "▀  "],
    'N': ["█▄ █", "█ ▀█", "▀  ▀"],
    'R': ["█▀▄", "█▀▄", "▀ ▀"],
    'v': ["█   █", "▐▌ ▐▌", "  █  "],
    '1': ["▄█ ", " █ ", "▀▀▀"],
    '.': ["   ", "   ", " ▄ "],
    '0': ["█▀█", "█ █", "▀▀▀"],
}


def small_text(s, gap=1):
    gl = [SMALL_GLYPHS[ch] for ch in s]
    return [(' ' * gap).join(g[r] for g in gl) for r in range(3)]


def sub_banner(W):
    """Half-height AI INFRA art text (3 rows) + matching 3-row version, OPENEULER gradient"""
    left = small_text('AI')
    right = small_text('INFRA')
    art = [left[r] + ' ' * 3 + right[r] for r in range(3)]
    ver = small_text(APP_VERSION)
    gap = 3
    total = vwidth(art[0]) + gap + vwidth(ver[0])
    pad = max(0, (W - total) // 2)
    rows = []
    for r in range(3):
        line = (' ' * pad + paint(art[r], fg=LOGO_PALETTE[r], bold=True)
                + ' ' * gap + paint(ver[r], fg=LOGO_PALETTE[r], bold=True))
        rows.append(line + ' ' * max(0, W - vwidth(line)))
    return rows




# ---------------- Data collection ----------------
STATE = dict(npus={}, pods=[], nodes_ready=0, nodes_total=0,
             coord=dict(ok=False, model='-', p=None, d=None),
             metrics=dict(ok=False), host={}, versions={}, ts=0.0,
             serve_ok=False)
LOCK = threading.Lock()

PROGRESS = {'step': 0, 'total': 6, 'label': 'NPU', 'ts': time.time()}
APP_START = 0.0
PROGRESS_LOCK = threading.Lock()


def _prog(step, label):
    with PROGRESS_LOCK:
        PROGRESS['step'] = step
        PROGRESS['label'] = label
        PROGRESS['ts'] = time.time()


def run(args, timeout=20):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=timeout).stdout
    except Exception:
        return ''


def parse_npu():
    lines = run(['npu-smi', 'info'], timeout=20).splitlines()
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


ENG_UP = {}   # pod -> (restartCount, engine ready)


def engine_up(name, ip, rc):
    """True readiness flag: the instance's metrics endpoint podIP:10000/metrics is reachable
    (the vLLM api-server serves only after engine init; 200 means the engine is usable)"""
    c = ENG_UP.get(name)
    if c and c[0] == rc and c[1]:
        return True
    up = False
    if ip and ip != '-':
        try:
            up = bool(_NO_PROXY.open('http://%s:%d/metrics' % (ip, ENGINE_METRICS_PORT), timeout=2).read())
        except Exception:
            up = False
    ENG_UP[name] = (rc, up)
    return up


def get_pods_nodes():
    pods = []
    try:
        items = json.loads(run(['kubectl', 'get', 'pods', '-n', NS, '-o', 'json'], timeout=20))['items']
    except Exception:
        items = []
    for it in items:
        md = it.get('metadata', {})
        stt = it.get('status', {})
        cs = stt.get('containerStatuses') or []
        ann = md.get('annotations') or {}
        ids = [int(x) for x in re.findall(r'npu-(\d+)', ann.get('huawei.com/npu', '') or '')]
        rk = bool(cs) and all(c.get('ready') for c in cs)
        rc = cs[0].get('restartCount', 0) if cs else 0
        up = engine_up(md.get('name', ''), stt.get('podIP', ''), rc) if rk else False
        pods.append(dict(name=md.get('name', ''), phase=stt.get('phase', '?'),
                         ready=bool(rk and up), ready_k8s=rk, npus=ids,
                         ip=stt.get('podIP', '') or '-',
                         start=stt.get('startTime') or md.get('creationTimestamp') or ''))
    nr = nt = 0
    try:
        for it in json.loads(run(['kubectl', 'get', 'nodes', '-o', 'json'], timeout=20))['items']:
            nt += 1
            for c in it.get('status', {}).get('conditions', []):
                if c.get('type') == 'Ready' and c.get('status') == 'True':
                    nr += 1
    except Exception:
        pass
    return pods, nr, nt


def get_coord():
    try:
        d = json.loads(ureq.urlopen(COORD + '/v1/models', timeout=5).read().decode())['data'][0]
        return dict(ok=True, model=d.get('id', '-'),
                    p=d.get('p_instances_num'), d=d.get('d_instances_num'),
                    slo_ttft=d.get('slo_ttft'), slo_tpot=d.get('slo_tpot'),
                    p_max=d.get('p_max_seqlen'), d_max=d.get('d_max_seqlen'))
    except Exception:
        return dict(ok=False, model='-', p=None, d=None)


def _m(txt, name, **labels):
    for line in txt.splitlines():
        if not line.startswith(name):
            continue
        if len(line) > len(name) and line[len(name)] not in ' {':
            continue
        if labels and not all(('%s="%s"' % (k, v)) in line for k, v in labels.items()):
            continue
        m = re.search(r'\s([\d.eE+-]+)\s*$', line)
        if m:
            return float(m.group(1))
    return None


def get_metrics():
    try:
        txt = ureq.urlopen(OBS, timeout=5).read().decode()
    except Exception:
        return dict(ok=False)
    ttft_s = _m(txt, 'vllm:time_to_first_token_seconds_sum')
    ttft_c = _m(txt, 'vllm:time_to_first_token_seconds_count')
    tpot_s = _m(txt, 'vllm:request_time_per_output_token_seconds_sum')
    tpot_c = _m(txt, 'vllm:request_time_per_output_token_seconds_count')
    return dict(
        ok=bool(txt.strip()) and ('motor:' in txt or 'vllm:' in txt),
        rps=_m(txt, 'motor:request_rate'),
        ptps=_m(txt, 'motor:prompt_tokens_per_second'),
        gtps=_m(txt, 'motor:generation_tokens_per_second'),
        running=_m(txt, 'vllm:num_requests_running'),
        waiting=_m(txt, 'vllm:num_requests_waiting'),
        p_util=_m(txt, 'motor:prefill_utilization'),
        d_util=_m(txt, 'motor:decode_utilization'),
        p_req=_m(txt, 'motor:prefill_replicas_required'),
        d_req=_m(txt, 'motor:decode_replicas_required'),
        pd_cur=_m(txt, 'motor:pd_ratio_current'),
        pd_sug=_m(txt, 'motor:pd_ratio_suggested'),
        kv_demand=_m(txt, 'motor:kv_demand_tokens'),
        mk_clients=_m(txt, 'motor:mooncake_active_clients'),
        mk_keys=_m(txt, 'motor:mooncake_keys'),
        mk_hit=_m(txt, 'motor:mooncake_mem_cache_hit_nums'),
        mk_get=_m(txt, 'motor:mooncake_total_get_nums'),
        mk_ratio=_m(txt, 'motor:mooncake_ratio', layer='all', stat='usage_rate'),
        mk_cpu_used=_m(txt, 'motor:mooncake_size', layer='cpu', stat='usage'),
        mk_cpu_total=_m(txt, 'motor:mooncake_size', layer='cpu', stat='total'),
        mk_ssd_used=_m(txt, 'motor:mooncake_size', layer='ssd', stat='usage'),
        mk_ssd_total=_m(txt, 'motor:mooncake_size', layer='ssd', stat='total'),
        mk_evicted=_m(txt, 'motor:mooncake_eviction', stat='success'),
        ttft_ms=(ttft_s / ttft_c * 1000) if (ttft_s is not None and ttft_c) else None,
        tpot_ms=(tpot_s / tpot_c * 1000) if (tpot_s is not None and tpot_c) else None,
    )


def cpu_util():
    """Real CPU utilization: delta between two /proc/stat samples"""
    try:
        def rd():
            with open('/proc/stat') as f:
                p = f.readline().split()
            v = list(map(int, p[1:]))
            idle = v[3] + (v[4] if len(v) > 4 else 0)
            return idle, sum(v)
        i1, t1 = rd()
        time.sleep(0.2)
        i2, t2 = rd()
        if t2 == t1:
            return 0.0
        return max(0.0, min(100.0, 100.0 * (1 - (i2 - i1) / (t2 - t1))))
    except Exception:
        return 0.0


def _fs(path):
    try:
        st = os.statvfs(path)
        total = st.f_blocks * st.f_frsize / (1 << 30)
        free = st.f_bfree * st.f_frsize / (1 << 30)
        avail = st.f_bavail * st.f_frsize / (1 << 30)
        used = total - free
        pct = (100.0 * used / (used + avail)) if (used + avail) else 0.0
        return used, total, pct
    except Exception:
        return None


def get_host():
    try:
        with open('/proc/loadavg') as f:
            load = [float(x) for x in f.read().split()[:3]]
        mem = {}
        with open('/proc/meminfo') as f:
            for line in f:
                if ':' in line:
                    k, v = line.split(':', 1)
                    mem[k] = int(v.split()[0])
        total = mem['MemTotal'] / 1048576.0
        avail = mem.get('MemAvailable', mem.get('MemFree', 0)) / 1048576.0
        root = _fs('/') or (0, 0, 0)
        # first entry is the mount that holds models/data on this host
        data = _fs(DATA_MOUNT) or _fs('/home') or (0, 0, 0)
        with open('/proc/uptime') as f:
            up = float(f.read().split()[0])
        return dict(load=load, cpu_util=cpu_util(),
                    mem_used=total - avail, mem_total=total,
                    root_used=root[0], root_total=root[1], root_pct=root[2],
                    data_used=data[0], data_total=data[1], data_pct=data[2],
                    uptime=up, nproc=os.cpu_count() or 0)
    except Exception:
        return {}


CANN_CACHE = {}


def container_cann():
    """CANN version comes from the service container (host /usr/local/Ascend/cann-* may differ)"""
    if CANN_CACHE.get('v'):
        return CANN_CACHE['v']
    try:
        out = run(['kubectl', 'get', 'pods', '-n', NS, '-o', 'name'], timeout=8)
        names = [x.split('/')[-1] for x in out.split() if 'vllm-0-' in x]
        for name in names:
            got = run(['kubectl', 'exec', '-n', NS, name, '--', 'bash', '-c',
                       'ls -d %s/cann-* 2>/dev/null | head -1' % CANN_ROOT],
                      timeout=8).strip()
            if got:
                v = got.split('/')[-1].replace('cann-', '')
                CANN_CACHE['v'] = v
                return v
    except Exception:
        pass
    return ''


def get_versions():
    v = {}
    try:
        j = json.loads(run(['kubectl', 'version', '-o', 'json'], timeout=10))
        v['k8s'] = j.get('serverVersion', {}).get('gitVersion', '-')
    except Exception:
        v['k8s'] = '-'
    try:
        with open('/etc/os-release') as f:
            for line in f:
                if line.startswith('PRETTY_NAME='):
                    v['os'] = line.split('=', 1)[1].strip().strip('"')
                    break
    except Exception:
        v['os'] = '-'
    v['docker'] = run(['docker', 'version', '--format', '{{.Server.Version}}'], timeout=5).strip() or '-'
    v['cann'] = container_cann()
    if not v['cann']:
        try:
            # host CANN install root
            dirs = [d for d in os.listdir(CANN_ROOT) if d.startswith('cann-')]
            v['cann'] = dirs[0].replace('cann-', '') if dirs else '-'
        except Exception:
            v['cann'] = '-'
    try:
        # host NPU driver version file
        with open(CANN_ROOT + '/driver/version.info') as f:
            for line in f:
                if line.startswith('Version='):
                    v['hdk'] = line.split('=', 1)[1].strip()
                    break
    except Exception:
        v['hdk'] = '-'
    imgs = run(['docker', 'images', '--format', '{{.Repository}}:{{.Tag}}'], timeout=10)

    def find(pat):
        for line in imgs.splitlines():
            if pat in line:
                return line
        return ''

    motor = find(MOTOR_IMAGE_KEY)
    v['motor'] = v['vllm'] = '-'
    if motor:
        parts = motor.split(':')[-1].split('-')
        if parts:
            v['motor'] = parts[0]
        for p in parts:
            if p.startswith('vllm_ascend'):
                v['vllm'] = p.replace('vllm_ascend', '')
                break
    vc = find('vc-scheduler')
    v['volcano'] = vc.split(':')[-1] if vc else '-'
    dp = find('ascend-k8sdeviceplugin')
    v['deviceplugin'] = dp.split(':')[-1] if dp else '-'
    cal = find('calico/node')
    v['calico'] = cal.split(':')[-1].replace('-linuxarm64', '') if cal else '-'
    return v


def collect_all():
    _prog(0, 'NPU')
    npus = parse_npu()
    _prog(1, 'Pod / K8s')
    pods, nr, nt = get_pods_nodes()
    _prog(2, 'Coordinator')
    coord = get_coord()
    _prog(3, 'Metrics')
    metrics = get_metrics()
    _prog(4, 'Host')
    host = get_host()
    _prog(5, 'Versions')
    versions = get_versions()
    _prog(6, T('完成', 'Done'))
    return dict(npus=npus, pods=pods, nodes_ready=nr, nodes_total=nt,
                coord=coord, metrics=metrics, host=host, versions=versions, ts=time.time())


def collector_loop(stop):
    while not stop.is_set():
        try:
            data = collect_all()
            with LOCK:
                STATE.update(data)
        except Exception:
            pass
        stop.wait(REFRESH)


def snapshot_state():
    with LOCK:
        return dict(npus=dict(STATE['npus']), pods=list(STATE['pods']),
                    nodes_ready=STATE['nodes_ready'], nodes_total=STATE['nodes_total'],
                    coord=dict(STATE['coord']), metrics=dict(STATE['metrics']),
                    host=dict(STATE['host']), versions=dict(STATE['versions']),
                    serve_ok=STATE.get('serve_ok', False), ts=STATE['ts'])


def basic_service_up(st):
    """Basic readiness: Coordinator reachable and at least one P/D inference Pod Ready.
    Note: p_instances_num may be 0 (for example when only D instances are registered), so it
    is not a hard condition; whether serving really works is decided by probe_serve()'s probe."""
    if not (st.get('coord') or {}).get('ok'):
        return False
    pods = st.get('pods') or []
    return any(('prefill' in p.get('name', '') or 'decode' in p.get('name', ''))
               and p.get('ready') for p in pods)


def service_up(st):
    """Servable: basic readiness + a successful real inference probe (weights loaded)"""
    return basic_service_up(st) and bool(st.get('serve_ok'))


def service_deploying(st):
    """P/D/coordinator Pods exist but basic readiness is not reached: treated as deploying"""
    pods = st.get('pods') or []
    return any(('prefill' in p.get('name', '') or 'decode' in p.get('name', '')
                or 'coordinator' in p.get('name', '')) for p in pods)


def probe_serve(model=None):
    try:
        model = model or (STATE.get('coord') or {}).get('model')
        if not model or model == '-':
            model = MODEL_ID
        body = json.dumps({'model': model, 'prompt': 'hi', 'max_tokens': 1,
                           'temperature': 0, 'stream': True}).encode()
        req = ureq.Request(COORD + '/v1/completions', data=body,
                           headers={'Content-Type': 'application/json'}, method='POST')
        with ureq.urlopen(req, timeout=15) as r:
            for raw in r:
                if b'"choices"' in raw:
                    return True
        return False
    except Exception:
        return False


def probe_loop(stop):
    while not stop.is_set():
        with LOCK:
            st = dict(coord=dict(STATE['coord']), pods=list(STATE['pods']),
                      serve_ok=STATE.get('serve_ok', False))
        basic = basic_service_up(st)
        if not basic:
            with LOCK:
                STATE['serve_ok'] = False
        elif not st.get('serve_ok'):
            ok = probe_serve((st.get('coord') or {}).get('model'))
            with LOCK:
                STATE['serve_ok'] = ok
        stop.wait(5.0)


def start_service():
    if SERVICE['starting'] or SERVICE['proc'] is not None:
        return False
    try:
        lf = open(DEPLOY_LOG, 'a')
        lf.write('\n===== %s 启动服务 =====\n' % time.strftime('%Y-%m-%d %H:%M:%S'))
        lf.flush()
        SERVICE['logfile'] = lf
        SERVICE['proc'] = subprocess.Popen(
            [sys.executable, 'deploy.py', '--config_dir', DEPLOY_CONFIG_DIR, '--skip-check'],
            cwd=DEPLOY_DIR, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT,
            start_new_session=True)
        SERVICE['starting'] = True
        SERVICE['error'] = None
        SERVICE['deploy_done'] = False
        SERVICE['started_at'] = time.time()
        return True
    except Exception as e:
        SERVICE['error'] = T('启动失败: %s', 'Start failed: %s') % e
        SERVICE['starting'] = False
        try:
            if SERVICE.get('logfile'):
                SERVICE['logfile'].close()
        except Exception:
            pass
        SERVICE['logfile'] = None
        return False


def poll_service():
    proc = SERVICE.get('proc')
    if proc is not None:
        code = proc.poll()
        if code is not None:
            SERVICE['proc'] = None
            try:
                if SERVICE.get('logfile'):
                    SERVICE['logfile'].close()
            except Exception:
                pass
            SERVICE['logfile'] = None
            if code != 0:
                SERVICE['starting'] = False
                SERVICE['error'] = T('部署失败 (code %s)，详见 %s', 'Deploy failed (code %s), see %s') % (code, DEPLOY_LOG)
            else:
                SERVICE['deploy_done'] = True
    if SERVICE['starting']:
        limit = 600 if SERVICE.get('deploy_done') else 300
        if time.time() - SERVICE.get('started_at', 0) > limit:
            SERVICE['starting'] = False
            SERVICE['error'] = T('启动超时，详见 %s', 'Start timed out, see %s') % DEPLOY_LOG


# ---------------- Render fragments ----------------
def is_instance(name):
    return bool(re.match(r'vllm-0-(prefill|decode)-\d+-\d+$', name))


def occupancy(pods):
    """npu id -> (role-instance index, instance name), e.g. D-0 / P-0"""
    occ = {}
    for p in pods:
        name = p['name']
        m = re.match(r'vllm-0-(prefill|decode)-(\d+)-\d+$', name)
        if not m:
            continue
        role = 'P' if m.group(1) == 'prefill' else 'D'
        tag = '%s-%d' % (role, int(m.group(2)))
        alias = name.replace('vllm-0-', '', 1)
        for d in p.get('npus', []):
            occ[d] = (tag, alias)
    return occ


def age_str(start):
    try:
        t = datetime.datetime.strptime(start, '%Y-%m-%dT%H:%M:%SZ')
        sec = (datetime.datetime.utcnow() - t).total_seconds()
        if sec < 3600:
            return '%dm' % int(sec // 60)
        return '%dh%02dm' % (int(sec // 3600), int((sec % 3600) // 60))
    except Exception:
        return '-'


def env_items(st):
    return []          # NPU rows removed; env keeps only component versions and instance status


def env_current_line(st, width):
    c = st.get('coord') or {}
    model = model_label(c.get('model'))
    p, d = c.get('p'), c.get('d')
    inst = 'P%s/D%s' % (p if p is not None else '-', d if d is not None else '-')
    if not st.get('ts'):
        return paint(clip(T(' 当前：采集中…', ' Current: collecting…'), width), fg=244)
    txt = T(' 当前：模型 %s · 实例 %s', ' Current: model %s · instances %s') % (model, inst)
    return paint(clip(txt, width), fg=244)


def render_env(st, width, detail=True):
    items = env_items(st)
    if not detail:
        segs = []
        for label, val, ok in items:
            if ok is None:
                icon, col = paint('…', fg=244), 244
            elif ok:
                icon, col = paint('✓', fg=46, bold=True), 46
            else:
                icon, col = paint('✗', fg=196, bold=True), 196
            segs.append(icon + ' ' + paint(label, fg=250) + ' ' + paint(val, fg=col, bold=True))
        lines = flow(segs, width)
        lines += [paint(x, fg=244) for x in
                  wrap_plain(T(EXPLAIN, 'Check: component versions and instance status'), width)]
        lines.append(env_current_line(st, width))
        return lines

    expl = {}
    rows = []
    for label, val, ok in items:
        if ok is None:
            icon, col = paint('…', fg=244), 244
        elif ok:
            icon, col = paint('✓', fg=46, bold=True), 46
        else:
            icon, col = paint('✗', fg=196, bold=True), 196
        rows.append(icon + ' ' + paint(pad(label, 14), fg=250) + ' '
                    + paint(pad(val, 16), fg=231, bold=True) + ' '
                    + paint(clip(expl.get(label, ''), max(8, width - 34)), fg=244))
    v = st.get('versions') or {}
    ver_rows = [
        ('Motor', v.get('motor', '-'),
         T('编排框架 · 动态扩缩容 / P-D 实例管理',
           'Orchestration · autoscaling / P-D instances')),
        ('CANN', v.get('cann', '-'),
         T('昇腾计算栈 · 算子 / 通信库', 'Ascend stack · operators / comms')),
        ('HDK', v.get('hdk', '-'), T('驱动 / 固件', 'Driver / firmware')),
        ('K8s', v.get('k8s', '-'),
         T('容器编排 · 节点 / 调度', 'Orchestration · nodes / scheduling')),
        ('vLLM/DeepInfer', v.get('vllm', '-') + '/26.10',
         T('推理引擎 · vLLM-Ascend · 已集成 DSpark / Engram / MegaMoE / EPLB / SWA 等特性',
           'Inference engine · vLLM-Ascend · Integrated: DSpark / Engram / MegaMoE / EPLB / SWA')),
    ]
    for label, val, desc in ver_rows:
        if 'DeepInfer' in label:
            a, b = label.split('DeepInfer', 1)
            lab = paint(a, fg=250) + paint('DeepInfer', fg=43, bold=True) + paint(b, fg=250)
            lab += ' ' * max(0, 14 - vwidth(label))
        else:
            lab = paint(pad(label, 14), fg=250)
        rows.append(paint('✓', fg=46, bold=True) + ' ' + lab + ' '
                    + paint(pad(val, 16), fg=231, bold=True) + ' '
                    + paint(clip(desc, max(8, width - 34)), fg=244))
    rows.append(env_current_line(st, width))
    return rows


def host_footer(st, width):
    h = st.get('host') or {}
    if not h:
        return [paint(T(' 主机资源：数据不可用', ' Host: data unavailable'), fg=244)]
    nproc = h.get('nproc') or 1
    up = h.get('uptime') or 0
    up_s = '%dh%02dm' % (int(up // 3600), int((up % 3600) // 60))
    segs = [
        seg('CPU', '%.1f%%' % h.get('cpu_util', 0)),
        seg(T('核数', 'Cores'), str(nproc)),
        seg(T('内存', 'Memory'), '%.0f/%.0f GB' % (h.get('mem_used', 0), h.get('mem_total', 0))),
        seg(T('根盘', 'Root'), '%s/%s (%.0f%%)' % (
            sz(h.get('root_used', 0)), sz(h.get('root_total', 0)), h.get('root_pct', 0))),
        seg(T('数据盘', 'Data'), '%s/%s (%.0f%%)' % (
            sz(h.get('data_used', 0)), sz(h.get('data_total', 0)), h.get('data_pct', 0))),
        seg(T('运行', 'Uptime'), up_s),
    ]
    return flow([paint(T(' 主机资源：', ' Host: '), fg=244)] + segs, width)


def alias(name):
    m = re.match(r'vllm-0-(prefill|decode)-(\d+)-\d+$', name or '')
    if not m:
        return name or '-'
    return ('P-' if m.group(1) == 'prefill' else 'D-') + m.group(2)


def engine_groups(pods):
    """Group by role, keeping only the P/D instances that actually exist"""
    groups = {'prefill': [], 'decode': []}
    for p in pods:
        m = re.match(r'vllm-0-(prefill|decode)-(\d+)-\d+$', p.get('name', ''))
        if m:
            groups[m.group(1)].append((int(m.group(2)), p))
    for k in groups:
        groups[k].sort(key=lambda x: x[0])
    return groups


def fit(s, w):
    if vwidth(s) <= w:
        return s
    return clip(ANSI_RE.sub('', s), w)


def pod_load(p, npus):
    ids = p.get('npus') or []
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
    """Instance card; border width adapts to the content (width is only the minimum)"""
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
        state, col = 'Loading', 226     # container running, engine not ready yet
    else:
        state, col = phase, (196 if phase in ('Failed', 'Error', 'CrashLoopBackOff') else 226)
    ai, hbm = pod_load(p, npus)
    title = '#%d %s · %s' % (seq, name, role)
    if compact:
        if missing:
            short = T('未创建', 'Not created')
        else:
            short = ('Ready' if ready else (T('异常', 'Error') if phase in ('Failed', 'Error', 'CrashLoopBackOff') else 'Loading'))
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


def pod_section(st, W, full, show_host):
    pods = st.get('pods') or []
    npus = st.get('npus') or {}
    groups = engine_groups(pods)
    items = [(role, idx, p) for role in ('prefill', 'decode') for idx, p in groups[role]]
    n = len(items)
    ready = sum(1 for _, _, p in items if p.get('ready'))
    pn, dn = len(groups['prefill']), len(groups['decode'])
    summary = paint(' Pod %d · Ready %d · P=%d D=%d' % (n, ready, pn, dn), fg=244)
    content = [summary]
    if not items:
        content.append(pad(paint(T(' 无 P/D 实例', ' No P/D instances'), fg=240), W - 2))
    elif full:
        seq = 0
        for role in ('prefill', 'decode'):
            group = groups[role]
            if not group:
                continue
            cards = []
            for _, p in group:
                seq += 1
                cards.append(pod_card(p, npus, compact=True, seq=seq))
            # Column count from the actual card width: one row if it fits, else wrap
            card_w = max(vwidth(x) for c in cards for x in c)
            cols = min(len(cards), max(1, (W - 2 + 1) // (card_w + 1)))
            # When wrapping, avoid a lone card on the last row; keep the two rows balanced
            if 1 < cols < len(cards) and len(cards) % cols == 1:
                cols -= 1
            rows = []
            for i in range(0, len(cards), cols):
                g = cards[i:i + cols]
                while len(g) < cols:
                    g.append([' ' * card_w for _ in range(len(cards[0]))])
                rows += hjoin(g, gap=1)
            content += [pad(x, W - 2) for x in rows]
    else:
        seq = 0
        for role in ('prefill', 'decode'):
            for _, p in groups[role]:
                seq += 1
                content.append(pod_row(p, W - 2, npus, seq))
    if show_host:
        content += host_footer(st, W - 2)
    return box(T('Pod 信息 · P/D 实例', 'Pods · P/D Instances'), content, W, border=238, title_fg=45)


def node_card(idx, npus, occ, width):
    ids = [idx * 2, idx * 2 + 1]
    inner = width - 2
    lines = []
    for i in ids:
        n = npus.get(i)
        if not n:
            lines.append(pad(paint(' npu%d ' % i, fg=244) + paint(T('● -- 采样中…', '● -- sampling…'), fg=240), inner))
            continue
        tag, alias = occ.get(i, (None, None))
        tag_col = 51 if tag and tag.startswith('P') else 213 if tag and tag.startswith('D') else 240
        tag_s = paint(tag or '·', fg=tag_col, bold=bool(tag))
        dot = paint('●', fg=(46 if n['health'] == 'OK' else 196))
        line = ' npu%d %s%s ai core ' % (i, dot, tag_s) + paint('%3d%%' % n['util'], fg=231, bold=True)
        if n.get('power') is not None:
            line += paint(' %3.0fW' % n['power'], fg=244)
        avail = inner - vwidth(line) - 2
        if alias and avail >= 12:
            line += '  ' + paint(clip(alias, avail), fg=240)
        lines.append(pad(line, inner))

        frac = (n['hu'] / n['ht']) if n['ht'] else 0.0
        col = 46 if frac > 0.5 else (226 if frac > 0.05 else 240)
        prefix = '     HBM '
        tail = ' %3d%%' % int(round(frac * 100))
        if inner >= 32:
            tail += ' %d/%dG' % (n['hu'] // 1024, n['ht'] // 1024)
        if n.get('temp') is not None:
            tail += ' %.0f°C' % n['temp']
        bar_w = max(4, inner - vwidth(prefix) - vwidth(tail) - 1)
        lines.append(pad(prefix + paint(bar(frac, bar_w), fg=col) + tail, inner))
    return box('node-%d · npu%d-%d' % (idx, ids[0], ids[1]), lines, width, border=238, title_fg=45)


def node_section(st, W, full, show_host):
    npus = st.get('npus') or {}
    occ = occupancy(st.get('pods') or [])
    health = sum(1 for n in npus.values() if n['health'] == 'OK')
    used = len(occ)
    hbm_u = sum(n['hu'] for n in npus.values()) / 1024.0
    hbm_t = sum(n['ht'] for n in npus.values()) / 1024.0
    if full:
        wide = (W - 2) >= 115
        if wide:
            cw_ = max(26, (W - 2 - 3) // 4)
            cards = [node_card(i, npus, occ, cw_) for i in range(4)]
            joined = hjoin(cards, gap=1)
        else:
            cw_ = max(26, (W - 2 - 1) // 2)
            cards = [node_card(i, npus, occ, cw_) for i in range(4)]
            joined = hjoin(cards[:2], gap=1) + hjoin(cards[2:], gap=1)
        joined = [pad(x, W - 2) for x in joined]
        if W >= 110:
            title = T(
                '节点信息 · 4 节点 × 2 卡模拟 · 健康 %d/%d · 占用 %d · 空闲 %d · '
                'HBM %.0f/%.0fG · P=Prefill D=Decode',
                'Nodes · 4 nodes × 2 cards (sim) · healthy %d/%d · used %d · free %d · '
                'HBM %.0f/%.0fG · P=Prefill D=Decode') % (
                health, len(npus), used, max(0, len(npus) - used), hbm_u, hbm_t)
        else:
            title = T('节点信息 · 4 节点 × 2 卡 · 健康 %d/%d · 占用 %d/%d',
                      'Nodes · 4 nodes × 2 cards · healthy %d/%d · used %d/%d') % (
                health, len(npus), used, len(npus))
        content = joined + (host_footer(st, W - 2) if show_host else [])
        return box(title, content, W, border=238, title_fg=45)

    rows = []
    for idx in range(4):
        parts = []
        for i in (idx * 2, idx * 2 + 1):
            n = npus.get(i)
            tag = occ.get(i, (None, None))[0]
            if not n:
                parts.append('npu%d --' % i)
            else:
                pct = int(round(n['hu'] / n['ht'] * 100)) if n['ht'] else 0
                parts.append('npu%d %s ai core %3d%% HBM%3d%%' % (i, tag or '·', n['util'], pct))
        rows.append(pad(clip(' node-%d  %s' % (idx, '   '.join(parts)), W - 2), W - 2))
    content = rows + (host_footer(st, W - 2) if show_host else [])
    title = T('节点信息 · 4 节点 × 2 卡 · 健康 %d/%d · 占用 %d/%d',
              'Nodes · 4 nodes × 2 cards · healthy %d/%d · used %d/%d') % (
        health, len(npus), used, len(npus))
    return box(title, content, W, border=238, title_fg=45)


def feature_row(f, i, selected, width, script_w=0, disabled=False):
    marker = '▸' if selected else ' '
    name = feature_name(f)
    desc_s = feature_desc(f)
    name_w = max(vwidth(feature_name(x)) for x in FEATURES) + 2
    desc_max = max(vwidth(feature_desc(x)) for x in FEATURES)
    status = T('就绪', 'Ready') if f['ready'] else T('开发中', 'WIP')
    desc_w = min(desc_max, max(8, width - 10 - (7 + name_w) - (script_w + 3 if script_w else 0)))
    desc = pad(clip(desc_s, desc_w), desc_w)
    if disabled:
        left = '   %d.  %s%s' % (i + 1, pad(name, name_w), desc)
        plain = pad(left, width - 10) + lpad(status, 8) + '  '
        return paint(plain, fg=240)
    scr = ''
    if script_w:
        scr = pad(clip(f.get('script') or '—', script_w), script_w)
    left = ' %s %d.  %s%s' % (marker, i + 1, pad(name, name_w), desc)
    if script_w:
        left += '   ' + scr
    plain = pad(left, width - 10) + lpad(status, 8) + '  '
    if selected:
        return paint(plain, rev=True, bold=True)
    seg_ = (' ' + paint(marker, fg=51, bold=True) + ' %d.  ' % (i + 1)
            + paint(pad(name, name_w), fg=231, bold=True)
            + paint(desc, fg=244))
    if script_w:
        seg_ += '   ' + paint(scr, fg=240)
    seg_ = pad(seg_, width - 10) + paint(lpad(status, 8), fg=(46 if f['ready'] else 226), bold=True) + '  '
    return pad(seg_, width)


def feature_section(sel, W, show_legend, show_detail, service_state):
    rows = []
    if service_state == 'up':
        rows.append(paint(T(' ✓ 服务运行中', ' ✓ Service running'), fg=46, bold=True)
                    + paint(T('  P/D 实例已就绪，特性可用',
                               '  P/D instances ready, features available'), fg=244))
        rows.append(paint(T('   连接信息  ', '   Connection  '), fg=244)
                    + paint('http://%s:%d' % (baremetal_ip(), COORD_PORT), fg=231))
    elif service_state == 'loading':
        spin = '⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏'[int(time.time() * 5) % 10]
        rows.append(paint(T(' [ 加载中… ]', ' [ Loading… ]'), fg=226, bold=True)
                    + paint(T('  模型加载中，等待可服务 %s',
                               '  Model loading, waiting for readiness %s') % spin, fg=244))
    elif service_state == 'starting':
        spin = '⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏'[int(time.time() * 5) % 10]
        msg = (T('部署完成，等待服务就绪', 'Deploy done, waiting for readiness')
               if SERVICE.get('deploy_done') else T('正在部署服务', 'Deploying service'))
        rows.append(paint(T(' [ 启动中… ]', ' [ Starting… ]'), fg=226, bold=True)
                    + paint('  %s %s' % (msg, spin), fg=244))
    else:
        btn = paint(T(' [ 启动服务 ] ', ' [ Start Service ] '), fg=51, bold=True, rev=True)
        msg = (T('上次启动失败，Enter 重试', 'Last start failed, Enter to retry')
               if service_state == 'error'
               else T('服务未启动，特性暂不可用', 'Service not started; features unavailable'))
        rows.append(paint(' ▸ ', fg=51, bold=True) + btn
                    + paint('  ' + msg, fg=(196 if service_state == 'error' else 244)))
    rows.append(paint(' ' + '─' * max(0, W - 4), fg=238))
    disabled = service_state != 'up'
    rows += [feature_row(f, i, (not disabled) and i == sel, W - 2, disabled=disabled)
             for i, f in enumerate(FEATURES)]
    if show_detail:
        label = T(' ── 特性说明 ', ' ── Details ')
        fill = '─' * max(0, (W - 2) - vwidth(label))
        rows.append(paint(label + fill, fg=238))
        for line in feature_detail(sel):
            for x in wrap_plain(line, max(8, W - 4)):
                rows.append(paint(' ' + x, fg=(240 if disabled else 244)))
    if show_legend:
        text = (T('说明：服务启动后，就绪项按 Enter 进入；开发中项暂不可用。',
                  'Note: after the service starts, press Enter on a ready item; WIP items are unavailable.')
                if not disabled else
                T('说明：先按 Enter 启动服务，服务就绪后特性才可用。',
                  'Note: press Enter to start the service first; features unlock when ready.'))
        for x in wrap_plain(text, W - 2):
            rows.append(paint(' ' + x, fg=244))
    if not disabled:
        title = T('特性选择 · ↑↓ 移动   Enter 进入   L 语言',
                  'Features · ↑↓ move   Enter open   L language')
    elif service_state in ('loading', 'starting'):
        title = T('特性选择 · 等待服务就绪', 'Features · waiting for service')
    else:
        title = T('特性选择 · Enter 启动服务', 'Features · Enter to start service')
    return box(title, rows, W)


def status_line(st, notice):
    if notice:
        return paint(' ' + clip(notice, WIDTH - 1), fg=226, bold=True)
    with PROGRESS_LOCK:
        step = PROGRESS['step']
        total = PROGRESS['total']
        label = PROGRESS['label']
        tstep = PROGRESS.get('ts', time.time())
    prog = None
    initial = (not st.get('ts')) or (APP_START and time.time() - APP_START < 2.0)
    if initial:
        smooth = step + min(0.8, (time.time() - tstep) / 1.5)
        filled = int(round(10.0 * smooth / total)) if total else 0
        filled = max(0, min(10, filled))
        bar = '█' * filled + '░' * (10 - filled)
        spin = '⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏'[int(time.time() * 5) % 10]
        prog = T('读取信息 [%s] %d/%d  %s %s',
                 'Reading [%s] %d/%d  %s %s') % (bar, step, total, label, spin)
        if not st.get('ts'):
            return paint(clip(' ' + prog, WIDTH - 1), fg=51, bold=True)
    model = model_label(st['coord'].get('model'))
    p, d = st['coord'].get('p'), st['coord'].get('d')
    inst = 'P%s/D%s' % (p if p is not None else '-', d if d is not None else '-')
    if WIDTH >= 100:
        left = T(' %s  ·  model %s  ·  实例 %s  ·  ',
                 ' %s  ·  model %s  ·  instances %s  ·  ') % (
            time.strftime('%Y-%m-%d %H:%M:%S'), model, inst)
    else:
        left = T(' %s  model %s  %s  ', ' %s  model %s  %s  ') % (
            time.strftime('%H:%M:%S'), model, inst)
    if prog:
        hint = prog
    else:
        if service_up(st):
            hint = T('↑↓ 选择   Enter 进入   L 语言   q 退出',
                     '↑↓ select   Enter open   L language   q quit')
        elif basic_service_up(st):
            hint = T('模型加载中…   q 退出', 'Model loading…   q quit')
        elif SERVICE.get('error'):
            hint = T('启动失败，Enter 重试   q 退出', 'Start failed, Enter retry   q quit')
        elif SERVICE['starting'] or service_deploying(st):
            hint = T('服务启动中…   q 退出', 'Service starting…   q quit')
        else:
            hint = T('Enter 启动服务   q 退出', 'Enter to start service   q quit')
    if vwidth(left) + vwidth(hint) > WIDTH:
        left = clip(left, max(0, WIDTH - vwidth(hint) - 2)).rstrip() + ' '
        hint = clip(hint, WIDTH)
    return paint(left, fg=244) + paint(hint, fg=51)


def logo_block(big, W, tagline, gap):
    L = []
    if big:
        for r, ln in enumerate(big_text('OPENEULER')):
            L.append(center(paint(ln, fg=LOGO_PALETTE[r], bold=True), W))
        if gap:
            L.append('')
        L.extend(sub_banner(W))
    else:
        L.append(center(paint('openEuler · AI Infra', fg=51, bold=True)
                        + paint(' · ' + APP_VERSION, fg=244), W))
    if tagline:
        tag = T('openEuler · Ascend 950 推理集群控制台',
                'openEuler · Ascend 950 Inference Cluster Console')
        L.append(center(paint(clip(tag, W), fg=244), W))
    return L


def render_frame(st, sel, notice):
    global WIDTH, HEIGHT
    W, H, pad = term_size()
    WIDTH, HEIGHT = W, H

    big_logo = W >= 94
    logo_gap = True
    tagline = True
    blanks = True
    env_detail = True
    full_nodes = True
    show_env = True
    show_nodes = True
    show_host = True
    show_legend = True
    show_detail = True

    if service_up(st):
        service_state = 'up'
    elif basic_service_up(st):
        service_state = 'loading'
    elif SERVICE.get('error'):
        service_state = 'error'
    elif SERVICE['starting'] or service_deploying(st):
        service_state = 'starting'
    else:
        service_state = 'down'

    def assemble_body():
        secs = [logo_block(big_logo, W, tagline, logo_gap)]
        if show_env:
            secs.append(box(T('环境检查', 'Environment'), render_env(st, W - 2, env_detail), W))
        if show_nodes:
            secs.append(pod_section(st, W, full_nodes, show_host))
        secs.append(feature_section(sel, W, show_legend, show_detail, service_state))
        gap = 1 if blanks else 0
        lines = []
        for i, sec in enumerate(secs):
            if i > 0:
                lines += [''] * gap
            lines += sec
        return lines

    body = assemble_body()
    for _ in range(16):
        if len(body) + 1 <= H:
            break
        if big_logo and logo_gap:
            logo_gap = False
        elif tagline:
            tagline = False
        elif show_host:
            show_host = False
        elif show_legend:
            show_legend = False
        elif blanks:
            blanks = False
        elif env_detail:
            env_detail = False
        elif full_nodes:
            full_nodes = False
        elif show_detail:
            show_detail = False
        elif big_logo:
            big_logo = False
        elif show_env:
            show_env = False
        elif show_nodes:
            show_nodes = False
        else:
            break
        body = assemble_body()

    status = status_line(st, notice)
    available = max(0, H - 1)
    if len(body) > available:
        body = body[:available]
    extra = available - len(body)
    top = extra // 2
    bottom = extra - top
    lines = [''] * top + body + [''] * bottom + [status]
    if pad:
        lines = [' ' * pad + ln for ln in lines]
    return '\n'.join(lines)


# ---------------- Keyboard and main loop ----------------
def read_key(fd, timeout):
    """Unbuffered read: use os.read so the text layer cannot swallow ESC [ B as a bare Esc"""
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
    if ch in ('q', 'Q'):
        return 'quit'
    if ch in '1234':
        return 'num' + ch
    if ch == 'j':
        return 'down'
    if ch == 'k':
        return 'up'
    if ch in ('l', 'L'):
        return 'lang'
    return None


def kill_remote_bench():
    """Best-effort stop of in-container load, so requests are not still sent after Ctrl-C"""
    try:
        subprocess.run(['kubectl', 'exec', '-n', NS, PREFILL_POD, '--',
                        'pkill', '-9', '-f', 'vllm [b]ench serve'],
                       capture_output=True, timeout=8)
    except Exception:
        pass


def launch(i, fd, old):
    """Run a feature script in-screen (T1): keep the alternate screen, child only draws frames"""
    f = FEATURES[i]
    path = os.path.join(BASE_DIR, f['script'])
    if not f.get('embedded'):
        # Scripts without --embedded support yet keep the old standalone full-screen path
        sys.stdout.write('\033[?25h\033[?1049l')
        sys.stdout.flush()
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        try:
            return subprocess.run([sys.executable, path], cwd=BASE_DIR).returncode
        finally:
            sys.stdout.write('\033[?1049h\033[?25l\033[2J')
            sys.stdout.flush()
            tty.setcbreak(fd)
    cmd = ([sys.executable, path] + list(f.get('args') or [])
           + ['--lang', LANG, '--embedded'])
    proc = subprocess.Popen(cmd, cwd=BASE_DIR)
    try:
        while True:
            try:
                return proc.wait()
            except KeyboardInterrupt:
                # Ctrl-C goes to both parent and child: let the child wind down first,
                # then stop the remote load as a fallback
                try:
                    rc = proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        rc = proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        rc = proc.wait()
                kill_remote_bench()
                return rc
    finally:
        sys.stdout.write('\033[H\033[2J')
        sys.stdout.flush()


def main():
    global COLOR_ON, OVERRIDE_W, OVERRIDE_H, LANG
    ap = argparse.ArgumentParser()
    ap.add_argument('--snapshot', action='store_true', help='仅渲染一帧后退出')
    ap.add_argument('--lang', choices=['en', 'zh'], default='en')
    ap.add_argument('--no-color', action='store_true')
    ap.add_argument('--width', type=int, default=0)
    ap.add_argument('--height', type=int, default=0)
    a = ap.parse_args()
    COLOR_ON = (not a.no_color) and os.environ.get('NO_COLOR') is None
    OVERRIDE_W, OVERRIDE_H = a.width, a.height
    LANG = a.lang

    if a.snapshot:
        st = collect_all()
        st['serve_ok'] = basic_service_up(st) and probe_serve((st.get('coord') or {}).get('model'))
        sys.stdout.write(render_frame(st, 0, None) + '\n')
        return

    global APP_START
    APP_START = time.time()

    if not sys.stdin.isatty():
        print('需要交互终端；可用 --snapshot 预览界面。', file=sys.stderr)
        return

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    stop = threading.Event()
    threading.Thread(target=collector_loop, args=(stop,), daemon=True).start()
    threading.Thread(target=probe_loop, args=(stop,), daemon=True).start()

    sel, notice, notice_until = 0, None, 0.0
    sys.stdout.write('\033[?1049h\033[?25l\033[2J')
    sys.stdout.flush()
    try:
        tty.setcbreak(fd)
        while True:
            poll_service()
            st = snapshot_state()
            if service_up(st) and SERVICE['starting']:
                SERVICE['starting'] = False
                SERVICE['error'] = None
            frame = render_frame(st, sel, notice)
            body = '\n'.join(ln + '\033[K' for ln in frame.split('\n'))
            sys.stdout.write('\033[H' + body + '\033[J')
            sys.stdout.flush()

            key = read_key(fd, 0.4)
            now = time.time()
            if notice and now > notice_until:
                notice = None
            if key is None:
                continue

            if key == 'quit':
                break

            if key == 'lang':
                LANG = 'zh' if LANG == 'en' else 'en'
                continue

            if not service_up(st):
                basic = basic_service_up(st)
                deploying = service_deploying(st)
                if key == 'enter' and not SERVICE['starting'] and (
                        SERVICE.get('error') or (not deploying and not basic)):
                    if start_service():
                        notice, notice_until = T('正在启动服务…', 'Starting service…'), now + 3
                    else:
                        notice, notice_until = SERVICE.get('error') or T('启动失败', 'Start failed'), now + 3
                continue

            if key in ('up', 'k'):
                sel = (sel - 1) % len(FEATURES)
            elif key in ('down', 'j'):
                sel = (sel + 1) % len(FEATURES)
            elif key.startswith('num'):
                idx = int(key[3]) - 1
                if 0 <= idx < len(FEATURES):
                    sel = idx
            elif key == 'enter':
                f = FEATURES[sel]
                if not f['ready']:
                    notice, notice_until = T('『%s』界面开发中，敬请期待', '"%s" is under development') % feature_name(f), now + 3
                elif not os.path.exists(os.path.join(BASE_DIR, f['script'])):
                    notice, notice_until = T('未找到 %s', 'Not found: %s') % f['script'], now + 3
                else:
                    code = launch(sel, fd, old)
                    if code in (0, None):
                        notice, notice_until = T('已返回主界面', 'Back to main'), time.time() + 2
                    else:
                        notice, notice_until = T('运行异常退出 (code %s)', 'Exited with error (code %s)') % code, time.time() + 3
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        sys.stdout.write('\033[?25h\033[?1049l')
        sys.stdout.flush()


if __name__ == '__main__':
    main()
