#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MindIE-Motor KV cache affinity scheduling (TUI)
Flow: environment self-check ▶▶ session-1 multi-turn warm-up (build KV holds) ▶▶
create session 2 ▶▶ send both sessions at once ▶▶ observe routing ▶▶ summary
Effect: session 1 ▶▶ holder instance [kv_cache_affinity, matched>0];
session 2 ▶▶ another instance [load_balance]
Criterion: coordinator `scheduled` logs (policy/matched/committed); acceptance method per the docs
Usage: python3 kv_affinity.py   Ctrl-C to exit at any time (restores minReplicas=1)
"""
import argparse, datetime, json, os, random, re, select, string, subprocess, sys, threading, time, unicodedata
from urllib import request as ureq

try:
    import termios, tty
except ImportError:
    termios = tty = None

LANG = 'en'


def T(zh, en):
    return en if LANG == 'en' else zh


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
    'inferservice_set',
    'inferservice_set_crd',
    'conductor_service',
    'coordinator_deployment',
    'model_id',
    'coordinator_host',
    'coordinator_port',
    'engine_metrics_port',
    'conductor_port',
    'kv_store_metrics_url',
    'kv_affinity_report',
)
_CFG = _cfg_load()
_CFG_MISSING = [k for k in _CFG_REQUIRED if k not in _CFG]
if _CFG_MISSING:
    raise SystemExit('config.toml: missing keys: %s' % ', '.join(_CFG_MISSING))

NS = _CFG['namespace']
REPORT = _cfg_resolve(_CFG['kv_affinity_report'])
DEF_URL = 'http://%s:%d/v1/completions' % (_CFG['coordinator_host'], _CFG['coordinator_port'])
ENGINE_METRICS_PORT = _CFG['engine_metrics_port']
CONDUCTOR_PORT = _CFG['conductor_port']
CONDUCTOR_SVC = _CFG['conductor_service']
COORDINATOR_DEPLOY = _CFG['coordinator_deployment']
INFERENCESET_CRD = _CFG['inferservice_set_crd']
INFERENCESET_NAME = _CFG['inferservice_set']
MODEL_ID = _CFG['model_id']
try:
    os.makedirs(os.path.dirname(REPORT) or '.', exist_ok=True)
except OSError:
    pass
TICK = 2.0
PHASES = ['环境自检', '预热·建立持有(会话1)', '生成会话2·链路自检', '并发分流', '总结']
PHASE_SHORT = ['自检', '预热', '会话2', '分流', '总结']
PHASE_SHORT_EN = ['Check', 'Warm-up', 'Session 2', 'Routing', 'Summary']


def phase_short(i):
    return PHASE_SHORT_EN[i] if LANG == 'en' else PHASE_SHORT[i]
IDLE_NOTE = ''   # ready state hides the session-1/2 descriptions; only in-box notes remain
_COND_IP = {'ip': None}
_INST = {'key': None, 'map': {}}

# ---------------- TUI primitives (styling matches autoscale.py) ----------------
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


def alias(name):
    m = re.match(r'vllm-0-(prefill|decode)-(\d+)-\d+$', name or '')
    if not m:
        return name or '?'
    return ('P-' if m.group(1) == 'prefill' else 'D-') + m.group(2)

def phase_line(st, W):
    if st.get('awaiting'):
        t = paint(time.strftime('%H:%M:%S') + ' ', fg=244)
        return pad(' ' * max(0, W - vwidth(t)) + t, W)
    idx = st.get('phase', 0)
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
    el = st.get('elapsed', 0)
    right = paint(T('用时 %02d:%02d ', 'time %02d:%02d ') % (el // 60, el % 60), fg=244)
    if vwidth(left) + vwidth(right) + 1 <= W:
        return pad(left + ' ' * (W - vwidth(left) - vwidth(right)) + right, W)
    compact = paint(T(' 阶段 %d/%d  ', ' Phase %d/%d  ') % (
        st.get('phase', 0) + 1, len(PHASES)), fg=244) + paint(
        phase_short(st.get('phase', 0)), fg=51, bold=True)
    return pad(fit(compact, W), W)


def _prefill_slot(pods, idx):
    pat = re.compile(r'vllm-0-prefill-%d-\d+$' % idx)
    for p in pods:
        if pat.match(p.get('name', '')):
            return p
    return dict(name='vllm-0-prefill-%d-0' % idx, ip='', missing=True)


def _pod_load(st, p):
    n = (st.get('npu') or {}).get(p.get('name'))
    return (n[0], n[1]) if n else (None, None)


def _load_col(pct):
    return 51 if pct < 80 else (226 if pct < 95 else 196)


def _hbm_col(frac):
    return 46 if frac < 0.7 else (226 if frac < 0.9 else 196)


def _load_line(label, frac, pct, barw, inner):
    if frac is None:
        return pad(paint(' %-5s ' % label, fg=244) + paint('░' * barw, fg=240)
                   + paint('   -', fg=244), inner)
    col = _load_col(pct) if label == 'ai core' else _hbm_col(frac)
    return pad(paint(' %-5s ' % label, fg=244) + paint(bar(frac, barw), fg=col)
               + paint(' %3d%%' % int(round(pct)), fg=231, bold=True), inner)


def pod_card(p, st, width, compact=False, seq=1):
    inner = width - 2
    name = alias(p['name'])
    ip = p.get('ip') or '-'
    missing = bool(p.get('missing'))
    state = T('未创建', 'Not created') if missing else ('Ready' if p.get('ready', True) else 'Loading')
    state_col = 240 if missing else (46 if p.get('ready', True) else 226)
    if compact:
        line1 = (' ' + paint(clip(ip, max(1, inner - 8)), fg=231) + '  '
                 + paint(state, fg=state_col, bold=not missing))
        lines = [pad(line1, inner)]
    else:
        lines = [
            pad(paint(' IP    ', fg=244) + paint(clip(ip, max(0, inner - 7)), fg=231), inner),
            pad(paint(' State ', fg=244) + paint(clip(state, max(0, inner - 7)),
                                                 fg=state_col, bold=not missing), inner),
        ]
    return box('#%d %s · Prefill' % (seq, name),
               lines, width, border=238, title_fg=45)


def pod_row(p, st, W, seq):
    name = alias(p['name'])
    ip = p.get('ip') or '-'
    missing = bool(p.get('missing'))
    state = T('未创建', 'Not created') if missing else ('Ready' if p.get('ready', True) else 'Loading')
    col = 240 if missing else (46 if p.get('ready', True) else 226)
    line = (paint(' ' + pad('#%d %s' % (seq, name), 7) + ' ', fg=250)
            + paint(pad(ip, 15) + ' ', fg=231)
            + paint(pad(state, 6), fg=col, bold=not missing))
    return pad(fit(line, W), W)


def pod_lines(st, W, level):
    pods = st.get('pods') or []
    slots = [_prefill_slot(pods, 0), _prefill_slot(pods, 1)]
    if level >= 5:
        return [pod_row(p, st, W, i + 1) for i, p in enumerate(slots)]
    compact = level >= 3
    cols = 2 if W >= 70 else 1
    cw_ = max(27, (W - 2 * cols) // cols)
    cards = [pod_card(p, st, cw_, compact, i + 1) for i, p in enumerate(slots)]
    rows = []
    for i in range(0, len(cards), cols):
        group = cards[i:i + cols]
        while len(group) < cols:
            group.append([' ' * cw_ for _ in range(len(cards[0]))])
        rows += hjoin(group, gap=1)
    out = []
    for x in rows:
        if W >= 70 and vwidth(x) < W:
            x = ' ' + x
        out.append(pad(x, W))
    return out


def hit_txt(m):
    """Text for the matched-token count; supports both '12288' and '12288/13149' forms"""
    if isinstance(m, str) and '/' in m:
        m = m.split('/')[0]
    if m in (None, 'None', '-', ''):
        return T('命中 -', 'hit -')
    return T('命中 %s token', 'hit %s tokens') % m


def session1_lines(st, W, level):
    """Warm-up rounds (session 1, multi-turn); the header marks the current phase"""
    ph = st.get('phase', 0)
    head = paint(T(' 预热轮 · 会话1', ' Warm-up · Session 1'), fg=51, bold=True)
    if ph < 1:
        head += paint(T(' · 待开始', ' · pending'), fg=240)
    elif ph == 1:
        head += paint(T(' ▶▶ 进行中', ' ▶▶ running'), fg=226, bold=True)
    else:
        head += paint(T(' ✓ 完成', ' ✓ done'), fg=46)
    rows = [head]
    data = (st.get('s1_rows') or [])[1:]   # the first warm-up round is hidden; start from round 2
    n = len(data) if level <= 0 else (2 if level == 1 else 1)
    for r in data[-n:]:
        pol = r.get('policy', '-')
        pcol = 51 if pol == 'kv_cache_affinity' else 226
        line1 = (paint(' %s ' % r.get('tag', T('轮?', 'T?')), fg=244)
                 + paint('→ %s ' % r.get('dn', '?'), fg=231, bold=True)
                 + paint('[%s]' % pol, fg=pcol))
        line2 = paint('    %s  TTFT=%s' % (hit_txt(r.get('matched')),
                                            r.get('ttft', '-')), fg=244)
        rows += [line1, line2]
    return rows


def session2_lines(st, W, level):
    """Main rounds (sessions 1+2 concurrent); the header marks the current phase"""
    ph = st.get('phase', 0)
    head = paint(T(' 正式轮 · 会话1+会话2', ' Main round · Session 1+2'), fg=213, bold=True)
    if ph < 3:
        head += paint(T(' · 待开始', ' · pending'), fg=240)
    elif ph == 3:
        head += paint(T(' ▶▶ 进行中', ' ▶▶ running'), fg=226, bold=True)
    else:
        head += paint(T(' ✓ 完成', ' ✓ done'), fg=46)
    rows = [head]
    data = st.get('pair_rows') or []
    n = len(data) if level <= 0 else (2 if level == 1 else 1)
    for pr in data[-n:]:
        p1 = pr.get('p1', '-')
        p2 = pr.get('p2', '-')
        tagw = max([vwidth(pr.get('tag', '')) for pr in data[-n:]] or [3])
        line1 = (paint(' ' + pad(pr.get('tag', T('轮?', 'T?')), tagw) + '  ', fg=244)
                 + paint(T('会话1 → %s ', 'Session 1 → %s ') % pr.get('a1', '?'), fg=231, bold=True)
                 + paint('[%s] %s' % (p1, hit_txt(pr.get('m1'))),
                         fg=51 if p1 == 'kv_cache_affinity' else 226)
                 + paint('  TTFT=%s' % pr.get('t1', '-'), fg=244))
        line2 = (paint(' ' * (tagw + 3), fg=244)
                 + paint(T('会话2 → %s ', 'Session 2 → %s ') % pr.get('a2', '?'), fg=231, bold=True)
                 + paint('[%s] %s' % (p2, hit_txt(pr.get('m2'))), fg=213)
                 + paint('  TTFT=%s' % pr.get('t2', '-'), fg=244))
        rows += [line1, line2]
    return rows


def verdict_lines(st, W):
    v1 = st.get('v1', T('待判定', 'pending'))
    c1 = 46 if '✓' in v1 else (196 if '✗' in v1 else 244)
    rows = [pad(paint(T(' 判定  ', ' Verdict  '), fg=244) + paint(T('亲和性 ', 'Affinity '), fg=244) + paint(v1, fg=c1, bold=True), W)]
    if st.get('verdict'):
        for x in wrap_plain(st['verdict'], max(8, W - 2)):
            rows.append(pad(paint(' ' + x, fg=244), W))
    return rows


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


def status_line(st, W):
    pods = st.get('pods') or []
    if W >= 100:
        left = ' %s  ·  model %s  ·  Prefill %d/8  ·  ' % (
            time.strftime('%Y-%m-%d %H:%M:%S'), MODEL_FULL, len(pods))
    else:
        left = ' %s  %s  P%d/8  ' % (time.strftime('%H:%M:%S'), MODEL_FULL, len(pods))
    if st.get('awaiting'):
        hint = (T('Enter 启动 · q 返回', 'Enter start · q back') if EMBEDDED else T('Enter 启动 · Ctrl-C 退出', 'Enter start · Ctrl-C quit'))
    else:
        hint = (T('q 返回', 'q back') if EMBEDDED else T('Ctrl-C 退出', 'Ctrl-C quit'))
    if vwidth(left) + vwidth(hint) > W:
        left = clip(left, max(0, W - vwidth(hint) - 2)).rstrip() + ' '
    return pad(paint(left, fg=244) + paint(hint, fg=51), W)


def _tl_base(level):
    return 7 if level <= 0 else (5 if level == 1 else (3 if level == 2 else 0))


def _tl_cap(H):
    return 6 if H < 45 else 8


def build_content(st, W, level, tl_n=None):
    inner = W - 2
    rows = [phase_line(st, inner)]
    note = st.get('note') or ''
    if callable(note):
        note = note()
    if note:
        rows.append(pad(paint(' ' + clip(note, max(0, inner - 1)), fg=244), inner))
    if st.get('awaiting'):
        btn = paint(T(' ▶ 启动亲和性调度 ', ' ▶ Start Affinity Demo '), rev=True, bold=True)
        rows.append(pad(btn + paint(T('  Enter / Space 开始', '  Enter / Space to start'), fg=244), inner))
    gap = [''] if level <= 3 else []
    if level >= 6:
        rows += pod_lines(st, inner, level)
        rows += verdict_lines(st, inner)
        tl = timeline_lines(st, inner, level, tl_n)
        if tl:
            rows.append(section_rule(T('事件流', 'Events'), inner))
            rows += tl
        return rows
    rows += gap
    rows.append(section_rule('Prefill Pod', inner))
    rows += pod_lines(st, inner, level)
    rows += gap
    rows.append(section_rule(T('会话', 'Sessions'), inner))
    rows.append(pad(paint(T(' 会话1 · 前缀A（多轮对话），会话2 · 前缀B（随机前缀）', ' Session 1 · prefix A (multi-turn), session 2 · prefix B (random)'), fg=244), inner))
    left = session1_lines(st, inner, level)
    right = session2_lines(st, inner, level)
    if W >= 110 and level <= 2:
        lw_ = max(vwidth(x) for x in left)
        rw_ = max(vwidth(x) for x in right)
        split = inner // 2
        if rw_ <= inner - split - 2:      # right column fits the right half → split at the midline
            rows += hjoin([[pad(x, split - 1) for x in left],
                           [pad(x, inner - split - 2) for x in right]], gap=2)
        elif lw_ + rw_ + 3 <= inner:      # otherwise size both columns to their content
            rows += hjoin([left, right], gap=3)
        else:                              # if they still do not fit, stack vertically
            rows += [pad(x, inner) for x in left + [''] + right]
    else:
        rows += [pad(x, inner) for x in left + [''] + right]
    rows += gap
    rows += verdict_lines(st, inner)
    tl = timeline_lines(st, inner, level, tl_n)
    if tl:
        rows += gap
        rows.append(section_rule(T('事件流', 'Events'), inner))
        rows += tl
    return rows


def render_frame(st, W, H):
    cap = _tl_cap(H)
    target = max(9, H - 3)       # leave room above and below; the status bar sits at the bottom
    chosen = None
    for level in range(0, 10):
        base = _tl_base(level)
        tl_n = min(cap, base) if base > 0 else 0
        content = build_content(st, W, level, tl_n)
        lines = box(T('亲和性调度 · KV Cache 复用', 'Affinity Scheduling · KV Cache Reuse'), content, W)
        if len(lines) + 1 <= target:
            chosen = (content, level, lines)
            break
    if chosen is None:
        content = build_content(st, W, 9, 0)
        lines = box(T('亲和性调度 · KV Cache 复用', 'Affinity Scheduling · KV Cache Reuse'), content, W)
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


def draw(st, start_t):
    st['elapsed'] = int(time.time() - start_t)
    W, H, left = term_size()
    lines = render_frame(st, W, H)
    if left:
        lines = [' ' * left + x for x in lines]
    body = '\n'.join(x + '\033[K' for x in lines)
    sys.stdout.write('\033[H' + body + '\033[J')
    sys.stdout.flush()

# ---------------- Events and output ----------------
timeline = []

def ev(msg):
    timeline.append((time.strftime('%H:%M:%S'), msg))
    with open(REPORT, 'a') as f:
        f.write(f'{timeline[-1][0]} {msg}\n')

# ---------------- Basic utilities ----------------
def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.stdout, p.stderr
    except Exception as e:
        return '', str(e)

def curl_text(url, timeout=4):
    try:
        return ureq.urlopen(url, timeout=timeout).read().decode()
    except Exception:
        return ''

ENG_UP = {}   # pod -> (restartCount, engine ready)

def engine_up(name, ip, rc):
    """Real readiness signal: the instance metrics endpoint podIP:10000/metrics is reachable
    (the vLLM api-server serves only after engine init completes; 200 means the engine is usable)"""
    c = ENG_UP.get(name)
    if c and c[0] == rc and c[1]:
        return True
    up = bool(ip) and bool(curl_text('http://%s:%d/metrics' % (ip, ENGINE_METRICS_PORT), 2))
    ENG_UP[name] = (rc, up)
    return up

def cond_url():
    if not _COND_IP['ip']:
        so, _ = run(['kubectl', 'get', 'svc', '-n', NS, CONDUCTOR_SVC,
                     '-o', 'jsonpath={.spec.clusterIP}'], 20)
        _COND_IP['ip'] = (so or '').strip()
    return f'http://{_COND_IP["ip"]}:{CONDUCTOR_PORT}'

def get_prefill_pods():
    so, _ = run(['kubectl', 'get', 'pods', '-n', NS, '-o', 'json'], 30)
    try:
        items = json.loads(so)['items']
    except Exception:
        return []
    pods = []
    for it in items:
        name = it.get('metadata', {}).get('name', '')
        cs = it.get('status', {}).get('containerStatuses') or []
        if re.match(r'vllm-0-prefill-\d+-\d+$', name) and \
                it.get('status', {}).get('phase') == 'Running' and \
                all(c.get('ready') for c in cs):
            rc = cs[0].get('restartCount', 0) if cs else 0
            ip = it.get('status', {}).get('podIP', '')
            pods.append(dict(name=name, ip=ip,
                             ready=engine_up(name, ip, rc)))
    return sorted(pods, key=lambda p: p['name'])

def cr_min(replicas):
    so, se = run(['kubectl', 'patch', INFERENCESET_CRD, INFERENCESET_NAME, '-n', NS,
                  '--type', 'json', '-p',
                  json.dumps([{'op': 'replace',
                               'path': '/spec/template/roles/3/scalingPolicy/spec/minReplicas',
                               'value': replicas},
                              {'op': 'replace',
                               'path': '/spec/template/roles/4/scalingPolicy/spec/minReplicas',
                               'value': replicas}])], 60)
    if replicas == 2:
        ev('CR scalingPolicy.minReplicas: 2')

def gen_text(ntok, seed):
    rng = random.Random(seed)
    words = []
    while sum(len(w) + 1 for w in words) < ntok * 4:
        words.append(''.join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 9))))
    return ' '.join(words)

def chat(url, model, prompt, max_tokens=32):
    body = json.dumps(dict(model=model, prompt=prompt, max_tokens=max_tokens, stream=True)).encode()
    t0 = time.time()
    ttft, err = None, None
    try:
        resp = ureq.urlopen(ureq.Request(url, data=body, headers={'Content-Type': 'application/json'}), timeout=300)
        for raw in resp:
            line = raw.decode('utf-8', 'ignore').strip()
            if line.startswith('data:'):
                if ttft is None and '[DONE]' not in line:
                    ttft = (time.time() - t0) * 1000
                if '[DONE]' in line:
                    break
    except Exception as e:
        if ttft is None:
            err = str(e)
    return ttft, err

def sched_lines(since_dt):
    ts = (since_dt.strftime('%Y-%m-%dT%H:%M:%S.') + f'{since_dt.microsecond // 1000:03d}Z')
    so, _ = run(['kubectl', 'logs', '-n', NS, 'deploy/' + COORDINATOR_DEPLOY, '--since-time', ts], 30)
    lines = []
    for line in (so or '').splitlines():
        if 'scheduled role=prefill' not in line:
            continue
        def g(k, ln=line):
            m = re.search(k + r'=([^ ]+)', ln)
            return m.group(1) if m else None
        d = dict(policy=g('policy'), matched=g('matched'), input=g('input_tokens'),
                 load=g('load'), committed=g('committed'), score=g('score'),
                 proposed=g('proposed'))
        if d['matched'] and d['matched'] != 'None' and d['matched'].isdigit() \
                and d['input'] and d['input'].isdigit() and int(d['input']) > 0:
            d['rate'] = int(d['matched']) / int(d['input'])
        else:
            d['rate'] = None
        lines.append(d)
    return lines

def cond_workers():
    try:
        return json.loads(curl_text(cond_url() + '/workers') or '{}')
    except Exception:
        return {}

def prop2pod(proposed, pods):
    try:
        idx = int((proposed or '').split('-')[0])
    except Exception:
        return None
    key = (len(pods), tuple(p['name'] for p in pods))
    if _INST['key'] != key or idx not in _INST['map']:
        m = {}
        ip2name = {p.get('ip'): p['name'] for p in pods if p.get('ip')}
        j = cond_workers()
        def walk(o):
            if isinstance(o, dict):
                iid = o.get('instance_id') or o.get('instanceId')
                mm = re.search(r'(\d+)\s*$', str(iid)) if iid else None
                if mm:
                    for ip in re.findall(r'tcp://([\d.]+):', json.dumps(o)):
                        if ip in ip2name:
                            m[int(mm.group(1))] = ip2name[ip]
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
        walk(j)
        if m:
            _INST['key'] = key
            _INST['map'] = m
    if _INST['map']:
        return _INST['map'].get(idx)
    return pods[idx - 1]['name'] if 1 <= idx <= len(pods) else None

def fmt_sl(sl, pods):
    if not sl:
        return T('无调度日志', 'no schedule log')
    inst = alias(prop2pod(sl.get('proposed'), pods) or T('未知实例', 'unknown instance'))
    r_ = sl.get('rate')
    return (f'{inst}[{sl.get("policy")}]'
            + (T(' 命中率=%.1f%%', ' hit rate=%.1f%%') % (r_ * 100) if r_ is not None else ''))

# ---------------- Phase helpers ----------------
def send(url, model, prompt, max_tokens, res, key):
    ttft, err = chat(url, model, prompt, max_tokens)
    res[key] = dict(ttft=ttft, err=err)

def canary(url, model, prompt, pods, tries=4):
    """Silent affinity link check: a same-prefix request should get kv_cache_affinity
    with matched>0; on failure wait 30s and retry"""
    for k in range(tries):
        since = datetime.datetime.utcnow()
        chat(url, model, prompt, 8)
        time.sleep(0.6)
        lines = session_lines(sched_lines(since))
        sl = lines[-1] if lines else None
        if sl and sl.get('policy') == 'kv_cache_affinity' \
                and sl.get('matched', 'None') not in (None, 'None') and sl['matched'].isdigit() \
                and int(sl['matched']) > 0:
            return True
        ev(T('链路自检第%d次未通过,等30s重试',
             'Link check attempt %d failed; retry in 30s') % (k + 1))
        time.sleep(30)
    return False

def row_of(sl, pods, tag, ttft):
    inst = prop2pod(sl.get('proposed'), pods) if sl else '未知'
    m = (sl or {}).get('matched')
    r_ = (sl or {}).get('rate')
    return dict(tag=tag, inst=inst or T('未知', 'unknown'), dn=alias(inst or T('未知', 'unknown')),
                policy=(sl or {}).get('policy') or '-',
                matched=m or 'None', inp=(sl or {}).get('input') or '-',
                rate=(f'{r_*100:.1f}%' if r_ is not None else '-'),
                ttft=(f'{ttft:.0f}ms' if ttft else '-'))

def session_lines(lines, min_input=12600):
    """Session schedule rows (>= min_input); also drops bare prefix rows with no suffix
    (~12.0k, a fallback guard)"""
    return [l for l in lines
            if l.get('input') and l['input'].isdigit() and int(l['input']) >= min_input]

def npu_poll(st, stop_ev):
    """Sample npu-smi (AICore%/HBM%) inside each prefill container via kubectl exec every 3s"""
    while not stop_ev.is_set():
        for p in st['pods']:
            so, _ = run(['kubectl', 'exec', '-n', NS, p['name'], '--', 'npu-smi', 'info'], 15)
            utils, hbms = [], []
            for m in re.finditer(r'NA\s*\|\s*(\d+)\s+(\d+)\s*/\s*(\d+)\s+(\d+)\s*/\s*(\d+)', so or ''):
                utils.append(int(m.group(1)))
                if int(m.group(5)) > 0:
                    hbms.append(int(m.group(4)) / int(m.group(5)) * 100)
            if utils:
                st['npu'][p['name']] = (sum(utils) // len(utils),
                                        int(sum(hbms) / len(hbms)) if hbms else 0)
        stop_ev.wait(3.0)

# ---------------- Ready state and start switch ----------------
def base_state(tl=None):
    return dict(phase=0, awaiting=True, note=lambda: IDLE_NOTE, pods=[],
                cond_reg=[0, 2, []], holder=None, s1_rows=[],
                s2_note=lambda: T('待生成', 'To be generated'), pair_rows=[], sum1={}, sum2={},
                route_sum='', npu={},
                v1=T('待判定', 'pending'), verdict='', elapsed=0,
                timeline=tl if tl is not None else [])


def fixture_state():
    st = base_state([])
    p0 = dict(name='vllm-0-prefill-0-0', ip='10.0.0.11')
    p1 = dict(name='vllm-0-prefill-1-0', ip='10.0.0.15')
    st.update(awaiting=False, phase=3, elapsed=95,
              note=lambda: T('并发分流 轮3/3 · 持有者 P-0', 'Routing round 3/3 · holder P-0'),
              pods=[p0, p1],
              npu={p0['name']: (78, 58), p1['name']: (42, 31)},
              holder=p0['name'], cond_reg=[2, 2, ['0', '1']],
              bg=dict(on=True, sent=120, target=p0['name']),
              s1_rows=[
                  dict(tag=T('轮1', 'R1'), dn='P-0', policy='kv_cache_affinity',
                       matched='12288', inp='13149', rate='93.5%', ttft='420ms'),
                  dict(tag=T('轮2', 'R2'), dn='P-0', policy='kv_cache_affinity',
                       matched='12288', inp='13149', rate='93.5%', ttft='410ms'),
                  dict(tag=T('轮3', 'R3'), dn='P-0', policy='kv_cache_affinity',
                       matched='12288', inp='13149', rate='93.5%', ttft='415ms'),
              ],
              pair_rows=[
                  dict(tag=T('轮1', 'R1'), a1='P-0', p1='kv_cache_affinity', m1='12288', r1='93.5%',
                       t1='420ms', a2='P-1', p2='load_balance', m2='None', t2='380ms'),
                  dict(tag=T('轮2', 'R2'), a1='P-0', p1='kv_cache_affinity', m1='12288', r1='93.5%',
                       t1='410ms', a2='P-1', p2='load_balance', m2='None', t2='390ms'),
                  dict(tag=T('轮3', 'R3'), a1='P-0', p1='kv_cache_affinity', m1='12288', r1='93.5%',
                       t1='415ms', a2='P-1', p2='load_balance', m2='None', t2='385ms'),
              ],
              v1='3/3 ✓',
              verdict=T('亲和性生效：会话1 持续命中持有实例，会话2 分流到空闲实例', 'Affinity works: session 1 keeps hitting its holder; session 2 is routed to an idle instance'))
    st['timeline'] = [
        ('14:31:02', T('会话1 轮1 → P-0 [kv_cache_affinity] 93% TTFT=420ms', 'Session 1 round 1 → P-0 [kv_cache_affinity] 93% TTFT=420ms')),
        ('14:31:08', T('会话2 轮1 → P-1 [load_balance] TTFT=380ms', 'Session 2 round 1 → P-1 [load_balance] TTFT=380ms')),
        ('14:31:20', T('会话1 轮2 → P-0 [kv_cache_affinity] 93% TTFT=410ms', 'Session 1 round 2 → P-0 [kv_cache_affinity] 93% TTFT=410ms')),
        ('14:31:26', T('会话2 轮2 → P-1 [load_balance] TTFT=390ms', 'Session 2 round 2 → P-1 [load_balance] TTFT=390ms')),
    ]
    return st


def run_check():
    sizes = [(60, 24), (80, 30), (118, 40), (160, 50), (118, 24), (80, 20)]
    cases = [('idle', base_state([])), ('full', fixture_state())]
    bad = 0
    for name, st in cases:
        for W, H in sizes:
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
                print('FAIL %-5s %3dx%-3d  %s' % (name, W, H, '; '.join(issues)))
            else:
                print('OK   %-5s %3dx%-3d  lines=%d' % (name, W, H, len(lines)))
    print('检查完成: %d 组, 失败 %d 组' % (len(cases) * len(sizes), bad))
    return 0 if bad == 0 else 1


def wait_start(st, start_t):
    """After entering the UI, stay in the ready state; the run really starts on Enter/Space"""
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd) if (termios and not EMBEDDED) else None
    if termios and not EMBEDDED:
        tty.setcbreak(fd)
    try:
        pods = get_prefill_pods()
        st['pods'] = pods
        if pods:
            j = cond_workers()
            ips = set(re.findall(r'tcp://([\d.]+):', json.dumps(j)))
            ids = sorted(set(re.findall(r'vllm-prefill-(\d+)', json.dumps(j))))
            want = {p['ip'] for p in pods if p.get('ready')}
            st['cond_reg'] = [len(want & ips), len(want), ids]
        st['note'] = lambda: IDLE_NOTE
        while True:
            draw(st, start_t)
            if termios:
                r, _, _ = select.select([fd], [], [], 2.0)
                if not r:
                    st['pods'] = get_prefill_pods() or st['pods']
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
    global COLOR_ON, OVERRIDE_W, OVERRIDE_H, EMBEDDED, LANG
    ap = argparse.ArgumentParser()
    ap.add_argument('--lang', choices=['en', 'zh'], default='en')
    ap.add_argument('--url', default=DEF_URL)
    ap.add_argument('--model', default=MODEL_ID)
    ap.add_argument('--prefix-tokens', type=int, default=6000)
    ap.add_argument('--suffix-tokens', type=int, default=512)
    ap.add_argument('--turns', type=int, default=4, help='阶段1 会话1 多轮数')
    ap.add_argument('--rounds', type=int, default=5, help='阶段3 并发轮数')
    ap.add_argument('--max-tokens', type=int, default=32)
    ap.add_argument('--snapshot', action='store_true', help='仅渲染一帧后退出')
    ap.add_argument('--fixture', action='store_true', help='--snapshot 渲染完整样例')
    ap.add_argument('--check', action='store_true', help='多尺寸渲染自检')
    ap.add_argument('--embedded', action='store_true', help='由 main.py 同屏嵌入调用')
    ap.add_argument('--width', type=int, default=0)
    ap.add_argument('--height', type=int, default=0)
    ap.add_argument('--no-color', action='store_true')
    a = ap.parse_args()

    COLOR_ON = (not a.no_color) and os.environ.get('NO_COLOR') is None
    OVERRIDE_W, OVERRIDE_H = a.width, a.height
    EMBEDDED = a.embedded
    LANG = a.lang

    if a.check:
        return run_check()
    if a.fixture and not a.snapshot:
        print('--fixture 仅用于 --snapshot / --check', file=sys.stderr)
        return 2

    if a.snapshot:
        if a.fixture:
            st = fixture_state()
        else:
            st = base_state([])
            st['pods'] = get_prefill_pods()
            st['elapsed'] = 0
        W, H, left = term_size()
        lines = render_frame(st, W, H)
        if left:
            lines = [' ' * left + x for x in lines]
        sys.stdout.write('\n'.join(lines) + '\n')
        return

    if not sys.stdin.isatty():
        print('需要交互终端；可用 --snapshot 预览界面。', file=sys.stderr)
        return

    old = None
    if not EMBEDDED:
        if termios is None:
            print('当前平台不支持交互终端；可用 --snapshot 预览界面。', file=sys.stderr)
            return
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        tty.setcbreak(fd)
        sys.stdout.write('\033[?1049h\033[?25l\033[2J')
        sys.stdout.flush()
    start = time.time()
    st = base_state(timeline)
    cr_changed = False
    try:
        if not wait_start(st, start):
            return
        st['awaiting'] = False
        start = time.time()
        ev(T('开始: 会话1多轮预热,生成会话2,并发分流', 'Start: session-1 warm-up, create session 2, then concurrent routing'))
        # ---- Phase 0: environment self-check ----
        cr_min(2)
        cr_changed = True
        t0 = time.time()
        pods = []
        while time.time() - t0 < 600:
            st['note'] = lambda: T('等待 2 个 prefill 实例就绪(%ds)',
                                   'Waiting for 2 prefill instances (%ds)') % (time.time() - t0)
            pods = get_prefill_pods()
            st['pods'] = pods
            draw(st, start)
            if len([p for p in pods if p.get('ready')]) >= 2:
                break
            time.sleep(TICK)
        pods = [p for p in pods if p.get('ready')]
        if len(pods) < 2:
            ev(T('环境自检失败: 无 2 个就绪 prefill 实例,退出', 'Self-check failed: fewer than 2 ready prefill instances; exiting'))
            return
        ev(T('2 个 prefill 实例就绪: %s', '2 prefill instances ready: %s') % (
            [alias(p["name"]) for p in pods],))

        # ---- NPU sampling thread (AICore/HBM) ----
        npu_stop = threading.Event()
        threading.Thread(target=npu_poll, args=(st, npu_stop), daemon=True).start()
        ev(T('NPU 采样线程启动: 每3s', 'NPU sampling thread started: every 3s'))

        # ---- Phase 1: warm-up (including the conductor registration wait) ----
        st['phase'] = 1
        run_seed = int(time.time()) % 10**8
        ev(T('每次运行随机生成前缀', 'Random prefixes generated for this run'))
        P_A = gen_text(a.prefix_tokens, seed=run_seed)
        S_A = gen_text(a.suffix_tokens, seed=run_seed + 1)
        t0 = time.time()
        while time.time() - t0 < 300:
            j = cond_workers()
            ips = set(re.findall(r'tcp://([\d.]+):', json.dumps(j)))
            ids = sorted(set(re.findall(r'vllm-prefill-(\d+)', json.dumps(j))))
            want = {p['ip'] for p in pods if p.get('ready')}
            st['cond_reg'] = [len(want & ips), len(want), ids]
            st['note'] = lambda: T(
                '等待 conductor 注册 %d/%d(%ds)',
                'Waiting for conductor registration %d/%d (%ds)') % (
                st["cond_reg"][0], st["cond_reg"][1], time.time() - t0)
            draw(st, start)
            if want <= ips:
                break
            time.sleep(TICK)
        ev(T('conductor 注册齐备: instances=%s',
             'Conductor registration complete: instances=%s') % (st["cond_reg"][2],))
        st['note'] = lambda: T('会话1 多轮预热', 'Session 1 multi-turn warm-up')
        draw(st, start)

        s1_rows, hist = [], {}
        pre_ok = 0
        for i in range(a.turns):
            since = datetime.datetime.utcnow()
            ttft, err = chat(a.url, a.model, P_A + ' ' + S_A + f' s1t{i}', a.max_tokens)
            time.sleep(0.6)
            sl = session_lines(sched_lines(since))
            sl = sl[0] if sl else None
            row = row_of(sl, pods, T('轮%d', 'R%d') % (i + 1), ttft)
            s1_rows.append(row)
            st['s1_rows'] = s1_rows
            hist[row['inst']] = hist.get(row['inst'], 0) + 1
            ok = row['inst'] and sl and sl.get('policy') == 'kv_cache_affinity' \
                and (sl.get('matched') or 'None') != 'None' and sl['matched'].isdigit() \
                and int(sl['matched']) > 0
            ev(T('会话1轮%d: %s  TTFT=%s', 'Session-1 round %d: %s  TTFT=%s') % (
                i + 1, fmt_sl(sl, pods), row["ttft"])
               + (T('  错误:%s', '  error:%s') % err if err else ''))
            if i > 0 and ok:
                pre_ok += 1
            draw(st, start)
        holder = max(hist, key=hist.get)
        st['holder'] = holder
        ev(T('阶段1完成: 持有者▶▶ %s  预热轮亲和=%d/%d',
             'Phase 1 done: holder ▶▶ %s  warm-up affinity=%d/%d') % (
            alias(holder), pre_ok, a.turns - 1))
        draw(st, start)

        # ---- Phase 2: create session 2 + silent link check ----
        st['phase'] = 2
        st['note'] = lambda: T('生成会话2 前缀 + 链路自检', 'Generate session-2 prefix + link check')
        st['s2_note'] = lambda: T('前缀生成中…', 'Generating prefix…')
        draw(st, start)
        S_B = gen_text(a.suffix_tokens, seed=run_seed + 2)
        PB = [gen_text(a.prefix_tokens, seed=run_seed + 100000 + r) for r in range(a.rounds)]
        st['s2_note'] = lambda: T('%d 个独立随机新前缀已就绪', '%d new random prefixes ready') % a.rounds
        draw(st, start)
        if not canary(a.url, a.model, P_A + ' ' + S_A + ' canary', pods):
            ev(T('链路自检未恢复,终止', 'Link check did not recover; aborted'))
            st['verdict'] = T('✗ 链路自检失败,终止', '✗ Link check failed; aborted')
            draw(st, start)
            time.sleep(15)
            return
        ev(T('链路自检通过', 'Link check passed'))

        # ---- Phase 3: concurrent routing ----
        st['phase'] = 3
        pair_rows = []
        r1_ok = 0
        s1_input = P_A + ' ' + S_A               # session-1 base input (same as warm-up)
        for r in range(a.rounds):
            s1_input += ' ' + gen_text(512, seed=run_seed + 2000 + r)   # +512 tokens per round
            nu = st['npu'].get(holder)
            nu_txt = T('持有者AICore %d%%', 'holder AI core %d%%') % nu[0] if nu else ''
            st['note'] = lambda: T('并发分流 轮%d/%d  %s',
                                   'Routing round %d/%d  %s') % (
                r + 1, a.rounds, nu_txt)
            draw(st, start)
            res = {}
            since = datetime.datetime.utcnow()   # one window per round; filter input, then arrival
            t1 = threading.Thread(target=send,
                                  args=(a.url, a.model, s1_input + f' s1r{r}', a.max_tokens, res, 's1'))
            t2 = threading.Thread(target=send,
                                  args=(a.url, a.model, PB[r] + ' ' + S_B + f' s2r{r}', a.max_tokens, res, 's2'))
            t1.start()
            time.sleep(0.2)
            t2.start()
            t1.join()
            t2.join()
            time.sleep(0.8)
            sess = session_lines(sched_lines(since))
            sl1 = sess[0] if len(sess) >= 1 else None
            sl2 = sess[1] if len(sess) >= 2 else None
            if len(sess) != 2:
                ev(T('轮%d: 会话调度行数=%d,归属可能失准',
                     'Round %d: session schedule rows=%d; attribution may be off') % (
                    r + 1, len(sess)))
            row1 = row_of(sl1, pods, T('会话1(A)', 'S1(A)'), res['s1']['ttft'])
            row2 = row_of(sl2, pods, T('会话2(B)', 'S2(B)'), res['s2']['ttft'])
            i1, i2 = row1['inst'], row2['inst']
            m1 = row1['matched']
            p1, p2 = row1['policy'], row2['policy']
            ok1 = i1 == holder and p1 == 'kv_cache_affinity' \
                and m1 != 'None' and m1.isdigit() and int(m1) > 0
            if ok1:
                r1_ok += 1
            pair_rows.append(dict(tag=T('轮%d', 'R%d') % (r + 1), i1=i1, a1=alias(i1), p1=p1,
                                  m1=m1, r1=row1['rate'], t1=row1['ttft'],
                                  i2=i2, a2=alias(i2), p2=p2,
                                  m2=row2['matched'], t2=row2['ttft']))
            st['sum1'][i1] = st['sum1'].get(i1, 0) + 1
            st['sum2'][i2] = st['sum2'].get(i2, 0) + 1

            def _rs(s1m=dict(st['sum1']), s2m=dict(st['sum2'])):
                p1s = ', '.join(f'{alias(k)}×{v}' for k, v in s1m.items()) or '-'
                p2s = ', '.join(f'{alias(k)}×{v}' for k, v in s2m.items()) or '-'
                return T('会话1 ▶▶ %s   会话2 ▶▶ %s', 'Session 1 ▶▶ %s   Session 2 ▶▶ %s') % (p1s, p2s)
            st['route_sum'] = _rs
            st['pair_rows'] = pair_rows
            st['v1'] = f'{r1_ok}/{a.rounds} ' + ('✓' if r1_ok == a.rounds else ('…' if r1_ok == 0 else '?'))
            ev(T('轮%d: 会话1▶▶%s[%s]  会话2▶▶%s[%s]',
                 'Round %d: session 1 ▶▶ %s[%s]  session 2 ▶▶ %s[%s]') % (
                r + 1, alias(i1), p1, alias(i2), p2))
            draw(st, start)

        # ---- Phase 4: summary ----
        st['phase'] = 4
        v1 = '✓' if r1_ok == a.rounds else '✗'
        st['v1'] = f'{r1_ok}/{a.rounds} {v1}'
        if v1 == '✓':
            st['verdict'] = T('✓ 会话1亲和路由至持有实例,亲和性生效', '✓ Session 1 affinity-routed to its holder; affinity works')
        else:
            st['verdict'] = T('? 存在异常轮次,详见时间线', '? Some rounds were abnormal; see timeline')
        st['note'] = lambda: T('运行完成 — 结论已保存至 %s', 'Run complete — result saved to %s') % REPORT
        while True:                          # stay on the summary screen until Ctrl-C
            draw(st, start)
            time.sleep(TICK)
    except KeyboardInterrupt:
        ev(T('用户中断', 'Interrupted by user'))
    finally:
        try:
            npu_stop.set()                   # stop NPU sampling
        except NameError:
            pass
        if cr_changed:
            cr_min(1)
            ev(T('CR scalingPolicy.minReplicas 已恢复 1', 'CR scalingPolicy.minReplicas restored to 1'))
        if not EMBEDDED:
            if termios is not None and old is not None:
                termios.tcsetattr(fd, termios.TCSADRAIN, old)
            sys.stdout.write('\033[?25h\033[?1049l')
            sys.stdout.flush()
            print(T('已退出,事件与结论保存在 %s', 'Exited; events and result saved to %s') % REPORT)

if __name__ == '__main__':
    main()
