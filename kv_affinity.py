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

