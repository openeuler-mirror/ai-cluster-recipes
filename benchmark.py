#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Benchmark harness (TUI).
Pick input lengths and concurrency values, then run vllm bench serve for each
group in the cartesian product; output length is fixed at 128 with 10 prompts per
group; the results table shows TTFT / TPOT / end-to-end time.
"""
import argparse
import json
import os
import re
import select
import subprocess
import sys
import termios
import time
import tty
import unicodedata
from urllib import request as ureq

LANG = 'en'


def T(zh, en):
    return en if LANG == 'en' else zh


def status_label(s):
    if LANG != 'en':
        return s
    return {'完成': 'Done', '失败': 'Failed', '测试中': 'Running',
            '待测': 'Pending', '未选中': 'Unselected'}.get(s, s)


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
    'tokenizer_path',
    'model_id',
    'coordinator_host',
    'coordinator_port',
    'lengths',
    'batches',
    'output_length',
    'num_prompts',
    'benchmark_log_dir',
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
MODEL_ID = _CFG['model_id']
LENGTHS = _CFG['lengths']
BATCHES = _CFG['batches']
OUT_LEN = _CFG['output_length']
NUM_PROMPTS = _CFG['num_prompts']
LOG_DIR = _cfg_resolve(_CFG['benchmark_log_dir'])
STATE_PATH = os.path.join(LOG_DIR, 'last_results.json')
try:
    os.makedirs(LOG_DIR, exist_ok=True)
except OSError:
    pass
TICK = 0.3
MAX_W = 160
MIN_W = 60
COLOR_ON = True
OVERRIDE_W = 0
OVERRIDE_H = 0
EMBEDDED = False
ANSI_RE = re.compile(r'\x1b\[[0-9;]*m')

SEL_L = set()
SEL_B = set()
CURSOR = 0
RUNNING = False
DONE = False
ERROR = None
PROC = None
CUR_FH = None
CUR_KEY = None
CUR_LOG = None
QUEUE = []
RESULTS = {}
RUN_START = 0.0


# ---------------- Style primitives ----------------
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
    """Fall back to plain clipping when content is too wide, so lines never overflow"""
    if vwidth(s) <= w:
        return s
    return clip(ANSI_RE.sub('', s), w)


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
    return w, max(12, h), left


def fmt_ms(v):
    if v is None:
        return '-'
    return '%.0fms' % v if v < 1000 else '%.1fs' % (v / 1000.0)


# ---------------- State ----------------
def all_combos():
    return [(l, b) for l in LENGTHS for b in BATCHES]


def combos():
    return [(l, b) for l in LENGTHS if l in SEL_L for b in BATCHES if b in SEL_B]


def save_state():
    """Persist the current selection and results so the next launch can restore them"""
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        data = dict(sel_l=sorted(SEL_L), sel_b=sorted(SEL_B),
                    results={'%d_%d' % k: v for k, v in RESULTS.items()})
        with open(STATE_PATH, 'w') as f:
            json.dump(data, f, ensure_ascii=False)
    except Exception:
        pass


def load_state():
    global RESULTS, SEL_L, SEL_B
    try:
        with open(STATE_PATH) as f:
            data = json.load(f)
        sel_l = set(int(x) for x in (data.get('sel_l') or []))
        sel_b = set(int(x) for x in (data.get('sel_b') or []))
        results = {}
        for k, v in (data.get('results') or {}).items():
            l, b = k.split('_')
            results[(int(l), int(b))] = v
    except Exception:
        return False
    if not results:
        return False
    SEL_L, SEL_B, RESULTS = sel_l, sel_b, results
    return True


def toggle():
    global ERROR
    if CURSOR < len(LENGTHS):
        v = LENGTHS[CURSOR]
        SEL_L.discard(v) if v in SEL_L else SEL_L.add(v)
        ERROR = None
        save_state()
    elif CURSOR < len(LENGTHS) + len(BATCHES):
        v = BATCHES[CURSOR - len(LENGTHS)]
        SEL_B.discard(v) if v in SEL_B else SEL_B.add(v)
        ERROR = None
        save_state()
    else:
        start_run()


LAST_COL = {0: 0, 1: 0}   # keep the length/batch row column so the button row can return to it


def cursor_pos():
    if CURSOR < len(LENGTHS):
        return 0, CURSOR
    if CURSOR < len(LENGTHS) + len(BATCHES):
        return 1, CURSOR - len(LENGTHS)
    return 2, 0


def move(dr, dc):
    global CURSOR
    r, c = cursor_pos()
    if r < 2:
        LAST_COL[r] = c
    if dc and r < 2:
        n = len(LENGTHS) if r == 0 else len(BATCHES)
        c = (c + dc) % n
        LAST_COL[r] = c
        CURSOR = c if r == 0 else len(LENGTHS) + c
        return
    if dr:
        nr = max(0, min(2, r + dr))
        if nr == 2:
            CURSOR = len(LENGTHS) + len(BATCHES)
            return
        if r == 2:
            c = LAST_COL[nr]
        else:
            n = len(LENGTHS) if nr == 0 else len(BATCHES)
            c = min(c, n - 1)
            LAST_COL[nr] = c
        CURSOR = c if nr == 0 else len(LENGTHS) + c


def service_ok():
    try:
        txt = ureq.urlopen('http://%s:%d/v1/models' % (COORD_HOST, COORD_PORT), timeout=3).read().decode()
        return 'data' in txt
    except Exception:
        return False


def parse_log(path):
    try:
        txt = open(path, errors='ignore').read()
    except Exception:
        return dict(status='失败')

    def g(pat):
        m = re.search(pat, txt)
        return float(m.group(1)) if m else None

    ttft = g(r'Mean TTFT \(ms\):\s*([\d.]+)')
    tpot = g(r'Mean TPOT \(ms\):\s*([\d.]+)')
    e2e = g(r'Mean E2EL \(ms\):\s*([\d.]+)')
    if ttft is None or tpot is None:
        return dict(status='失败')
    if e2e is None:
        e2e = ttft + max(0, OUT_LEN - 1) * tpot
    return dict(ttft=ttft, tpot=tpot, e2e=e2e, status='完成')


def group_progress():
    """Parse tqdm progress from the tail of the current group's log; return (done, total)"""
    if not CUR_LOG:
        return None
    try:
        with open(CUR_LOG, 'rb') as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 4096))
            txt = f.read().decode('utf-8', 'ignore')
    except Exception:
        return None
    m = None
    for m in re.finditer(r'\|\s*(\d+)/(\d+)\s*\[', txt):
        pass
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def start_run():
    global RUNNING, DONE, ERROR, RESULTS, QUEUE, RUN_START
    if RUNNING:
        return
    keys = combos()
    if not keys:
        ERROR = T('请至少选择一个长度和一个并发', 'Select at least one length and one concurrency')
        return
    if not service_ok():
        ERROR = T('服务未启动，请先在主界面启动服务', 'Service not started; start it from the main screen')
        return
    ERROR = None
    DONE = False
    RUNNING = True
    RUN_START = time.time()
    RESULTS = {k: dict(status='待测') for k in keys}
    QUEUE = list(keys)
    start_next()


def start_next():
    global PROC, CUR_FH, CUR_KEY, CUR_LOG, RUNNING, DONE
    if not QUEUE:
        RUNNING = False
        DONE = True
        PROC = None
        CUR_KEY = None
        save_state()
        return
    key = QUEUE.pop(0)
    l, b = key
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        path = os.path.join(LOG_DIR, 'bench_%d_%d.log' % (l, b))
        fh = open(path, 'w')
    except Exception:
        RESULTS[key] = dict(status='失败')
        CUR_KEY = None
        start_next()
        return
    cmd = ['kubectl', 'exec', '-n', NS, PREFILL_POD, '--', 'bash', '-c',
           'HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 vllm bench serve --backend vllm --model %s '
           '--tokenizer %s --dataset-name random --random-input-len %d --random-output-len %d '
           '--num-prompts %d --max-concurrency %d --seed %d --host %s --port %d' % (
               MODEL_ID, TOK_PATH, l, OUT_LEN, NUM_PROMPTS, b,
               int(time.time() * 1000) % 1000000, COORD_HOST, COORD_PORT)]
    try:
        PROC = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
        CUR_FH, CUR_KEY, CUR_LOG = fh, key, path
        RESULTS[key] = dict(status='测试中')
    except Exception:
        try:
            fh.close()
        except Exception:
            pass
        RESULTS[key] = dict(status='失败')
        CUR_KEY = None
        start_next()


def poll():
    global PROC, CUR_FH, CUR_KEY, CUR_LOG
    if PROC is None or PROC.poll() is None:
        return
    try:
        if CUR_FH:
            CUR_FH.close()
    except Exception:
        pass
    RESULTS[CUR_KEY] = parse_log(CUR_LOG)
    save_state()
    PROC = None
    CUR_FH = None
    CUR_LOG = None
    CUR_KEY = None
    start_next()


def stop_bench():
    global PROC, CUR_FH, RUNNING
    if PROC is not None:
        try:
            if PROC.poll() is None:
                PROC.terminate()
        except Exception:
            pass
        try:
            PROC.wait(timeout=2)
        except Exception:
            pass
        PROC = None
    try:
        if CUR_FH:
            CUR_FH.close()
    except Exception:
        pass
    CUR_FH = None
    try:
        subprocess.run(['kubectl', 'exec', '-n', NS, PREFILL_POD, '--',
                        'pkill', '-f', 'vllm bench serve'], capture_output=True, timeout=5)
    except Exception:
        pass
    RUNNING = False


# ---------------- Rendering ----------------
def section_rule(label, width, fg=238):
    t = ' ' + label + ' '
    return paint(t, fg=250, bold=True) + paint('─' * max(0, width - vwidth(t)), fg=fg)


def progress_bar(frac, width):
    frac = max(0.0, min(1.0, frac))
    filled = int(round(frac * width))
    return '█' * filled + '░' * (width - filled)


def fmt_elapsed(sec):
    sec = int(max(0, sec))
    return '%02d:%02d' % (sec // 60, sec % 60)


def best_metrics():
    done = [r for k, r in RESULTS.items()
            if k[0] in SEL_L and k[1] in SEL_B and r.get('status') == '完成']

    def low(key):
        vals = [r[key] for r in done if r.get(key) is not None]
        return min(vals) if vals else None

    return low('ttft'), low('tpot'), low('e2e')


def metric_cell(v, best, w):
    if v is None:
        return paint(lpad('-', w - 2) + '  ', fg=244)
    is_best = best is not None and abs(v - best) < 1e-9
    return paint(lpad(fmt_ms(v), w - 2) + (' ✓' if is_best else '  '),
                 fg=(46 if is_best else 231), bold=is_best)


def render(W, H):
    LW, BW, TW, PW, EW, SW = 4, 4, 9, 9, 10, 6
    base = 1 + LW + BW + TW + PW + EW + SW
    step = min(12, max(0, W - base - 5) // 5)
    gw = [1 + step] * 5
    table_w = base + 5 * (1 + step)
    ml = max(0, (W - table_w) // 2)

    def put(line):
        line = fit(line, max(0, W - ml))
        return ' ' * ml + line + ' ' * max(0, W - ml - vwidth(line))

    block = [center(paint(T('Benchmark 测试 · 输入长度 × 并发', 'Benchmark · Input Length × Concurrency'), fg=51, bold=True), W)]
    block.append(' ' * W)

    block.append(pad(section_rule(T('选择', 'Select'), W), W))

    row = T(' 输入长度  ', ' Input length  ')
    for i, l in enumerate(LENGTHS):
        sel = l in SEL_L
        txt = '[✓]%d' % l if sel else '[ ]%d' % l
        if CURSOR == i:
            row += paint(' ' + txt + ' ', fg=51, bold=True, rev=True) + '  '
        else:
            row += paint(txt, fg=(231 if sel else 240), bold=sel) + '  '
    block.append(put(row))

    row = T(' 并发      ', ' Concurrency   ')
    for j, b in enumerate(BATCHES):
        i = len(LENGTHS) + j
        sel = b in SEL_B
        txt = '[✓]%d' % b if sel else '[ ]%d' % b
        if CURSOR == i:
            row += paint(' ' + txt + ' ', fg=51, bold=True, rev=True) + '  '
        else:
            row += paint(txt, fg=(231 if sel else 240), bold=sel) + '  '
    block.append(put(row))

    block.append(put(paint(T(' 输出固定 %d · 每组 %d 条 · 已选 %d 组', ' Output fixed %d · %d reqs/group · %d selected') % (
        OUT_LEN, NUM_PROMPTS, len(combos())), fg=244)))
    block.append(' ' * W)

    block.append(pad(section_rule(T('进度', 'Progress'), W), W))
    if RUNNING:
        done_n = sum(1 for r in RESULTS.values() if r.get('status') in ('完成', '失败'))
        total = len(RESULTS) or 1
        barw = max(8, min(24, table_w - 30))
        line = (' ' + paint(progress_bar(done_n / float(total), barw), fg=51)
                + paint('  %d/%d' % (done_n, len(RESULTS)), fg=231, bold=True))
        cur = '  len=%s batch=%s' % (CUR_KEY[0], CUR_KEY[1]) if CUR_KEY else ''
        el = T('  已用 %s', '  elapsed %s') % fmt_elapsed(time.time() - RUN_START) if RUN_START else ''
        if vwidth(line + cur + el) <= table_w:
            line += paint(cur + el, fg=244)
        elif vwidth(line + cur) <= table_w:
            line += paint(cur, fg=244)
    else:
        focus = CURSOR == len(LENGTHS) + len(BATCHES)
        btn = paint(T('[ 开始测试 ]', '[ Start ]') if not DONE else T('[ 重新测试 ]', '[ Rerun ]'), fg=51, bold=True, rev=focus)
        if ERROR:
            msg, mc = ERROR, 196
        elif DONE:
            ok = sum(1 for r in RESULTS.values() if r.get('status') == '完成')
            bad = sum(1 for r in RESULTS.values() if r.get('status') == '失败')
            msg, mc = T('完成 %d 组 · 成功 %d · 失败 %d', 'Done %d · ok %d · fail %d') % (len(RESULTS), ok, bad), 46
        else:
            n = len(combos())
            msg, mc = (T('请选择输入长度和并发', 'Select input lengths and concurrency') if n == 0 else T('就绪 · %d 组', 'Ready · %d groups') % n), 244
        line = ' ' + btn + paint('  ' + msg, fg=mc)
    block.append(put(line))
    if RUNNING:
        gp = group_progress()
        gd, gt = gp if gp else (0, NUM_PROMPTS)
        barw2 = max(8, min(24, table_w - 22))
        block.append(put(T('  当前组 ', '  Current group ') + paint(progress_bar(gd / float(gt or 1), barw2), fg=51)
                         + paint('  %d/%d' % (gd, gt), fg=231, bold=True)))
    block.append(' ' * W)

    b_ttft, b_tpot, b_e2e = best_metrics()
    block.append(pad(section_rule(T('结果', 'Results'), W), W))

    header = (' ' + lpad(T('长度', 'Len'), LW) + ' ' * gw[0] + lpad(T('并发', 'Conc'), BW) + ' ' * gw[1]
              + lpad('TTFT', TW) + ' ' * gw[2] + lpad('TPOT', PW) + ' ' * gw[3]
              + lpad(T('端到端', 'E2E'), EW) + ' ' * gw[4] + pad(T('状态', 'Status'), SW))
    block.append(put(paint(header, fg=45, bold=True)))

    keys = all_combos()
    avail = max(0, H - 1)
    fixed = 12 + (1 if RUNNING else 0)
    extra = 1 if len(keys) > max(3, avail - fixed) else 0
    max_rows = max(3, avail - fixed - extra)
    start = 0
    if CUR_KEY in keys:
        idx = keys.index(CUR_KEY)
        start = max(0, min(idx - max_rows // 2, len(keys) - max_rows))
    view = keys[start:start + max_rows]
    for (l, b) in view:
        r = RESULTS.get((l, b), {})
        if l not in SEL_L or b not in SEL_B:
            row = (' ' + lpad(str(l), LW) + ' ' * gw[0] + lpad(str(b), BW) + ' ' * gw[1]
                   + lpad('-', TW - 2) + '  ' + ' ' * gw[2]
                   + lpad('-', PW - 2) + '  ' + ' ' * gw[3]
                   + lpad('-', EW - 2) + '  ' + ' ' * gw[4]
                   + pad(T('未选中', 'Unselected'), SW))
            block.append(put(paint(row, fg=240)))
            continue
        st = r.get('status', '待测')
        col = 46 if st == '完成' else (196 if st == '失败' else (226 if st == '测试中' else 244))
        row = (' ' + lpad(str(l), LW) + ' ' * gw[0] + lpad(str(b), BW) + ' ' * gw[1]
               + metric_cell(r.get('ttft'), b_ttft, TW) + ' ' * gw[2]
               + metric_cell(r.get('tpot'), b_tpot, PW) + ' ' * gw[3]
               + metric_cell(r.get('e2e'), b_e2e, EW) + ' ' * gw[4]
               + paint(pad(status_label(st), SW), fg=col, bold=(st in ('完成', '失败'))))
        block.append(put(row))
    if len(keys) > len(view):
        block.append(put(paint(T(' … 显示 %d-%d / %d 组', ' … showing %d-%d / %d') % (
            start + 1, start + len(view), len(keys)), fg=244)))

    if len(block) > avail:
        block = block[:avail]
    top = max(0, (avail - len(block)) // 2)
    bottom = max(0, avail - len(block) - top)
    hint = T(' ↑↓←→ 移动  Space/Enter 勾选  s 开始  q 中止',
             ' ↑↓←→ move  Space/Enter toggle  s start  q abort') if RUNNING else \
           T(' ↑↓←→ 移动  Space/Enter 勾选  s 开始  q 返回',
             ' ↑↓←→ move  Space/Enter toggle  s start  q back')
    return ([' ' * W] * top + block + [' ' * W] * bottom
            + [pad(paint(hint, fg=244), W)])


def fixture_results():
    global RESULTS
    RESULTS = {}
    for i, (l, b) in enumerate(all_combos()):
        if i < 3:
            ttft = 120 + i * 30
            tpot = 12 + i * 2
            RESULTS[(l, b)] = dict(ttft=ttft, tpot=tpot,
                                   e2e=ttft + (OUT_LEN - 1) * tpot, status='完成')
        elif i == 3:
            RESULTS[(l, b)] = dict(status='测试中')
        else:
            RESULTS[(l, b)] = dict(status='待测')


def run_check():
    global SEL_L, SEL_B
    bad = 0
    total = 0
    for mode in ('empty', 'all'):
        SEL_L = set(LENGTHS) if mode == 'all' else set()
        SEL_B = set(BATCHES) if mode == 'all' else set()
        fixture_results()
        for W, H in [(60, 20), (80, 24), (118, 40), (160, 50), (118, 24), (80, 20)]:
            total += 1
            lines = render(W, H)
            issues = []
            if len(lines) != H:
                issues.append('行数 %d != %d' % (len(lines), H))
            for i, ln in enumerate(lines):
                if vwidth(ln) != W:
                    issues.append('第 %d 行宽 %d != %d' % (i + 1, vwidth(ln), W))
                    break
            if issues:
                bad += 1
                print('FAIL %-5s %3dx%-3d  %s' % (mode, W, H, '; '.join(issues)))
            else:
                print('OK   %-5s %3dx%-3d  lines=%d' % (mode, W, H, len(lines)))
    print('检查完成: %d 组, 失败 %d 组' % (total, bad))
    return 0 if bad == 0 else 1


# ---------------- Keyboard and main loop ----------------
def read_key(fd, timeout):
    r, _, _ = select.select([fd], [], [], timeout)
    if not r:
        return None
    b = os.read(fd, 1)
    if not b:
        return None
    if b == b'\x1b':
        r2, _, _ = select.select([fd], [], [], 0.08)
        if not r2:
            return 'esc'
        if os.read(fd, 1) == b'[':
            r3, _, _ = select.select([fd], [], [], 0.08)
            if r3:
                return {b'A': 'up', b'B': 'down', b'C': 'right', b'D': 'left'}.get(os.read(fd, 1))
        return None
    ch = b.decode('utf-8', 'ignore')
    if ch in ('\r', '\n'):
        return 'enter'
    if ch == ' ':
        return 'space'
    if ch in ('q', 'Q'):
        return 'quit'
    if ch == 'k':
        return 'up'
    if ch == 'j':
        return 'down'
    if ch == 'h':
        return 'left'
    if ch == 'l':
        return 'right'
    if ch in ('s', 'S'):
        return 'start'
    return None


def main():
    global COLOR_ON, OVERRIDE_W, OVERRIDE_H, EMBEDDED, CURSOR, DONE, LANG
    ap = argparse.ArgumentParser()
    ap.add_argument('--snapshot', action='store_true')
    ap.add_argument('--lang', choices=['en', 'zh'], default='en')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--embedded', action='store_true')
    ap.add_argument('--no-color', action='store_true')
    ap.add_argument('--width', type=int, default=0)
    ap.add_argument('--height', type=int, default=0)
    a = ap.parse_args()
    COLOR_ON = (not a.no_color) and os.environ.get('NO_COLOR') is None
    OVERRIDE_W, OVERRIDE_H = a.width, a.height
    EMBEDDED = a.embedded
    LANG = a.lang

    if a.check:
        return run_check()

    if a.snapshot:
        fixture_results()
        W, H, left = term_size()
        lines = render(W, H)
        if left:
            lines = [' ' * left + x for x in lines]
        sys.stdout.write('\n'.join(lines) + '\n')
        return 0

    if not sys.stdin.isatty():
        print(T('需要交互终端；可用 --snapshot 预览界面。', 'Interactive terminal required; use --snapshot to preview.'), file=sys.stderr)
        return 1

    if load_state():
        DONE = True

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    if not EMBEDDED:
        sys.stdout.write('\033[?1049h\033[?25l\033[2J')
        sys.stdout.flush()
    tty.setcbreak(fd)
    try:
        while True:
            poll()
            W, H, left = term_size()
            lines = render(W, H)
            if left:
                lines = [' ' * left + x for x in lines]
            body = '\n'.join(ln + '\033[K' for ln in lines)
            sys.stdout.write('\033[H' + body + '\033[J')
            sys.stdout.flush()

            key = read_key(fd, TICK)
            if key is None:
                continue
            if key in ('quit', 'esc'):
                stop_bench()
                save_state()
                break
            if RUNNING:
                continue
            if key in ('up', 'k'):
                move(-1, 0)
            elif key in ('down', 'j'):
                move(1, 0)
            elif key in ('left', 'h'):
                move(0, -1)
            elif key in ('right', 'l'):
                move(0, 1)
            elif key in ('space', 'enter'):
                toggle()
            elif key == 'start':
                start_run()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        if not EMBEDDED:
            sys.stdout.write('\033[?25h\033[?1049l')
            sys.stdout.flush()
    return 0


if __name__ == '__main__':
    sys.exit(main())
