#!/usr/bin/env python3
"""runs_watch: live progress of the training runs, for a terminal split.

What is happening, in plain words:
  Every 20 seconds this reads the run logs in plausible43/logs (newest first) and prints, per run: whether it is
  running / done / failed / stopped, a progress bar through words and epochs with speed and time left, the score
  (P2 perplexity) after each epoch next to the reference, and how well the feedback synapses line up with the
  forward ones. It only reads the logs; it never touches the runs. Ctrl-C to quit.
"""
import os, re, sys, time

DIRS = [os.path.expanduser("~/hh-beauty/plausible43/logs")]
MAX_RUNS = 12
REFS = [(r"^FULL", "their exact copy 10.71 / 9.48 / 9.86, pass <= 9.95"), (r"", "exact copy 300k 17.67, pass <= 18.55")]
COL = {"running": "\033[36m", "done": "\033[32m", "failed": "\033[31m", "stopped": "\033[33m"}
DIM, BOLD, END = "\033[2m", "\033[1m", "\033[0m"


def parse(path):
    tag = os.path.basename(path)[:-4]
    with open(path, "r", errors="replace") as f:
        head = f.read(4096)
        size = os.path.getsize(path); f.seek(max(0, size - 262144)); body = f.read()
    m = re.search(r"'epochs': (\d+)", head) or re.search(r"x (\d+)ep", head)
    epochs = int(m.group(1)) if m else 1
    prog = re.findall(r"([\d,]+)/([\d,]+) words \(([\d,]+) w/s", body)
    done_w, tot_w, wps = (int(x.replace(",", "")) for x in prog[-1]) if prog else (0, 0, 0)
    scores = [float(x) for x in re.findall(r"\[ep \d+\][^\n]*P2 PPL=([\d.]+)", body)] + \
             [float(x) for x in re.findall(r"P2_HH ALONE[^\n]*PPL=([\d.]+)", body)]
    al = []
    for key, name in (("cos_all", "readout"), ("cos_Wb", "basal"), ("cos_Wa", "apical")):
        v = re.findall(r"'%s': ([\d.-]+)" % key, body)
        if v: al.append(f"{name} {v[-1]}")
    onl = [(float(a), float(b)) for a, b in re.findall(r"\[online\][^\n]*ppl ([\d.]+) top1 ([\d.]+)%", body)]
    age = (time.time() - os.path.getmtime(path)) / 60
    if re.search(r"Traceback|TIMEOUT|Error:", body): st = "failed"
    elif len(scores) >= epochs: st = "done"
    elif age > 15: st = "stopped"
    else: st = "running"
    frac = min(1.0, (len(scores) + (min(1.0, done_w / tot_w) if tot_w and len(scores) < epochs else 0)) / epochs)
    left = ((tot_w - done_w if done_w < tot_w else 0) + max(0, epochs - len(scores) - 1) * tot_w) / wps / 60 if wps and st == "running" else 0
    ref = next(r for p, r in REFS if re.search(p, tag))
    return dict(tag=tag, st=st, epochs=epochs, ep=len(scores), done=done_w, tot=tot_w, wps=wps, frac=frac, left=left,
                scores=scores, al=" · ".join(al), ref=ref, mtime=os.path.getmtime(path), onl=onl)


def spark(vals, n):
    vals = vals[-n:]
    if not vals: return ""
    import math
    lv = [math.log(v) for v in vals]; lo, hi = min(lv), max(lv)
    bars = "▁▂▃▄▅▆▇█"
    return "".join(bars[0 if hi == lo else int((x - lo) / (hi - lo) * 7)] for x in lv)


def fmt_min(m):
    return f"{int(m // 60)}h{int(m % 60):02d}m" if m >= 60 else f"{int(round(m))}m"


def draw():
    files = [os.path.join(d, f) for d in DIRS if os.path.isdir(d) for f in os.listdir(d) if f.endswith(".log") and not f.startswith("queue")]
    runs = [parse(p) for p in sorted(files, key=os.path.getmtime, reverse=True)[:MAX_RUNS]]
    order = {"running": 0, "stopped": 1, "failed": 2, "done": 3}
    runs.sort(key=lambda r: (order[r["st"]], -r["mtime"]))
    width = max(40, min(100, os.get_terminal_size().columns if sys.stdout.isatty() else 80))
    out = [BOLD + "Training runs" + END + DIM + f"  ·  {time.strftime('%H:%M:%S')}  ·  {', '.join(DIRS)}" + END, ""]
    for r in runs:
        out.append(f"{COL[r['st']]}{BOLD}{r['st']:8s}{END} {r['tag']}")
        if r["st"] == "running":
            bw = width - 12; n = int(r["frac"] * bw)
            out.append(f"  [{'█' * n}{'·' * (bw - n)}] {int(r['frac'] * 100):3d}%")
            out.append(f"  epoch {min(r['ep'] + 1, r['epochs'])}/{r['epochs']} · {r['done']:,}/{r['tot']:,} words · {r['wps']:,} w/s · ~{fmt_min(r['left'])} left")
        sc = " / ".join(f"{s:.2f}" for s in r["scores"]) or "—"
        out.append(f"  P2 by epoch: {sc}  {DIM}({r['ref']}){END}")
        if r["onl"]:
            ppl, t1 = r["onl"][-1]
            out.append(f"  online (each word scored before learning it): ppl {ppl:.2f}  top1 {t1:.1f}%  {DIM}ppl trend{END} {spark([o[0] for o in r['onl']], width - 60)}")
        if r["al"]: out.append(f"  {DIM}alignment: {r['al']}{END}")
        out.append("")
    # redraw in place on the alternate screen: home, each line cleared to its end, then clear what is left below
    sys.stdout.write("\033[H" + "\n".join(l + "\033[K" for l in out) + "\n\033[J"); sys.stdout.flush()


if __name__ == "__main__":
    once = "--once" in sys.argv
    if once:
        draw(); sys.exit(0)
    sys.stdout.write("\033[?1049h\033[?25l")   # alternate screen (no scrollback piling up), hide cursor
    try:
        while True:
            draw(); time.sleep(5)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\033[?25h\033[?1049l"); sys.stdout.flush()
