"""WHAT IS HAPPENING: score the Phase 3a arms against the pre-registered bars (docs/SPEC_phase3a_silent_words.md), paired vs the
same-batch control: gain >= 0.03 nats with 95% CI excluding 0; silent-target share must fall; Top-1 must not drop > 0.3 points.
Also runaway checks: words spiking per step, peak score, training false-burst rate."""
import re, numpy as np
from harness.metrics import ppl_ci, diff_ci
def load(tag):
    f = np.load(f"runs/exp23_valid_{tag}_Full_(3Lam+Striatal+FEF).npz"); rs, pos, st, nll = f["rs"], f["pos"], f["stream"], f["nll"]
    R = np.maximum(rs[pos, 1:], 0); y = st[pos] - 1; tgt = R[np.arange(len(y)), y]; sc = rs[pos].copy(); sc[:, 0] = -1e9
    log = open(f"runs/p3a_{tag}.log").read(); m = re.search(r"Burst=([\d.]+)%/FP=([\d.]+)%", log)
    return dict(nll=nll, pos=pos, st=st, silent=(tgt <= 0).mean(), top1=(sc.argmax(1) == st[pos]).mean(), nact=np.median((R > 0).sum(1)),
                peak=np.median(R.max(1)), burst=m.group(1) if m else "?", fp=m.group(2) if m else "?")
c = load("ctrl"); sid = np.cumsum(np.r_[0, c["st"][:-1] == 1]); s = sid[c["pos"]]
for tag in ("ctrl", "A", "B135", "B185", "C30"):
    try: a = load(tag)
    except FileNotFoundError: print(f"{tag}: not run"); continue
    assert np.array_equal(a["pos"], c["pos"])
    p = ppl_ci(a["nll"], s); d = diff_ci(a["nll"], c["nll"], s); dt1 = (a["top1"] - c["top1"]) * 100
    ok = tag != "ctrl" and d[0] <= -0.03 and d[2] < 0 and a["silent"] < c["silent"] and dt1 >= -0.3
    print(f"{tag:5s} PPL {p[0]:.2f} | vs ctrl {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] | silent {a['silent'] * 100:4.1f}% | Top-1 {a['top1'] * 100:.2f}% "
          f"({dt1:+.2f}) | words spiking {a['nact']:.0f} | peak {a['peak']:.2f} | train burst {a['burst']}% FP {a['fp']}% | "
          f"{'PASS' if ok else ('-' if tag == 'ctrl' else 'fail')}")
