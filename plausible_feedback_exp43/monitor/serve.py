#!/usr/bin/env python3
"""serve: live training monitor for the plausible43 runs, at http://127.0.0.1:8767/ (this Mac only).

What is happening, in plain words:
  A tiny local web server. The page asks it every 10 s for the state of every run; the server answers by reading the
  run logs in plausible43/logs (read only - it never touches the runs) and pulling out progress, speed, the score
  after each epoch, the per-word online score, and feedback alignment over time.
"""
import http.server, json, os, re, socketserver, time

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(os.path.dirname(HERE), "logs")
REFS = [(r"^FULL", {"label": "their exact copy", "epochs": [10.71, 9.48, 9.86], "bar": 9.95}),
        (r"", {"label": "exact copy 300k", "epochs": [17.67], "bar": 18.55})]


def parse(path):
    tag = os.path.basename(path)[:-4]
    with open(path, "r", errors="replace") as f:
        text = f.read()
    m = re.search(r"'epochs': (\d+)", text[:4096]) or re.search(r"x (\d+)ep", text[:4096])
    epochs = int(m.group(1)) if m else 1
    online, align, ep_res = [], [], []
    offset = 0; total = 0; done = 0; wps = 0; elapsed = 0.0
    for line in text.splitlines():
        p = re.search(r"([\d,]+)/([\d,]+) words \(([\d,]+) w/s, ([\d.]+)s\)", line)
        if p:
            done, total, wps = (int(x.replace(",", "")) for x in p.groups()[:3]); elapsed = float(p.group(4)); continue
        o = re.search(r"\[online\] step \d+ words ([\d,]+): ppl ([\d.]+) top1 ([\d.]+)%", line)
        if o:
            online.append([offset + int(o.group(1).replace(",", "")), float(o.group(2)), float(o.group(3))]); continue
        a = re.search(r"\[align\] step (\d+)", line)
        if a:
            g = lambda k: (lambda r: float(r.group(1)) if r else None)(re.search(r"'%s': ([\d.-]+)" % k, line))
            align.append([offset + int(a.group(1)), g("cos_all"), g("cos_Wb"), g("cos_Wa")]); continue
        e = re.search(r"\[ep (\d+)\][^\n]*P2 PPL=([\d.]+) T1=([\d.]+)", line) or re.search(r"P2_HH ALONE[^\n]*T1=([\d.]+)%[^\n]*PPL=([\d.]+)", line)
        if e:
            if "P2_HH" in line: ep_res.append({"ppl": float(e.group(2)), "top1": float(e.group(1)), "words": offset + total})
            else: ep_res.append({"ppl": float(e.group(2)), "top1": float(e.group(3)), "words": offset + total})
            offset += total
    age = (time.time() - os.path.getmtime(path)) / 60
    if re.search(r"Traceback|TIMEOUT|Error:", text): st = "failed"
    elif len(ep_res) >= epochs: st = "done"
    elif age > 15: st = "stopped"
    else: st = "running"
    cur = min(1.0, done / total) if total and len(ep_res) < epochs else 0
    left = ((total - done if done < total else 0) + max(0, epochs - len(ep_res) - 1) * total) / wps / 60 if wps and st == "running" else 0
    ref = next(r for pat, r in REFS if re.search(pat, tag))
    return dict(tag=tag, status=st, epochs=epochs, epochsDone=len(ep_res), done=done, total=total, wps=wps,
                frac=min(1.0, (len(ep_res) + cur) / epochs), leftMin=left, epochRes=ep_res, online=online, align=align,
                ref=ref, mtime=os.path.getmtime(path), epochWords=total, ageMin=age)


def runs():
    files = [os.path.join(LOGS, f) for f in os.listdir(LOGS) if f.endswith(".log") and not f.startswith("queue")]
    out = [parse(p) for p in sorted(files, key=os.path.getmtime, reverse=True)]
    order = {"running": 0, "stopped": 1, "failed": 2, "done": 3}
    out.sort(key=lambda r: (order[r["status"]], -r["mtime"]))
    return out


class H(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k): super().__init__(*a, directory=HERE, **k)
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path.startswith("/api/runs"):
            body = json.dumps({"now": time.time(), "runs": runs()}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body); return
        if self.path in ("/", ""): self.path = "/monitor.html"
        return super().do_GET()


if __name__ == "__main__":
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer(("127.0.0.1", 8767), H) as s:
        print("monitor at http://127.0.0.1:8767/", flush=True); s.serve_forever()
