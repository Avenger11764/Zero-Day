import json, glob, html, os, re

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
EXPS = []
for f in sorted(glob.glob(os.path.join(DATA, "part*.json"))):
    EXPS += json.load(open(f, encoding="utf-8"))
EXPS.sort(key=lambda e: int(re.sub(r"\D", "", e["id"])))

VCOL = {"PASS":"#34d399","NEGATIVE":"#fb7185","CONTROL":"#60a5fa","PARTIAL":"#fbbf24",
        "BUG":"#c084fc","WITHDRAWN":"#f43f5e","AUDIT":"#94a3b8","INFRA":"#64748b"}

def esc(s): return html.escape(str(s), quote=False)
def num(e): return int(re.sub(r"\D", "", e["id"]))
def norm(v): return {"NEGATIVE CONTROL":"CONTROL"}.get(v.upper(), v.upper())
for e in EXPS: e["verdict"] = norm(e["verdict"])
BY = {e["id"]: e for e in EXPS}

def tease(t, n=2):
    """Keep it uncluttered: show only the first n sentences, hide the rest."""
    parts = re.split(r"(?<=[.!?])\s+", str(t).strip())
    if len(parts) <= n: return str(t).strip(), ""
    return " ".join(parts[:n]), " ".join(parts[n:])

# ---------------------------------------------------------------- hero visual
def axis_svg(e, big=False):
    """One dominant visual: where this experiment's score sits on 0->1,
    against chance (0.50) and against a perfect flow detector (0.5169)."""
    ba = e.get("before_after")
    botnet = "botnet" in json.dumps(e).lower()
    W, H = (900, 250) if big else (760, 210)
    L, R, T, B = 54, 26, 34, 40
    iw = W - L - R
    lo, hi = 0.30, 1.00
    X = lambda v: L + (v - lo) / (hi - lo) * iw
    o = [f'<svg class="axisvg" viewBox="0 0 {W} {H}" role="img" aria-label="score scale">',
         f'<defs><linearGradient id="gbar" x1="0" y1="0" x2="1" y2="0">'
         f'<stop offset="0%" stop-color="#1b2434"/><stop offset="100%" stop-color="#25344a"/>'
         f'</linearGradient></defs>']
    # track
    o.append(f'<rect x="{L}" y="{T+38}" width="{iw}" height="16" rx="8" fill="url(#gbar)"/>')
    # chance line
    o.append(f'<line x1="{X(0.5):.1f}" y1="{T+22}" x2="{X(0.5):.1f}" y2="{T+70}" stroke="#64748b" stroke-width="2" stroke-dasharray="4 4"/>')
    o.append(f'<text x="{X(0.5):.1f}" y="{T+16}" class="ax" text-anchor="middle" fill="#94a3b8">coin flip 0.50</text>')
    if botnet:
        o.append(f'<line x1="{X(0.5169):.1f}" y1="{T+26}" x2="{X(0.5169):.1f}" y2="{T+66}" stroke="#f43f5e" stroke-width="2" stroke-dasharray="4 4"/>')
        o.append(f'<text x="{X(0.5169):.1f}" y="{T+86}" class="ax" text-anchor="middle" fill="#f43f5e">a PERFECT detector = 0.5169</text>')
    # markers
    marks = []
    if ba:
        marks = [("BEFORE", float(ba["before"]), "#fb7185"), ("AFTER", float(ba["after"]), "#34d399")]
    else:
        best = None
        for lab, v in (e.get("nums") or []):
            if isinstance(v, (int, float)) and 0.2 <= float(v) <= 1.0:
                if best is None or float(v) > float(best[1]): best = (lab, v)
        if best: marks = [(best[0][:18], float(best[1]), "#38bdf8")]
    # No numbers to plot -> return nothing. An empty axis is worse than no visual.
    if not marks:
        return ""
    for lab, v, c in marks:
        x = X(max(lo, min(hi, v)))
        o.append(f'<circle cx="{x:.1f}" cy="{T+46}" r="9" fill="{c}" stroke="#080b12" stroke-width="3"/>')
    # value labels
    for i, (lab, v, c) in enumerate(marks):
        x = X(max(lo, min(hi, v)))
        dy = -26 if i == 0 else 30
        o.append(f'<text x="{x:.1f}" y="{T+46+dy}" class="axv" text-anchor="middle" fill="{c}">{v:.4f}</text>')
        o.append(f'<text x="{x:.1f}" y="{T+46+dy+14}" class="axl" text-anchor="middle">{lab}</text>')
    if len(marks) == 2:
        x1, x2 = X(max(lo,min(hi,marks[0][1]))), X(max(lo,min(hi,marks[1][1])))
        d = marks[1][1] - marks[0][1]
        o.append(f'<text x="{(x1+x2)/2:.1f}" y="{T+120}" class="axd" text-anchor="middle" fill="{"#34d399" if d>=0 else "#fb7185"}">{"+" if d>=0 else ""}{d:.4f}</text>')
    for g in (0.3, 0.5, 0.7, 0.9, 1.0):
        o.append(f'<text x="{X(g):.1f}" y="{T+86 if not botnet else T+104}" class="axt" text-anchor="middle">{g:.1f}</text>')
    o.append("</svg>")
    return "".join(o)

def codehl(src):
    out = []
    for line in src.strip("\n").split("\n"):
        if "#" in line:
            c, _, cm = line.partition("#")
            line = f'{c}<span class="c">{esc("#" + cm)}</span>'
        else:
            line = esc(line)
        line = re.sub(r"\b(def|return|if|elif|else|for|in|not|and|or|None|True|False|import|from|class|with|as|while|try|except|lambda|pass)\b",
                      r'<span class="k">\1</span>', line)
        line = re.sub(r"(\b\d+\.?\d*\b)", r'<span class="n">\1</span>', line)
        out.append(line)
    return "\n".join(out)

# ---------------------------------------------------------------- css
CSS = """
:root{--bg:#080b12;--bg2:#0b1019;--tx:#f2f7ff;--tx2:#b6c6dd;--tx3:#7286a3;--accent:#38bdf8;--good:#34d399;--bad:#fb7185}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--tx);font:16px/1.7 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,sans-serif;
-webkit-font-smoothing:antialiased}
a{color:var(--accent);text-decoration:none}
.narrow{max-width:820px;margin:0 auto;padding:0 24px}

/* one idea per screen */
.slide{min-height:100vh;display:flex;flex-direction:column;justify-content:center;
padding:90px 0;border-bottom:1px solid #141c29}
.slide.tint{background:var(--bg2)}
.slide.hot{background:linear-gradient(170deg,#1a1207,#0b1019)}
.kick{font:600 11px/1 ui-monospace,Menlo,monospace;letter-spacing:.2em;color:var(--tx3);margin-bottom:26px}
.kick a{color:var(--tx3)}
.kick a:hover{color:var(--accent)}
.step{font:700 11px/1 ui-monospace,Menlo,monospace;letter-spacing:.2em;color:var(--accent);margin-bottom:22px}
h2.big{font-size:clamp(28px,5.4vw,54px);font-weight:750;letter-spacing:-.032em;line-height:1.06;margin-bottom:26px}
p.lead{font-size:clamp(17px,2.1vw,22px);line-height:1.62;color:var(--tx2);max-width:680px}
p.lead b{color:var(--tx);font-weight:600}
.giant{font-size:clamp(88px,20vw,190px);font-weight:800;letter-spacing:-.06em;line-height:.82;
background:linear-gradient(180deg,#fff,#7d9ec4);-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent}
.badge{font:700 11px/1 ui-monospace,Menlo,monospace;letter-spacing:.16em;padding:9px 15px;border-radius:999px;
border:1px solid;display:inline-block;margin-bottom:24px}
h1{font-size:clamp(26px,4.6vw,46px);font-weight:750;letter-spacing:-.03em;line-height:1.1;margin-bottom:22px}
.hint{margin-top:56px;font:600 11px/1 ui-monospace,Menlo,monospace;letter-spacing:.16em;color:var(--tx3)}
.hint::after{content:"\\2193";display:block;margin-top:12px;font-size:18px}

/* the one visual */
.viz{margin-top:44px}
.axisvg{width:100%;height:auto;max-width:860px;overflow:visible}
.ax{font:600 12px/1 ui-monospace,Menlo,monospace}
.axv{font:800 26px/1 ui-monospace,Menlo,monospace}
.axl{font:600 10px/1 ui-monospace,Menlo,monospace;letter-spacing:.14em;fill:#7286a3}
.axd{font:800 20px/1 ui-monospace,Menlo,monospace}
.axt{font:500 11px/1 ui-monospace,Menlo,monospace;fill:#4d5f7a}

/* collapsible detail */
.more{display:inline-block;margin-top:22px;font:700 10px/1 ui-monospace,Menlo,monospace;letter-spacing:.16em;
color:var(--tx3);background:none;border:1px solid #243146;border-radius:999px;padding:11px 18px;cursor:pointer;transition:all .2s}
.more:hover{border-color:var(--accent);color:var(--accent)}
.detail{margin-top:22px;padding-top:22px;border-top:1px solid #1c2634;font-size:15.5px;color:var(--tx3);max-width:680px}
.detail[hidden]{display:none}

/* path */
.pc{margin-bottom:34px}
.pc-l{font:700 10px/1 ui-monospace,Menlo,monospace;letter-spacing:.18em;color:var(--accent);margin-bottom:12px}
.pc-b{font-size:clamp(17px,2vw,21px);line-height:1.6;color:var(--tx)}
.rj{display:flex;gap:16px;align-items:flex-start;padding:20px 0;border-top:1px solid #1c2634}
.rj-x{flex:none;width:28px;height:28px;border-radius:50%;border:1px solid rgba(251,113,133,.45);
color:var(--bad);display:grid;place-items:center;font-size:12px;margin-top:3px}
.rj-c{font-size:17px;color:var(--tx3);text-decoration:line-through;margin-bottom:7px}
.rj-t{font:600 11px/1.5 ui-monospace,Menlo,monospace;color:#4d5f7a;margin-bottom:6px;letter-spacing:.08em}
.rj-r{font-size:15.5px;color:var(--tx2)}

/* code */
.code2{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-top:8px}
.cbox{background:#0a1018;border:1px solid #1c2634;border-radius:14px;overflow:hidden}
.ch{padding:12px 15px;font:600 10.5px/1 ui-monospace,Menlo,monospace;letter-spacing:.12em;color:var(--tx3);
border-bottom:1px solid #1c2634}
pre{margin:0;padding:17px 16px;font:12.5px/1.85 ui-monospace,Menlo,monospace;overflow-x:auto;color:#d3e2f7;white-space:pre}
.k{color:#c084fc}.n{color:#fbbf24}.cc{color:#5b7a9c;font-style:italic}
.cwhy{margin-top:26px;font-size:15px;color:var(--tx2)}
.cwhy b{color:var(--tx)}
.quiet{font-size:clamp(17px,2vw,21px);color:var(--tx2);line-height:1.6}
.quiet b{color:var(--tx)}

/* links */
.xr{display:flex;gap:14px;align-items:baseline;padding:18px 0;border-top:1px solid #1c2634;font-size:16px;color:var(--tx2)}
.xr .id{font:700 12px/1 ui-monospace,Menlo,monospace;flex:none}
.nav{display:grid;grid-template-columns:1fr auto 1fr;gap:16px;align-items:center;padding:44px 24px 60px;
border-top:1px solid #141c29;font:600 13px/1 ui-monospace,Menlo,monospace}
.nav a{color:var(--tx3)}
.nav a:hover{color:var(--accent)}
.nav .mid{font:700 10px/1 ui-monospace,Menlo,monospace;letter-spacing:.18em;color:#3f5068}
.nav a.r{text-align:right}
@media(max-width:760px){.code2{grid-template-columns:1fr}.nav{grid-template-columns:1fr;text-align:center}.nav a.r{text-align:left}}
"""

JS = """
document.querySelectorAll('.more').forEach(b=>b.onclick=()=>{
  const d=document.getElementById(b.dataset.t);
  const open=d.hasAttribute('hidden');
  if(open){d.removeAttribute('hidden');b.textContent='SHOW LESS';}
  else{d.setAttribute('hidden','');b.textContent='READ MORE';}
});
"""

# ---------------------------------------------------------------- page
def page(e, idx):
    n = num(e)
    col = VCOL.get(e["verdict"], "#94a3b8")
    pv = EXPS[idx-1] if idx > 0 else None
    nx = EXPS[idx+1] if idx+1 < len(EXPS) else None

    w_head, w_tail = tease(e["what"], 2)
    x_head, x_tail = tease(e["example"], 3)
    s_head, s_tail = tease(e["simple"], 2)

    def more(tail, tag):
        if not tail: return ""
        return (f'<button class="more" data-t="d{tag}">READ MORE</button>'
                f'<div class="detail" id="d{tag}" hidden>{esc(tail)}</div>')

    p = e["path"]
    rej = p.get("rejected") or []
    rej_html = "".join(
        f'<div class="rj"><div class="rj-x">&#10007;</div><div>'
        f'<div class="rj-c">{esc(x.get("claim",""))}</div>'
        f'<div class="rj-t">{esc(x.get("test",""))}</div>'
        f'<div class="rj-r">{esc(x.get("result",""))}</div></div></div>' for x in rej)
    if not rej_html:
        rej_html = '<p class="quiet" style="color:var(--tx3)">No rival explanation was tested &mdash; this was a straight measurement.</p>'

    c = e["code"]
    if c.get("changed"):
        code_html = (f'<div class="code2">'
          f'<div class="cbox"><div class="ch">{esc(c.get("file",""))} &mdash; BEFORE</div><pre>{codehl(c.get("before",""))}</pre></div>'
          f'<div class="cbox"><div class="ch">AFTER</div><pre>{codehl(c.get("after",""))}</pre></div></div>'
          f'<p class="cwhy"><b>Why:</b> {esc(c.get("why",""))}</p>')
    else:
        code_html = (f'<p class="quiet">{esc(e.get("code_note",""))}</p>')

    xref = ""
    if e.get("killed_by") or e.get("kills"):
        rows = ""
        if e.get("killed_by"):
            for k in re.split(r"[,\s]+", e["killed_by"]):
                if k in BY:
                    rows += f'<div class="xr"><span class="id" style="color:var(--bad)">KILLED BY {k}</span><span>&rarr; <a href="{k}.html">{esc(BY[k]["name"])}</a></span></div>'
        if e.get("kills"):
            for k in re.split(r"[,\s]+", e["kills"]):
                if k in BY:
                    rows += f'<div class="xr"><span class="id" style="color:var(--good)">KILLED {k}</span><span>&rarr; <a href="{k}.html">{esc(BY[k]["name"])}</a></span></div>'
        xref = (f'<section class="slide rv"><div class="narrow">'
                f'<div class="step">WHERE IT SITS</div><h2 class="big">Its place<br>in the chain</h2>'
                f'<div style="margin-top:20px">{rows}</div></div></section>')

    ba = e.get("before_after")
    ba_delta = ""
    if ba:
        d = float(ba["after"]) - float(ba["before"])
        ba_delta = (f'<p class="lead" style="margin-top:34px;color:{"var(--good)" if d>=0 else "var(--bad)"}">'
                    f'{"+" if d>=0 else ""}{d:.4f} &nbsp;<span style="color:var(--tx3)">{esc(ba.get("note",""))}</span></p>')
    else:
        ba_delta = '<p class="lead" style="margin-top:34px;color:var(--tx3)">This one measured something rather than moving a number.</p>'

    nav_l = f'<a href="{pv["id"]}.html">&larr; {pv["id"]}</a>' if pv else "<span></span>"
    nav_r = f'<a href="{nx["id"]}.html" class="r">{nx["id"]} &rarr;</a>' if nx else "<span></span>"

    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(e['id'])} &mdash; {esc(e['name'])}</title><style>{CSS}</style></head><body>

<section class="slide rv"><div class="narrow">
  <div class="kick"><a href="index.html">&larr; all {len(EXPS)}</a></div>
  <div class="giant">{esc(e['id'])}</div>
  <div style="height:34px"></div>
  <span class="badge" style="color:{col};border-color:{col}55;background:{col}18">{esc(e['verdict'])}</span>
  <h1>{esc(e['name'])}</h1>
  <p class="lead">{esc(e['one_line'])}</p>
  <div class="viz">{axis_svg(e)}</div>
  <div class="hint">SCROLL</div>
</div></section>

<section class="slide tint rv"><div class="narrow">
  <div class="step">1 &middot; THE IDEA</div>
  <h2 class="big">What this is,<br>simply</h2>
  <p class="lead">{esc(w_head)}</p>{more(w_tail,"a")}
</div></section>

<section class="slide rv"><div class="narrow">
  <div class="step">2 &middot; EVERYDAY</div>
  <h2 class="big">A picture<br>you already know</h2>
  <p class="lead">{esc(x_head)}</p>{more(x_tail,"b")}
</div></section>

<section class="slide tint rv"><div class="narrow">
  <div class="step">3 &middot; THE DECISION</div>
  <h2 class="big">What we believed,<br>and what we threw away</h2>
  <div class="pc"><div class="pc-l">WE CHOSE</div><div class="pc-b">{esc(p.get("chosen",""))}</div></div>
  <div class="pc"><div class="pc-l">BECAUSE</div><div class="pc-b">{esc(p.get("why",""))}</div></div>
  <div class="pc-l" style="margin-top:48px">WHAT ELSE COULD HAVE BEEN TRUE</div>
  {rej_html}
</div></section>

<section class="slide rv"><div class="narrow">
  <div class="step">4 &middot; THE CODE</div>
  <h2 class="big">What changed</h2>
  {code_html}
</div></section>

<section class="slide tint rv"><div class="narrow">
  <div class="step">5 &middot; THE SCORE</div>
  <h2 class="big">Before, and now</h2>
  <div class="viz">{axis_svg(e)}</div>
  {ba_delta}
</div></section>

{xref}

<section class="slide hot rv"><div class="narrow">
  <div class="step">6 &middot; THE SHORT VERSION</div>
  <h2 class="big">If you remember<br>one thing</h2>
  <p class="lead" style="color:#fff;font-size:clamp(18px,2.3vw,24px)">{esc(s_head)}</p>{more(s_tail,"c")}
  <div class="hint">END</div>
</div></section>

<div class="nav">{nav_l}<a href="index.html" class="mid">INDEX</a>{nav_r}</div>
<script>{JS}</script></body></html>"""

# ---------------------------------------------------------------- index
def index():
    counts = {}
    for e in EXPS: counts[e["verdict"]] = counts.get(e["verdict"], 0) + 1
    lanes = ""
    for pid, title, rng, desc in [
        (1,"Building it","E01&ndash;E14","Built both halves. Found a bug in our own method and fixed it."),
        (2,"The test was rigged","E15&ndash;E18","Same model, different packaging. Four of seven families collapsed."),
        (3,"Mostly negative","E19&ndash;E42","Around twenty experiments closing doors."),
        (4,"Honest precision","E43&ndash;E52","Four seeds instead of one. The error bars overturned the claims."),
        (5,"Beating nobody","E53&ndash;E73","Baselines checked honestly. Competitive, not leading."),
        (6,"The switch","E74&ndash;E95","A feature nobody had switched on. Then its own explanation died twice."),
        (7,"Host pillar, measured honestly","E96&ndash;E114","Early host shortcuts tested and corrected. The standalone neural gate failed against the unigram baseline; a benign-calibrated fusion later cleared it (E105), while the clean-gate LSTM-VAE retest (E106) failed at the matched 20-epoch budget and its 30-epoch sensitivity arm pinned to the grid edge. E107's 120-epoch early-stop test beats unigram numerically (0.8198) but only 2/4 seeds converge before the ceiling, so its pre-registered gate also fails honestly. E108 then tests benign-ECDF rank-max fusion of unigram and a fixed-120-epoch LSTM-VAE: 0.8599 macro AUROC beats both arms and E105, passing its complementarity gate, though its calibrated TPR (6.03%) still trails the standalone VAE (10.67%). E109's deterministic full-vocabulary log1p-density subspace beats unigram on all six families (0.8549) but its calibrated TPR is only 0.75%; E110 fuses it with the fixed-120-epoch VAE at 0.8643 for another fusion-only PASS. E111 doubles the VAE budget to 240 and adds a benign-only plateau check: all seeds stop improving at least 83 epochs before the end, the fusion moves only +0.0002 (within seed noise) to 0.8645, and tail recall remains below the standalone VAE. Ranking for this arm/fusion family has plateaued; no host model is promoted. E112 tests benign training-example quantity with nested subsets of 104-833 traces and a fixed-240-epoch VAE: subspace (+0.0055) and standalone VAE (+0.0060) stay below the pre-registered 0.01 material-gain threshold from 417 to 833, while fusion (+0.010016) barely crosses and reverses on the final step (625->833 -0.0010), giving a mixed PARTIAL result - diminishing returns, not a clean all-arm saturation pass, and no promotion. E113 tests the published Shamim et al. (2025) position-specific scoring / CoAD method under the same clean protocol: CoAD reaches only 0.5992 macro AUROC vs fresh unigram 0.7949 (CAD 0.6441, SAD 0.5936), and the paper's threshold rule flags 77.45% of benign validation traces at 89.32% macro attack detection, giving a NEGATIVE clean-protocol method test with a disclosed finite-floor/max-length adaptation and no promotion. E114 moves to public LID-DS 2021 rich host telemetry (process names, arguments/paths, return values/errno, thread IDs and timing) across the four smallest of 15 official scenarios with 64-event logical windows, FIFO entry/exit pairing, attack-time segmentation and benign-only fitting: rich_128 passes the strict macro-AUROC gate at 0.6795 vs unigram 0.6622 (+0.0173), with deterministic repeats bit-identical, but the gain is entirely CVE-2012-2122; rich loses on the other three scenarios, macro PR-AUC/calibrated TPR fall and benign FPRs rise. This is a narrow ranking-only PASS on a same-data offline protocol, not an ADFA-LD gate or production promotion.")]:
        items = [e for e in EXPS if e["phase"] == pid]
        chips = "".join(
            f'<a class="chip" href="{e["id"]}.html" data-v="{e["verdict"]}" '
            f'style="color:{VCOL.get(e["verdict"],"#94a3b8")};border-color:{VCOL.get(e["verdict"],"#94a3b8")}40;background:{VCOL.get(e["verdict"],"#94a3b8")}12" '
            f'title="{esc(e["one_line"])}">{e["id"]}</a>' for e in items)
        lanes += (f'<div class="lane"><div class="lane-m"><h3>{title}</h3>'
                  f'<div class="rng">{rng}</div><div class="ld">{desc}</div></div>'
                  f'<div class="chips">{chips}</div></div>')
    fb = "".join(f'<button class="fbtn" data-v="{v}" style="--c:{VCOL.get(v,"#94a3b8")}">{v} &middot; {c}</button>'
                 for v, c in sorted(counts.items(), key=lambda x: -x[1]))
    stats = "".join(f'<div class="st"><div class="n" style="color:{VCOL.get(v,"#38bdf8")}">{c}</div><div class="l">{v}</div></div>'
                    for v, c in sorted(counts.items(), key=lambda x: -x[1]))
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Zero-Day &mdash; {len(EXPS)} experiments</title><style>{CSS}
.lane{{display:grid;grid-template-columns:210px 1fr;gap:22px;align-items:start;padding:22px 0;border-bottom:1px solid #141c29}}
.lane:last-child{{border:0}}
.lane-m h3{{font-size:16px;margin-bottom:4px}}
.rng{{font:10.5px/1 ui-monospace,Menlo,monospace;color:var(--tx3)}}
.ld{{font-size:13px;color:var(--tx3);margin-top:8px;line-height:1.55}}
.chips{{display:flex;flex-wrap:wrap;gap:7px}}
.chip{{font:700 11px/1 ui-monospace,Menlo,monospace;padding:9px 10px;border-radius:8px;border:1px solid;
transition:transform .18s cubic-bezier(.2,.8,.2,1),filter .18s}}
.chip:hover{{transform:translateY(-3px) scale(1.09);filter:brightness(1.4)}}
.chip.dim{{opacity:.11;filter:grayscale(.85)}}
.fbtn{{font:600 12px/1 inherit;padding:10px 15px;border-radius:999px;cursor:pointer;color:var(--tx2);
background:#0f1622;border:1px solid #243146;transition:all .2s}}
.fbtn:hover{{border-color:var(--c);color:#fff}}
.fbtn.on{{background:var(--c);border-color:var(--c);color:#04121e}}
.filters{{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:12px}}
.strow{{display:grid;grid-template-columns:repeat(auto-fit,minmax(104px,1fr));gap:10px;margin:36px 0 10px}}
.st{{background:#0f1622;border:1px solid #1c2634;border-radius:14px;padding:16px 8px;text-align:center}}
.st .n{{font-size:26px;font-weight:800;font-variant-numeric:tabular-nums}}
.st .l{{font:600 9px/1 ui-monospace,Menlo,monospace;letter-spacing:.12em;color:var(--tx3);margin-top:6px;text-transform:uppercase}}
@media(max-width:760px){{.lane{{grid-template-columns:1fr;gap:12px}}}}
</style></head><body><div class="narrow">

<section class="slide" style="min-height:auto;padding:90px 0 30px">
  <div class="kick">ZERO-DAY &middot; EVIDENCE ARCHIVE</div>
  <h1 style="font-size:clamp(32px,7vw,68px)">{len(EXPS)} experiments.<br>One page each.</h1>
  <p class="lead">Every experiment written as: what it is, an everyday example, the call we made,
  what changed in the code, before and now &mdash; and one sentence to remember.</p>
  <div class="strow">{stats}</div>
</section>

<section class="slide tint" style="min-height:auto;padding:40px 0">
  <div class="filters">{fb}<button class="fbtn" id="rst" style="--c:#64748b">reset</button></div>
  {lanes}
  <p class="lead" style="margin-top:44px;color:var(--tx3);font-size:14px">
    Also: <a href="story.html">why the Botnet score went 0.44 &rarr; 0.96</a> &mdash; a standalone explainer with an interactive switch.</p>
</section>

<div class="nav"><span></span><a href="../README.md" class="mid">EXPERIMENTS INDEX</a><span></span></div>
<script>
document.querySelectorAll('.fbtn[data-v]').forEach(b=>b.onclick=()=>{{
  const v=b.dataset.v, dim=document.querySelector('.fbtn.on')?.dataset.v;
  const nv = dim===v ? null : v;
  document.querySelectorAll('.fbtn[data-v]').forEach(x=>x.classList.toggle('on',x.dataset.v===nv));
  document.querySelectorAll('.chip').forEach(c=>c.classList.toggle('dim',nv!==null&&c.dataset.v!==nv));
}});
document.getElementById('rst').onclick=()=>{{
  document.querySelectorAll('.fbtn[data-v]').forEach(x=>x.classList.remove('on'));
  document.querySelectorAll('.chip').forEach(c=>c.classList.remove('dim'));
}};
</script></body></html>"""

for i, e in enumerate(EXPS):
    open(os.path.join(ROOT, f"{e['id']}.html"), "w", encoding="utf-8").write(page(e, i))
open(os.path.join(ROOT, "index.html"), "w", encoding="utf-8").write(index())
print(f"regenerated {len(EXPS)} pages + index")