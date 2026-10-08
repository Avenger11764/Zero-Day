import json, glob, html, os, re, sys

# Paths are relative to THIS file, so the generator keeps working from wherever
# the archive is checked out.
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
OUT  = ROOT
os.makedirs(DATA, exist_ok=True)

# ---------- load + normalise ----------
EXPS = []
for f in sorted(glob.glob(os.path.join(DATA, "part*.json"))):
    EXPS += json.load(open(f, encoding="utf-8"))

VMAP = {"NEGATIVE CONTROL": "CONTROL", "CONTROL EXPERIMENT": "CONTROL"}
def norm(v):
    return VMAP.get(v.upper(), v.upper())

PHASES = [
 (1, "Building it &mdash; and a self-inflicted wound", "E01&ndash;E14",
  "Both halves of the detector get built. Then a bug in our own method is found (E11) and fixed (E13), and three verified risks are turned into real code (E14)."),
 (2, "The test was rigged", "E15&ndash;E18",
  "The same unchanged model is re-scored on differently-packaged data and four of seven families collapse (E16). The old scores described the packaging, not the detector."),
 (3, "Mostly things that did not work", "E19&ndash;E42",
  "Around twenty experiments closing doors: drift detection, adversarial training, per-family thresholds, sequence models. Each rules out a plausible-sounding idea so nobody retries it."),
 (4, "Getting honest about precision", "E43&ndash;E52",
  "Everything re-run at four seeds instead of one &mdash; and the error bars overturn single-seed claims. Then guards are written so the old mistakes cannot recur."),
 (5, "Beating nobody", "E53&ndash;E73",
  "Baselines checked honestly. The verdict is 'competitive, not leading'. Fourteen architectures tried: zero gain. The design was already as good as that family gets."),
 (6, "The switch", "E74&ndash;E95",
  "A core feature is found to have never been exercised. It is switched on: Botnet 0.7200 &rarr; 0.9645. Then its own explanation is killed twice before a smaller claim survives."),
]
VCOL = {"PASS":"#34d399","NEGATIVE":"#fb7185","CONTROL":"#60a5fa","PARTIAL":"#fbbf24",
        "BUG":"#c084fc","WITHDRAWN":"#f43f5e","AUDIT":"#94a3b8","INFRA":"#64748b"}

def num(e):
    return int(re.sub(r"\D", "", e["id"]))
EXPS.sort(key=num)

for e in EXPS:
    e["verdict"] = norm(e["verdict"])
BY = {e["id"]: e for e in EXPS}

# ---------- helpers ----------
def esc(s):
    return html.escape(str(s), quote=False)

def codehl(src):
    out = []
    for line in src.strip("\n").split("\n"):
        if "#" in line:
            c, _, cm = line.partition("#")
            line = f'{c}<span class="c">{esc("#" + cm)}</span>'
        else:
            line = esc(line)
        line = re.sub(r"\b(def|return|if|elif|else|for|in|not|and|or|None|True|False|"
                      r"import|from|class|with|as|while|try|except|lambda|pass)\b",
                      r'<span class="k">\1</span>', line)
        line = re.sub(r"(\b\d+\.?\d*\b)", r'<span class="n">\1</span>', line)
        out.append("  " + line)
    return "\n".join(out)

def verdict_badge(v):
    c = VCOL.get(v, "#94a3b8")
    return f'<span class="badge" style="color:{c};border-color:{c}55;background:{c}18">{esc(v)}</span>'

def ba_strip(ba):
    if not ba:
        return ('<p class="none">Not a before/after experiment &mdash; this one measured something '
                'rather than improving a number.</p>')
    b, a = float(ba["before"]), float(ba["after"])
    d = a - b
    good = d >= 0
    col = "#34d399" if good else "#fb7185"
    arrow = "&#9650;" if good else "&#9660;"
    mx = max(abs(b), abs(a), 1e-9)
    return f"""<div class="ba">
  <div class="ba-row"><div class="ba-nm">BEFORE</div>
    <div class="track"><div class="fill" style="width:{abs(b)/mx*100:.1f}%;background:#fb7185"></div></div>
    <div class="ba-v" style="color:#fb7185">{b:.4f}</div></div>
  <div class="ba-row"><div class="ba-nm">AFTER</div>
    <div class="track"><div class="fill" style="width:{abs(a)/mx*100:.1f}%;background:#34d399"></div></div>
    <div class="ba-v" style="color:#34d399">{a:.4f}</div></div>
  <div class="ba-delta" style="color:{col}">{arrow} {abs(d):.4f} &nbsp;<span>{esc(ba.get("note",""))}</span></div>
</div>"""

def path_block(p):
    rej = p.get("rejected") or []
    r = ""
    for x in rej:
        r += f"""<div class="rj">
  <div class="rj-x">&#10007;</div>
  <div><div class="rj-c">{esc(x.get("claim",""))}</div>
  <div class="rj-t">TEST &mdash; {esc(x.get("test",""))}</div>
  <div class="rj-r">{esc(x.get("result",""))}</div></div></div>"""
    if not r:
        r = '<p class="none">No competing explanation was tested here &mdash; this was a direct measurement.</p>'
    return f"""<div class="pathbox">
  <div class="pc"><div class="pc-l">THE PATH WE CHOSE</div><div class="pc-b">{esc(p.get("chosen",""))}</div></div>
  <div class="pc"><div class="pc-l">WHY</div><div class="pc-b">{esc(p.get("why",""))}</div></div>
</div>
<div class="rej-t">WHAT ELSE WE COULD HAVE BELIEVED</div>{r}"""

def code_block(c, note):
    if not c.get("changed"):
        return f"""<div class="nonote">
  <div class="nn-h">&#8709;&nbsp; NO SHIPPED CODE CHANGED</div>
  <div class="nn-b">{esc(note)}</div>
</div>"""
    return f"""<div class="code2">
  <div class="cbox"><div class="ch"><span class="dot" style="background:#fb7185"></span>BEFORE &mdash; {esc(c.get("file",""))}</div>
    <pre>{codehl(c.get("before",""))}</pre></div>
  <div class="cbox"><div class="ch"><span class="dot" style="background:#34d399"></span>AFTER</div>
    <pre>{codehl(c.get("after",""))}</pre></div>
</div>
<div class="cwhy"><b>WHY:</b> {esc(c.get("why",""))}</div>"""

# ---------- shared assets ----------
CSS = """
:root{--bg:#080b12;--card:#121a27;--card2:#18212f;--line:#243146;--line2:#35455f;
--tx:#eaf1fb;--tx2:#a4b6cf;--tx3:#6d809c;--accent:#38bdf8;--good:#34d399;--bad:#fb7185}
*{box-sizing:border-box;margin:0;padding:0}
html{scroll-behavior:smooth}
body{background:var(--bg);color:var(--tx);font:15px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,sans-serif;-webkit-font-smoothing:antialiased}
body::before{content:"";position:fixed;inset:0;pointer-events:none;z-index:0;
background:radial-gradient(900px 520px at 10% -6%,rgba(56,189,248,.14),transparent 60%),
radial-gradient(760px 480px at 92% 8%,rgba(249,115,22,.08),transparent 60%)}
.wrap{position:relative;z-index:1;max-width:1000px;margin:0 auto;padding:0 20px 70px}
a{color:var(--accent);text-decoration:none}
header{padding:52px 0 26px}
.kick{font-size:10.5px;letter-spacing:.24em;text-transform:uppercase;color:var(--tx3);margin-bottom:16px}
h1{font-size:clamp(24px,4.2vw,40px);font-weight:750;letter-spacing:-.028em;line-height:1.1;margin-bottom:14px;
background:linear-gradient(180deg,#fff,#8fb3d9);-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent}
.hook{font-size:16px;color:var(--tx2);max-width:720px;margin-bottom:20px}
.meta{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:8px}
.badge{font:700 10px/1 ui-monospace,Menlo,monospace;letter-spacing:.12em;padding:6px 10px;border-radius:999px;border:1px solid}
.pill{font:600 10px/1 ui-monospace,Menlo,monospace;letter-spacing:.1em;padding:6px 10px;border-radius:999px;
background:var(--card2);border:1px solid var(--line);color:var(--tx3)}
.sec{margin-top:44px}
h2{font-size:11.5px;letter-spacing:.2em;text-transform:uppercase;color:var(--tx3);margin-bottom:12px;
display:flex;align-items:center;gap:12px}
h2::after{content:"";flex:1;height:1px;background:linear-gradient(90deg,var(--line),transparent)}
.panel{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:20px 22px;font-size:14.6px;color:var(--tx2)}
.panel b{color:var(--tx)}
.qbox{background:linear-gradient(160deg,var(--card2),var(--card));border:1px solid var(--line);
border-left:3px solid var(--accent);border-radius:13px;padding:19px 21px;font-size:16px;color:#fff}
.pathbox{display:grid;gap:10px;margin-bottom:16px}
.pc{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:15px 17px}
.pc-l{font:700 9.5px/1 ui-monospace,Menlo,monospace;letter-spacing:.16em;color:var(--accent);margin-bottom:7px}
.pc-b{font-size:14.2px;color:var(--tx2)}
.rej-t{font:700 9.5px/1 ui-monospace,Menlo,monospace;letter-spacing:.16em;color:var(--tx3);margin:18px 0 10px}
.rj{display:grid;grid-template-columns:34px 1fr;gap:14px;align-items:start;background:var(--card);
border:1px solid var(--line);border-radius:12px;padding:14px 16px;margin-bottom:8px}
.rj-x{width:30px;height:30px;border-radius:9px;display:grid;place-items:center;color:var(--bad);
border:1px solid rgba(251,113,133,.4);background:rgba(251,113,133,.1);font-size:13px}
.rj-c{font-size:14px;color:var(--tx);margin-bottom:5px}
.rj-t{font:600 10.5px/1.5 ui-monospace,Menlo,monospace;color:var(--tx3);margin-bottom:5px}
.rj-r{font-size:13.2px;color:var(--tx2)}
.code2{display:grid;grid-template-columns:1fr 1fr;gap:13px}
.cbox{background:#0a1018;border:1px solid var(--line);border-radius:12px;overflow:hidden}
.ch{padding:9px 13px;font:600 10.5px/1 ui-monospace,Menlo,monospace;letter-spacing:.08em;
border-bottom:1px solid var(--line);display:flex;gap:8px;align-items:center;color:var(--tx2)}
.dot{width:8px;height:8px;border-radius:50%;flex:none}
pre{margin:0;padding:14px 15px;font:11.6px/1.75 ui-monospace,Menlo,monospace;overflow-x:auto;color:#cfe0f5;white-space:pre}
.k{color:#c084fc}.n{color:#fbbf24}.c{color:#556b8a;font-style:italic}
.cwhy{margin-top:10px;font-size:13.2px;color:var(--tx2);background:var(--card);border:1px solid var(--line);
border-radius:11px;padding:13px 16px}
.cwhy b{color:#fff}
.nonote{background:rgba(148,163,184,.07);border:1px solid rgba(148,163,184,.3);border-radius:12px;padding:16px 18px}
.nn-h{font:700 10px/1 ui-monospace,Menlo,monospace;letter-spacing:.14em;color:#94a3b8;margin-bottom:8px}
.nn-b{font-size:13.6px;color:var(--tx2)}
.ba{display:grid;gap:11px}
.ba-row{display:grid;grid-template-columns:74px 1fr 76px;gap:13px;align-items:center}
.ba-nm{font:700 9.5px/1 ui-monospace,Menlo,monospace;letter-spacing:.14em;color:var(--tx3);text-align:right}
.track{height:28px;background:var(--card);border:1px solid var(--line);border-radius:8px;overflow:hidden}
.fill{height:100%;width:0;border-radius:7px 0 0 7px;animation:gw 1.4s cubic-bezier(.2,.8,.2,1) forwards}
@keyframes gw{to{width:var(--w)}}
.ba-v{font:700 15px/1 ui-monospace,Menlo,monospace;font-variant-numeric:tabular-nums;text-align:right}
.ba-delta{font:700 13.5px/1.6 ui-monospace,Menlo,monospace;margin-top:6px}
.ba-delta span{font:400 13px/1.6 inherit;color:var(--tx2)}
.none{color:var(--tx3);font-size:13.4px;background:var(--card);border:1px dashed var(--line2);border-radius:11px;padding:14px 16px}
.simple{background:linear-gradient(150deg,rgba(249,115,22,.10),var(--card));border:1px solid rgba(249,115,22,.32);
border-radius:15px;padding:22px 24px;font-size:15.4px;color:#fff}
.simple .sh{font:700 9.5px/1 ui-monospace,Menlo,monospace;letter-spacing:.16em;color:#fb923c;margin-bottom:11px}
.xref{display:grid;gap:8px}
.xr{display:flex;gap:11px;align-items:baseline;background:var(--card);border:1px solid var(--line);
border-radius:10px;padding:12px 15px;font-size:13.2px;color:var(--tx2)}
.xr .id{font:700 11.5px/1 ui-monospace,Menlo,monospace}
.nav{display:grid;grid-template-columns:1fr auto 1fr;gap:12px;align-items:center;margin-top:52px;
padding-top:22px;border-top:1px solid var(--line)}
.nav a{font:600 12.5px/1.4 ui-monospace,Menlo,monospace;color:var(--tx2);transition:color .2s}
.nav a:hover{color:var(--accent)}
.nav .mid{font:700 10px/1 ui-monospace,Menlo,monospace;letter-spacing:.16em;color:var(--tx3)}
.nav a.r{text-align:right}
.rv{opacity:0;transform:translateY(20px);transition:opacity .65s cubic-bezier(.2,.8,.2,1),transform .65s cubic-bezier(.2,.8,.2,1)}
.rv.in{opacity:1;transform:none}
@media(max-width:820px){.code2{grid-template-columns:1fr}.nav{grid-template-columns:1fr;text-align:center}
.nav a.r{text-align:left}}
"""

JS = """
const io=new IntersectionObserver(es=>es.forEach(e=>{if(e.isIntersecting){e.target.classList.add('in');io.unobserve(e.target);}}),{threshold:.05});
document.querySelectorAll('.rv').forEach(e=>io.observe(e));
document.querySelectorAll('.fill').forEach((f,i)=>{const w=f.style.width;f.style.width='0';
  requestAnimationFrame(()=>setTimeout(()=>{f.style.transition='width 1.4s cubic-bezier(.2,.8,.2,1)';f.style.width=w;},120*i));});
"""

# ---------- experiment page ----------
def page(e, idx):
    n = num(e)
    prev_e = EXPS[idx-1] if idx > 0 else None
    next_e = EXPS[idx+1] if idx+1 < len(EXPS) else None
    ph = next((p for p in PHASES if p[0] == e["phase"]), PHASES[0])
    xref = ""
    if e.get("killed_by") or e.get("kills"):
        rows = ""
        if e.get("killed_by"):
            for k in re.split(r"[,\s]+", e["killed_by"]):
                if k in BY:
                    rows += (f'<div class="xr"><span class="id" style="color:#f43f5e">WITHDRAWN BY {esc(k)}</span>'
                             f'<span>&rarr; <a href="{k}.html">{esc(BY[k]["name"])}</a></span></div>')
        if e.get("kills"):
            for k in re.split(r"[,\s]+", e["kills"]):
                if k in BY:
                    rows += (f'<div class="xr"><span class="id" style="color:#34d399">KILLED {esc(k)}</span>'
                             f'<span>&rarr; <a href="{k}.html">{esc(BY[k]["name"])}</a></span></div>')
        xref = f'<section class="sec rv"><h2>Its place in the chain</h2><div class="xref">{rows}</div></section>'

    nav_l = f'<a href="{prev_e["id"]}.html" class="l">&larr; {esc(prev_e["id"])}</a>' if prev_e else '<span></span>'
    nav_r = f'<a href="{next_e["id"]}.html" class="r">{esc(next_e["id"])} &rarr;</a>' if next_e else '<span></span>'

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(e['id'])} &mdash; {esc(e['name'])}</title>
<style>{CSS}</style></head><body><div class="wrap">
<header class="rv">
  <div class="kick"><a href="index.html">&larr; all 95 experiments</a></div>
  <h1>{esc(e['id'])} &middot; {esc(e['name'])}</h1>
  <p class="hook">{esc(e['one_line'])}</p>
  <div class="meta">{verdict_badge(e['verdict'])}
    <span class="pill">PHASE {ph[0]} &middot; {ph[1]}</span></div>
</header>

<section class="sec rv"><h2>1 &middot; What this experiment is, in plain words</h2>
  <div class="qbox">{esc(e['qbox'] if 'qbox' in e else e['what'])}</div></section>

<section class="sec rv"><h2>2 &middot; The situation, with an example</h2>
  <div class="panel">{esc(e['example'])}</div></section>

<section class="sec rv"><h2>3 &middot; The path we chose, and why</h2>{path_block(e['path'])}</section>

<section class="sec rv"><h2>4 &middot; What changed in the code, and why</h2>
  {code_block(e['code'], e.get('code_note',''))}</section>

<section class="sec rv"><h2>5 &middot; Before, and now</h2>{ba_strip(e.get('before_after'))}</section>

{xref}

<section class="sec rv"><h2>6 &middot; The same thing, in the simplest possible words</h2>
  <div class="simple"><div class="sh">THE SHORT VERSION</div>{esc(e['simple'])}</div></section>

<div class="nav">{nav_l}<a href="index.html" class="mid">INDEX</a>{nav_r}</div>
</div><script>{JS}</script></body></html>"""

# ---------- index page ----------
def index():
    counts = {}
    for e in EXPS:
        counts[e["verdict"]] = counts.get(e["verdict"], 0) + 1
    lanes = ""
    for pid, title, rng, desc in PHASES:
        items = [e for e in EXPS if e["phase"] == pid]
        chips = "".join(
            f'<a class="chip" style="color:{VCOL.get(e["verdict"],"#94a3b8")};'
            f'border-color:{VCOL.get(e["verdict"],"#94a3b8")}44;background:{VCOL.get(e["verdict"],"#94a3b8")}12" '
            f'data-v="{e["verdict"]}" href="{e["id"]}.html" '
            f'onmouseenter="tip(event,\'{esc(e["one_line"]).replace(chr(39), chr(92)+chr(39))}\',\'{e["verdict"]}\')" '
            f'onmouseleave="untip()">{e["id"]}</a>' for e in items)
        lanes += (f'<div class="lane"><div class="lane-m"><h3>{title}</h3>'
                  f'<div class="rng">{rng} &middot; {len(items)} experiments</div>'
                  f'<div class="ld">{desc}</div></div><div class="chips">{chips}</div></div>')

    fb = ""
    for v, c in sorted(counts.items(), key=lambda x: -x[1]):
        fb += f'<button class="fbtn" data-v="{v}" style="--c:{VCOL.get(v,"#94a3b8")}">{v} &middot; {c}</button>'

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Zero-Day &mdash; 95 experiments</title>
<style>{CSS}
.lane{{display:grid;grid-template-columns:250px 1fr;gap:18px;align-items:start;padding:16px 0;border-bottom:1px solid var(--line)}}
.lane:last-child{{border:0}}
.lane-m h3{{font-size:15px;margin-bottom:4px}}
.rng{{font:10.5px/1 ui-monospace,Menlo,monospace;color:var(--tx3)}}
.ld{{font-size:12.4px;color:var(--tx2);margin-top:7px;line-height:1.5}}
.chips{{display:flex;flex-wrap:wrap;gap:6px}}
.chip{{font:700 10.5px/1 ui-monospace,Menlo,monospace;padding:6px 8px;border-radius:6px;border:1px solid;
transition:transform .2s cubic-bezier(.2,.8,.2,1),filter .2s}}
.chip:hover{{transform:translateY(-2px) scale(1.08);filter:brightness(1.35)}}
.chip.dim{{opacity:.12;filter:grayscale(.8)}}
.filters{{display:flex;flex-wrap:wrap;gap:7px;margin-bottom:18px}}
.fbtn{{font:600 11.5px/1 inherit;padding:8px 13px;border-radius:999px;cursor:pointer;color:var(--tx2);
background:var(--card2);border:1px solid var(--line2);transition:all .2s}}
.fbtn:hover{{border-color:var(--c);color:#fff}}
.fbtn.on{{background:var(--c);border-color:var(--c);color:#04121e}}
.hero-stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(118px,1fr));gap:10px;margin:26px 0 8px}}
.st{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:15px 10px;text-align:center}}
.st .n{{font-size:26px;font-weight:750;font-variant-numeric:tabular-nums}}
.st .l{{font-size:9.5px;letter-spacing:.12em;text-transform:uppercase;color:var(--tx3);margin-top:4px}}
#tip{{position:fixed;z-index:99;max-width:300px;pointer-events:none;background:#0a0f19f2;border:1px solid var(--line2);
border-radius:11px;padding:12px 14px;font-size:12.5px;line-height:1.5;box-shadow:0 18px 50px #000b;opacity:0;
transition:opacity .16s;backdrop-filter:blur(9px)}}
#tip.on{{opacity:1}}
#tip .tv{{font:700 9.5px/1 ui-monospace,Menlo,monospace;letter-spacing:.12em;margin-bottom:7px}}
@media(max-width:820px){{.lane{{grid-template-columns:1fr;gap:11px}}}}
</style></head><body>
<div id="tip"></div><div class="wrap">
<header class="rv">
  <div class="kick">Zero-Day &middot; experiment archive</div>
  <h1>95 experiments, one page each</h1>
  <p class="hook">Every experiment is written for someone outside the field: what it is, a concrete example,
  the path we chose and what we rejected, what changed in the code, before and after, and a plain-language recap.
  Click any chip to open its page.</p>
  <div class="hero-stats">{''.join(
      f'<div class="st"><div class="n" style="color:{VCOL.get(v,"#38bdf8")}">{c}</div>'
      f'<div class="l">{esc(v.lower())}</div></div>' for v,c in sorted(counts.items(), key=lambda x:-x[1]))}
    <div class="st"><div class="n" style="color:#38bdf8">95</div><div class="l">experiments</div></div></div>
</header>
<section class="sec rv"><h2>Filter by verdict</h2><div class="filters" id="fl">{fb}
  <button class="fbtn" id="rst" style="--c:#64748b">reset</button></div></section>
<section class="sec rv"><h2>The archive</h2>{lanes}</section>
<div class="nav"><span></span><span class="mid">95 PAGES</span><span></span></div>
</div><script>
{JS}
const tip=document.getElementById('tip');
function tip_(e,t,v){{}}
window.tip=function(ev,t,v){{
  const c={{PASS:'#34d399',NEGATIVE:'#fb7185',CONTROL:'#60a5fa',PARTIAL:'#fbbf24',BUG:'#c084fc',
            WITHDRAWN:'#f43f5e',AUDIT:'#94a3b8',INFRA:'#64748b'}}[v]||'#eaf1fb';
  tip.innerHTML='<div class="tv" style="color:'+c+'">'+v+'</div>'+t;tip.classList.add('on');move(ev);}};
window.untip=function(){{tip.classList.remove('on')}};
function move(ev){{const r=tip.getBoundingClientRect();let x=ev.clientX+16,y=ev.clientY+16;
  if(x+r.width>innerWidth-12)x=ev.clientX-r.width-16;if(y+r.height>innerHeight-12)y=ev.clientY-r.height-16;
  tip.style.left=x+'px';tip.style.top=y+'px';}}
let act=null;
function ap(v){{act=v;document.querySelectorAll('.chip').forEach(c=>c.classList.toggle('dim',v!==null&&c.dataset.v!==v));
  document.querySelectorAll('.fbtn[data-v]').forEach(b=>b.classList.toggle('on',b.dataset.v===v));}}
document.querySelectorAll('.fbtn[data-v]').forEach(b=>b.onclick=()=>ap(act===b.dataset.v?null:b.dataset.v));
document.getElementById('rst').onclick=()=>ap(null);
</script></body></html>"""

# ---------- emit ----------
for i, e in enumerate(EXPS):
    open(os.path.join(OUT, f"{e['id']}.html"), "w", encoding="utf-8").write(page(e, i))
open(os.path.join(OUT, "index.html"), "w", encoding="utf-8").write(index())

print(f"wrote {len(EXPS)} experiment pages + index -> {OUT}")
from collections import Counter
print("verdicts:", dict(Counter(e["verdict"] for e in EXPS)))
print("with code change:", sum(1 for e in EXPS if e["code"].get("changed")))
print("with before/after:", sum(1 for e in EXPS if e.get("before_after")))
print("with xrefs:", sum(1 for e in EXPS if e.get("killed_by") or e.get("kills")))