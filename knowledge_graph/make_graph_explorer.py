"""
Interactive page to show a knowledge graph built by eval_rag_vs_graphrag.py (for demos and the defense).

Reads data/<EVAL_RUN>/graph.json and writes data/<EVAL_RUN>/explorer.html, a single HTML file that
works offline: entities coloured by type, search, filter by type, and a side panel with the
description and the relations of the selected entity. Entities without any relation are listed
under the graph (they still have a description).

Run (from the project root):
    EVAL_RUN=eval_run_v3 python knowledge_graph/make_graph_explorer.py
Open explorer.html#<entity> (e.g. explorer.html#Aidco) to start on one entity.
"""
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "data" / os.environ.get("EVAL_RUN", "eval_run")

COLORS = {"Organisation": "#9fd0ff", "Produit": "#9fe3b4", "Plateforme": "#7fd6c8", "Site": "#f5e17a",
          "Systeme": "#ffd28f", "Composant": "#ffc2a1", "Technologie": "#cbb8ff", "Processus": "#ffb3c4",
          "Jalon": "#f7a8e0", "Document": "#d9d9d9", "ApplicationNumerique": "#a8e6ff", "Role": "#e0c9a6",
          "Projet": "#c5e0a5"}


def box_width(name):
    return max(90, len(name) * 7.4 + 20)


def layout(entities, triplets):
    """Spring layout per connected component, components packed in rows (largest first)."""
    g = nx.Graph()
    g.add_edges_from((s, d) for s, _, d in triplets)
    comps = sorted(nx.connected_components(g), key=len, reverse=True)
    pos, x0, y0, row_h, max_w = {}, 0.0, 0.0, 0.0, 1800.0
    for comp in comps:
        sub = g.subgraph(comp)
        n = len(comp)
        scale = 80 * math.sqrt(n)
        p = nx.spring_layout(sub, k=2.2 / math.sqrt(n), iterations=300, scale=scale, seed=1)
        xs = [v[0] for v in p.values()]
        ys = [v[1] for v in p.values()]
        pad = max(box_width(k) for k in comp) / 2 + 30
        w, h = max(xs) - min(xs) + 2 * pad, max(ys) - min(ys) + 120
        if x0 + w > max_w and x0 > 0:
            x0, y0, row_h = 0.0, y0 + row_h, 0.0
        for k, (x, y) in p.items():
            pos[k] = (round(x0 + pad + x - min(xs)), round(y0 + 60 + y - min(ys)))
        x0, row_h = x0 + w, max(row_h, h)
    return pos, y0 + row_h


def main():
    g = json.load(open(RUN / "graph.json", encoding="utf-8"))
    entities, triplets, desc = g["entities"], g["triplets"], g.get("descriptions", {})
    pos, height = layout(entities, triplets)
    width = max([x + box_width(n) / 2 for n, (x, _) in pos.items()] + [800]) + 20
    nodes = [{"id": n, "type": t, "d": desc.get(n, ""), "x": pos[n][0], "y": pos[n][1]} if n in pos
             else {"id": n, "type": t, "d": desc.get(n, ""), "loose": True} for n, t in entities.items()]
    data = {"nodes": nodes, "edges": [{"s": s, "r": r, "t": d} for s, r, d in triplets],
            "w": round(width), "h": round(height) + 20}
    used = sorted({t for t in entities.values()}, key=lambda t: -sum(v == t for v in entities.values()))
    colors = {t: COLORS.get(t, "#eeeeee") for t in used}
    linked = sum(1 for n in nodes if not n.get("loose"))
    title = f"Engipedia knowledge graph – {g.get('articles', 38)} articles"
    sub = (f"{len(entities)} entities, {len(triplets)} relations, built with {g.get('llm', '?')} "
           f"and the schema of knowledge_graph/schema_fr.py. Search or click an entity to see its description and links.")
    html = (TEMPLATE.replace("__TITLE__", title).replace("__SUB__", sub)
            .replace("__INTRO__", f"{linked} entities have at least one relation and are drawn in the graph; "
                                  f"{len(entities) - linked} others have none yet and are listed below it.")
            .replace("__DATA__", json.dumps(data, ensure_ascii=False))
            .replace("__COLORS__", json.dumps(colors, ensure_ascii=False)))
    out = RUN / "explorer.html"
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({linked} drawn, {len(entities) - linked} listed)")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
:root{color-scheme:light dark;--bg:light-dark(#eef5f8,#0b1d26);--ink:light-dark(#0b1d26,#e6f1f5);--card:light-dark(#ffffff,#132c38);--line:light-dark(#6b8591,#8fb3c0);--hot:#e0245e;--mute:light-dark(#566e78,#9bbcc7)}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
header,.bar,.wrap,.loose{max-width:1500px;margin:auto;padding-left:16px;padding-right:16px}
header{padding-top:20px}h1{font-size:clamp(24px,3vw,36px);margin:0 0 4px}header p{margin:0;color:var(--mute);max-width:90ch}
.bar{padding-top:12px;padding-bottom:12px;display:flex;flex-wrap:wrap;gap:8px;align-items:center}
input{font:inherit;padding:9px 12px;min-height:42px;border:2px solid var(--line);border-radius:10px;background:var(--card);color:var(--ink);width:min(100%,320px)}
button{font:600 14px system-ui,sans-serif;min-height:42px;padding:0 14px;border-radius:10px;border:2px solid var(--line);background:transparent;color:var(--ink);cursor:pointer}
input:focus,button:focus-visible,.n:focus-visible{outline:3px solid var(--hot);outline-offset:2px}
.chip{display:inline-flex;gap:6px;align-items:center;font-size:13px;min-height:32px;padding:0 10px;border-radius:99px;border:1.5px solid var(--line)}
.chip[aria-pressed=false]{opacity:.35}.chip i{width:12px;height:12px;border-radius:3px;border:1px solid #0b1d26}
.wrap{display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:14px}
@media(max-width:1000px){.wrap{grid-template-columns:minmax(0,1fr)}}
.stage{background:var(--card);border-radius:14px;overflow:auto;max-height:78vh}
svg{display:block}
.n rect{stroke:#0b1d26;stroke-width:1;cursor:pointer}.n text{font:600 12.5px system-ui,sans-serif;fill:#0b1d26;pointer-events:none}
.e line{stroke:var(--line);stroke-width:1.3}.e text{font:10.5px system-ui,sans-serif;fill:var(--mute)}
.dim{opacity:.12}.hide{display:none}.on line{stroke:var(--hot);stroke-width:2.6}.on text{fill:var(--hot);font-weight:600}.sel rect{stroke:var(--hot);stroke-width:3.5}
aside{background:var(--card);border-radius:14px;padding:16px;align-self:start;position:sticky;top:10px}
aside h2{font-size:21px;margin:0 0 2px}aside ul{padding-left:18px;margin:6px 0}aside li{margin:3px 0}
.tag{color:var(--mute);font-size:13px}.desc{background:light-dark(#f3f7f9,#0f2430);border-left:4px solid var(--hot);padding:8px 10px;border-radius:6px}
.loose{padding-top:18px;padding-bottom:30px}.loose h2{font-size:18px;margin:0 0 8px}
.loose div{display:flex;flex-wrap:wrap;gap:6px}.loose button{font-weight:500;font-size:13px;min-height:32px;border-width:1px}
</style></head><body>
<header><h1>__TITLE__</h1><p>__SUB__</p></header>
<div class="bar"><input id="q" list="names" placeholder="Search an entity, e.g. CMF-CD" aria-label="Search an entity"><datalist id="names"></datalist>
<button id="reset" type="button">Show all</button><span id="chips"></span></div>
<div class="wrap"><div class="stage"><svg id="g" role="img" aria-label="Knowledge graph"></svg></div>
<aside id="info"><h2>Pick an entity</h2><p class="tag">__INTRO__</p><p class="tag">Arrows go from subject to object: <i>Kadjar → construit_sur → P32S</i>.</p></aside></div>
<section class="loose"><h2>Entities without relations</h2><div id="loose"></div></section>
<script>
{
const D=__DATA__, C=__COLORS__;
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const by=Object.fromEntries(D.nodes.map(n=>[n.id,n]));
const W=n=>Math.max(90,n.id.length*7.4+20),H=30;
const pt=(a,b)=>{const dx=b.x-a.x,dy=b.y-a.y,s=Math.min(dx?(W(a)/2+3)/Math.abs(dx):1e9,dy?(H/2+3)/Math.abs(dy):1e9);return [a.x+dx*s,a.y+dy*s]};
const g=document.getElementById('g');g.setAttribute('width',D.w);g.setAttribute('height',D.h);g.setAttribute('viewBox','0 0 '+D.w+' '+D.h);
let s='<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="context-stroke"/></marker></defs>';
D.edges.forEach((e,i)=>{const a=by[e.s],b=by[e.t];if(!a||!b||a.loose||b.loose)return;const[x1,y1]=pt(a,b),[x2,y2]=pt(b,a);
 s+='<g class="e" data-i="'+i+'"><line x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'" marker-end="url(#a)"/><text x="'+(x1+x2)/2+'" y="'+((y1+y2)/2-3)+'" text-anchor="middle">'+esc(e.r)+'</text></g>'});
D.nodes.filter(n=>!n.loose).forEach(n=>{s+='<g class="n" tabindex="0" role="button" aria-label="'+esc(n.id+' ('+n.type+')')+'" data-id="'+esc(n.id)+'" data-t="'+esc(n.type)+'"><rect x="'+(n.x-W(n)/2)+'" y="'+(n.y-H/2)+'" width="'+W(n)+'" height="'+H+'" rx="8" fill="'+(C[n.type]||'#eee')+'"/><text x="'+n.x+'" y="'+(n.y+4)+'" text-anchor="middle">'+esc(n.id)+'</text></g>'});
g.innerHTML=s;
document.getElementById('names').innerHTML=D.nodes.map(n=>'<option value="'+esc(n.id)+'">').join('');
document.getElementById('loose').innerHTML=D.nodes.filter(n=>n.loose).map(n=>'<button type="button" data-id="'+esc(n.id)+'" style="background:'+(C[n.type]||'#eee')+';color:#0b1d26">'+esc(n.id)+'</button>').join('');
const chips=document.getElementById('chips');
chips.innerHTML=Object.entries(C).map(([t,c])=>'<button class="chip" type="button" aria-pressed="true" data-t="'+esc(t)+'"><i style="background:'+c+'"></i>'+esc(t)+'</button>').join(' ');
const hidden=new Set();
chips.addEventListener('click',ev=>{const b=ev.target.closest('.chip');if(!b)return;const t=b.dataset.t;hidden.has(t)?hidden.delete(t):hidden.add(t);b.setAttribute('aria-pressed',!hidden.has(t));applyFilter()});
function applyFilter(){g.querySelectorAll('.n').forEach(el=>el.classList.toggle('hide',hidden.has(el.dataset.t)));
 g.querySelectorAll('.e').forEach(el=>{const e=D.edges[+el.dataset.i];el.classList.toggle('hide',hidden.has(by[e.s].type)||hidden.has(by[e.t].type))});
 document.querySelectorAll('#loose button').forEach(b=>b.classList.toggle('hide',hidden.has(by[b.dataset.id].type)))}
const info=document.getElementById('info'),intro=info.innerHTML;
function show(id){
 const rel=D.edges.map((e,i)=>[e,i]).filter(([e])=>e.s===id||e.t===id),near=new Set([id,...rel.flatMap(([e])=>[e.s,e.t])]),on=new Set(rel.map(([,i])=>i));
 g.querySelectorAll('.n').forEach(el=>{el.classList.toggle('dim',!near.has(el.dataset.id));el.classList.toggle('sel',el.dataset.id===id)});
 g.querySelectorAll('.e').forEach(el=>{const hit=on.has(+el.dataset.i);el.classList.toggle('dim',!hit);el.classList.toggle('on',hit)});
 const n=by[id];
 info.innerHTML='<h2>'+esc(n.id)+'</h2><p class="tag">Type: '+esc(n.type)+'</p>'+(n.d?'<p class="desc">'+esc(n.d)+'</p>':'<p class="tag">No description.</p>')
  +(rel.length?'<p>'+rel.length+' relation'+(rel.length>1?'s':'')+':</p><ul>'+rel.map(([e])=>'<li>'+esc(e.s)+' <b>'+esc(e.r)+'</b> '+esc(e.t)+'</li>').join('')+'</ul>':'<p class="tag">No relation for this entity.</p>');
 const el=g.querySelector('.n[data-id="'+CSS.escape(id)+'"]');if(el)el.scrollIntoView({block:'center',inline:'center',behavior:'smooth'});
}
function reset(){g.querySelectorAll('.n,.e').forEach(el=>el.classList.remove('dim','sel','on'));info.innerHTML=intro;document.getElementById('q').value=''}
g.addEventListener('click',ev=>{const n=ev.target.closest('.n');n?show(n.dataset.id):reset()});
g.addEventListener('keydown',ev=>{const n=ev.target.closest('.n');if(n&&(ev.key==='Enter'||ev.key===' ')){ev.preventDefault();show(n.dataset.id)}});
document.getElementById('loose').addEventListener('click',ev=>{const b=ev.target.closest('button');if(b)show(b.dataset.id)});
document.getElementById('q').addEventListener('input',ev=>{const v=ev.target.value.trim().toLowerCase();if(!v)return reset();const m=D.nodes.find(n=>n.id.toLowerCase()===v)||D.nodes.find(n=>n.id.toLowerCase().includes(v));if(m)show(m.id)});
document.getElementById('reset').addEventListener('click',reset);
const h=decodeURIComponent(location.hash.slice(1));if(h&&by[h])show(h);
}
</script></body></html>
"""

if __name__ == "__main__":
    main()
