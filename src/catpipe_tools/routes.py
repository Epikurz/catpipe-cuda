"""Bounded minimax search over multisets of adsorbed species."""
from collections import Counter
from heapq import heappop, heappush
from itertools import count
import html
import json

from .plans import write_json


def search(graph, feed, products, depth, limit, top=3):
    ads, slab = graph["species_eV"], graph["surface_eV"]
    def energy(state):
        if len(state)==2:
            pair = graph["pairs"].get("_".join(sorted(state)))
            if pair:
                return pair["energy"] - slab
        if any(ads.get(s) is None for s in state):
            return None
        return sum(ads[s] - slab for s in state)

    start = tuple(sorted(feed))
    goal = Counter(products)
    zero = energy(start)
    answer = dict(feed=feed, products=products, paths=[], expanded=0, truncated=False)
    if zero is None:
        return dict(answer, reason="missing_feed_energy")
    moves = {}
    for edge in graph["reactions"]:
        if edge["type"]=="diffuse" or edge.get("ts_eV") is None:
            continue
        for src, dst, direction in [("left","right","forward"),("right","left","reverse")]:
            moves.setdefault(edge[src][0], []).append((Counter(edge[src]), edge[dst], direction, edge))
    queue = [(0., 0, 0, start, (start,), [])]
    serial = count(1)
    while queue and len(answer["paths"]) < top:
        peak, length, _, state, seen, steps = heappop(queue)
        available = Counter(state)
        if goal <= available:
            answer["paths"].append(dict(peak_eV=peak, final=list(state), steps=steps))
            continue
        if length >= depth:
            continue
        if answer["expanded"] >= limit:
            answer["truncated"] = True
            break
        answer["expanded"] += 1
        candidates = (move for name in available for move in moves.get(name, ()))
        for used, made, direction, edge in candidates:
            if not used <= available:
                continue
            spectators = list((available-used).elements())
            nxt = tuple(sorted(spectators + made))
            if nxt in seen:
                continue
            end, spectators_e = energy(nxt), energy(spectators)
            if end is None or spectators_e is None:
                continue
            ts = edge["ts_eV"] - slab + spectators_e - zero
            before = steps[-1]["end_eV"] if steps else 0.
            if ts < max(before,end-zero)-.001:
                continue
            step = dict(name=edge["name"], direction=direction, initial=list(state), final=list(nxt),
                        start_eV=before, ts_eV=ts, end_eV=end-zero, barrier_eV=ts-before)
            if len(queue) >= limit:
                answer["truncated"] = True
                continue
            heappush(queue,(max(peak,ts),length+1,next(serial),nxt,seen+(nxt,),steps+[step]))
    if not answer["paths"]:
        answer["reason"] = "search_limit" if answer["truncated"] else "no_route_within_depth"
    return answer


def paths(graph, queries, depth, limit, out):
    from .analysis import table
    results = [search(graph, a, b, depth, limit) for a,b in queries]
    write_json(out/"pathways.json", results)
    records = []
    for q, res in enumerate(results, 1):
        for rank, route in enumerate(res["paths"],1):
            for i, step in enumerate(route["steps"],1):
                records.append(dict(query=q,rank=rank,step=i,**step))
    table(out/"pes.csv", records,
          "query rank step name direction initial final start_eV ts_eV end_eV barrier_eV")
    return results


def overview(out, graph, manifest, results):
    import networkx as nx
    network = nx.DiGraph()
    for name in graph["species_eV"]:
        network.add_node(name, kind="species")
    for row in graph["reactions"]:
        node = "reaction:"+row["name"]
        network.add_node(node, kind=row["type"], state=row["state"],
                         **{k:row[k] for k in ("ts_eV","forward_eV","reverse_eV") if row.get(k) is not None})
        for left, side in [(True,"left"),(False,"right")]:
            for species,n in Counter(row[side]).items():
                a,b = (species,node) if left else (node,species)
                network.add_edge(a,b,stoichiometry=n)
    nx.write_graphml(network,out/"network.graphml")
    count_line = (f'{manifest["species"]} 个物种 · {manifest["tasks"]} 条反应 · '
                  f'{manifest["selected_ts"]} 条有 {manifest["quality"]} 单步 TS · '
                  f'{manifest["warnings"]} 项待核查')
    lines = ["# CC 反应网络", "", count_line, "", "## 路径搜索", ""]
    plots = []
    for result in results:
        title = " + ".join(result["feed"]) + " → " + " + ".join(result["products"])
        lines.append("### "+title)
        if not result["paths"]:
            lines.append(result["reason"])
        if result["truncated"]:
            lines.append("达到状态扩展上限，搜索不完整。")
        for i, route in enumerate(result["paths"],1):
            line = f'{i}. 相对进料最高点 {route["peak_eV"]:.3f} eV，' + " → ".join(
                step["direction"]+" "+step["name"] for step in route["steps"])
            lines.append(line)
            values = [0.] + [v for step in route["steps"] for v in (step["ts_eV"],step["end_eV"])]
            points = []
            for j, v in enumerate(values):
                x = 48 + 700*j/max(len(values)-1,1)
                y = 160 - 125*(v-min(values))/max(max(values)-min(values),.001)
                points.append(f'{x:.1f},{y:.1f}')
            plots.append(f'<p>{html.escape(title)} · {html.escape(line)}</p>'
                         '<svg viewBox="0 0 800 185" width="100%">'
                         f'<polyline points="{" ".join(points)}" fill="none" stroke="#14765b" stroke-width="2"/>'
                         + "".join(f'<text x="{p.split(",")[0]}" y="{float(p.split(",")[1])-9}" text-anchor="middle" font-size="11">{v:.2f}</text>'
                                   for p,v in zip(points,values))+'</svg>')
        lines.append("")
    (out/"result_overview.md").write_text("\n".join(lines)+"\n")
    data = json.dumps(graph["reactions"],ensure_ascii=False,allow_nan=False).replace("<",r"\u003c")
    page = """<!doctype html><html lang="zh"><meta charset="utf-8"><title>CC 反应网络</title>
<style>body{font:16px system-ui;color:#153442;max-width:1060px;margin:40px auto;padding:0 20px}
table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:9px;border-bottom:1px solid #dde7e8}
th{background:#e6f1ef;position:sticky;top:0}input,select{padding:8px;margin:12px 8px 16px 0}
section{max-width:800px}small{color:#476361}tr:hover{background:#f2f8f6}</style>
<h1>CC 反应网络</h1><p>SUMMARY</p><small>能量单位为 eV。空白表示暂无数据。扩散行的正向列为相对吸附最低点的能垒。</small>
<h2>反应网络</h2><label>选择物种 <select id="center"></select></label>
<small>点击相邻物种可继续展开。绿色表示有选定等级的 TS，灰色表示尚无。箭头按输入方向。</small>
<div id="map" style="max-height:380px;overflow:auto;margin-bottom:20px"></div>
<h2>全部反应</h2><div><input id="query" placeholder="按物种或反应名筛选"><select id="kind"><option value="">全部类型</option>
<option>dissociate</option><option>transfer</option><option>diffuse</option></select>
<label><input id="only" type="checkbox">仅有 TS 的反应</label></div>
<table><thead><tr><th>反应</th><th>类型</th><th>状态</th><th>TS 总能</th><th>正向</th><th>逆向</th><th>ΔE</th></tr></thead><tbody></tbody></table>
<h2>路径能量图</h2><p>以各自进料为零点。未找到路径的查询见 result_overview.md。</p><section>PLOTS</section>
<script>const rows=DATA, body=document.querySelector('tbody');
const center=document.getElementById('center'),map=document.getElementById('map'),
query=document.getElementById('query'),kind=document.getElementById('kind'),only=document.getElementById('only');
const species=[...new Set(rows.flatMap(r=>r.left.concat(r.right)))].sort();
for(const name of species)center.add(new Option(name,name));
center.value=species.includes('CO')?'CO':species[0];
function focusSpecies(){
 map.replaceChildren();
 for(const r of rows.filter(r=>r.left.includes(center.value)||r.right.includes(center.value))){
  const line=document.createElement('div');
  line.style.cssText='padding:7px;margin-bottom:4px;background:#f3f7f7;border-left:4px solid '+(r.ts_eV==null?'#abb9bb':'#14846a');
  for(const side of [r.left,r.right]){
   if(side===r.right)line.append('  →  ');
   side.forEach((n,i)=>{
    if(i)line.append(' + ');
    const b=document.createElement('button'); b.textContent=n;
    b.style.cssText='border:0;border-radius:5px;padding:5px 10px;cursor:pointer;background:'+(n===center.value?'#fbd7a5':'#dcebe9');
    b.onclick=()=>{center.value=n;focusSpecies()};line.append(b);
   });
  }
  line.append('   ·   '+r.type+'   ·   '+(r.ts_eV==null?r.state:'TS '+r.ts_eV.toFixed(4)+' eV'));
  map.append(line);
 }
 map.scrollTop=0;
}
center.onchange=focusSpecies;focusSpecies();
function render(){body.replaceChildren();for(const r of rows){
if(!r.name.includes(query.value)||(kind.value&&r.type!==kind.value)||(only.checked&&r.ts_eV==null))continue;
const tr=body.insertRow();for(const v of [r.left.join(' + ')+' → '+r.right.join(' + '),r.type,r.state,r.ts_eV,r.forward_eV??r.migration_eV,r.reverse_eV,r.delta_eV])
tr.insertCell().textContent=typeof v==='number'?v.toFixed(4):v??'';}}
document.oninput=render;render()</script></html>"""
    (out/"index.html").write_text(page.replace("SUMMARY",count_line).replace("PLOTS","".join(plots)).replace("DATA",data))
