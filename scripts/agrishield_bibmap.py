"""Generate a term co-occurrence map from a Dimensions bibliometric CSV.
Usage: python3 agrishield_bibmap.py INPUT.csv --out OUTPUT_DIRECTORY
Dependencies: numpy, scikit-learn, matplotlib.
"""
import argparse
from collections import Counter
import csv
from html import escape
from itertools import combinations
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import SpectralClustering

# Curated vocabulary: term labels and alternative spellings/expressions.
TERMS = {
    "Artisanal mining": r"ASGM|artisanal(?: and small[ -]scale)? (?:gold )?mining|small[ -]scale gold mining|garimpo\w*",
    "Alluvial mining": r"(?:alluvial|placer) (?:gold )?(?:mining|mine\w*)",
    "Acid mine drainage": r"acid (?:mine|rock) drainage",
    "Tailings": r"(?:mine |mining )?tailings",
    "Wastewater": r"waste[ -]?waters?|effluents?",
    "Deforestation": r"deforestation",
    "Land use": r"land[ -]use(?: change)?|land[ -]cover",
    "Mercury": r"mercury|Hg|MeHg|methylmercury",
    "Methylmercury": r"methyl[ -]?mercury|MeHg",
    "Arsenic": r"arsenic",
    "Cyanide": r"cyanides?|cyanidation",
    "Lead": r"lead concentrations?|lead levels?|lead (?:contamination|exposure)|Pb",
    "Cadmium": r"cadmium|Cd",
    "Copper": r"copper|Cu",
    "Zinc": r"zinc|Zn",
    "Chromium": r"chromium|Cr",
    "Manganese": r"manganese|Mn",
    "Iron": r"iron|Fe",
    "Surface water": r"surface[ -]waters?",
    "Groundwater": r"ground[ -]?waters?",
    "Drinking water": r"drinking[ -]waters?|potable water",
    "Sediment": r"sediments?",
    "Suspended material": r"total suspended solids|suspended (?:solids|sediment|particulate matter)",
    "Turbidity": r"turbidity|turbid waters?",
    "Soil": r"soils?",
    "Fish": r"fish(?:es)?|fish tissue",
    "Fish consumption": r"fish consumption|consumption of fish|fish intake|fish[ -]based diets?|eating fish",
    "Dietary exposure": r"dietary (?:intake|exposure)|food consumption|food[ -]chain",
    "Bioaccumulation": r"bioaccumulat\w*|bioconcentrat\w*",
    "Biomagnification": r"biomagnif\w*|trophic transfer|trophic level",
    "Health risk": r"human health risks?|health risk assessment|health risks?",
    "Risk indices": r"hazard quotients?|hazard index|cancer risk",
    "Ecological risk": r"ecological risks?|ecotoxic\w*",
    "Water quality index": r"water quality ind(?:ex|ices)|WQI",
    "Enrichment and contamination indices": r"enrichment factors?|geo[ -]?accumulation ind(?:ex|ices)|pollution load ind(?:ex|ices)",
    "Speciation": r"speciation|sequential extraction",
    "Atomic absorption": r"atomic absorption(?: spectr\w*)?|AAS",
    "ICP spectroscopy": r"ICP[ -]?(?:MS|OES|AES)|inductively coupled plasma",
    "Upstream / downstream": r"upstream|downstream",
    "Seasonality": r"seasonal\w*|wet season|dry season|rainy season",
    "Remote sensing": r"remote sensing|satellite (?:imag\w*|data)|Landsat|Sentinel[ -][12]",
    "Monitoring": r"monitoring|biomonitoring",
    "Spatial mapping": r"spatial distribution|geostatistic\w*|kriging|spatial mapping",
    "Remediation": r"remediat\w*|passive treatment|water treatment",
    "Irrigation": r"irrigat\w*",
    "Agriculture": r"agricultur\w*|farming|crops?",
    "Local communities": r"(?:local|rural|riverine|riparian) communit\w*|local populations?",
    "Indigenous peoples": r"indigenous (?:peoples?|communit\w*|populations?)",
    "Early warning": r"early[ -]warnings?|event[ -]triggered sampling|real[ -]time (?:alerts?|monitoring)",
}
SENSITIVE_CASE = {
    "Mercury": r"(?i:mercury|methyl[ -]?mercury)|Hg|MeHg",
    "Lead": r"(?i:lead concentrations?|lead levels?|lead (?:contamination|exposure))|Pb",
    "Cadmium": r"(?i:cadmium)|Cd", "Copper": r"(?i:copper)|Cu",
    "Zinc": r"(?i:zinc)|Zn", "Chromium": r"(?i:chromium)|Cr",
    "Manganese": r"(?i:manganese)|Mn", "Iron": r"(?i:iron)|Fe",
}
COLORS = ["#007b83", "#aa5522", "#6651a4", "#245d9c", "#527421"]


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        for header in reader:
            if {"Publication ID", "Title", "Abstract"} <= set(header):
                records, seen = [], set()
                for row in reader:
                    data = dict(zip(header, row))
                    pid = data.get("Publication ID", "").strip()
                    if pid and pid not in seen:
                        seen.add(pid)
                        records.append(data)
                return records
    raise ValueError("No Dimensions header with Publication ID, Title and Abstract.")


def analyse(records, minimum):
    patterns = {label: re.compile(
        r"(?<!\w)(?:" + SENSITIVE_CASE.get(label, pattern) + r")(?!\w)",
        0 if label in SENSITIVE_CASE else re.I) for label, pattern in TERMS.items()}
    freq, pairs = Counter(), Counter()
    for r in records:
        text = r["Title"] + " " + r["Abstract"]
        hits = sorted(k for k, p in patterns.items() if p.search(text))
        freq.update(hits)
        pairs.update(combinations(hits, 2))
    names = sorted((k for k in freq if freq[k] >= minimum), key=lambda k: (-freq[k], k))
    scores = {}
    ix = {k: i for i, k in enumerate(names)}
    for (a, b), n in pairs.items():
        if a in ix and b in ix and n >= 4:
            score = n / np.sqrt(freq[a] * freq[b])
            if score >= .17:
                scores[tuple(sorted((ix[a], ix[b])))] = (n, score)
    # Keep strongest links per term to make the view readable.
    keep = set()
    for i in range(len(names)):
        links = [k for k in scores if i in k]
        keep.update(sorted(links, key=lambda k: (-scores[k][1], k))[:4])
    # Related broad/narrow terms are retained; they can co-occur by construction.
    used = sorted(set(i for edge in keep for i in edge))
    if len(used) < 6:
        raise ValueError("Too few linked terms; try a smaller --min-papers or a larger corpus.")
    index = {i: j for j, i in enumerate(used)}
    edges = [(index[i], index[j], *scores[i, j]) for i, j in sorted(keep)]
    adjacency = np.zeros((len(used), len(used)))
    for i, j, _, s in edges:
        adjacency[i, j] = adjacency[j, i] = s
    groups = SpectralClustering(n_clusters=5, affinity="precomputed", random_state=42,
                                assign_labels="cluster_qr").fit_predict(adjacency + .00001)
    # Deterministic force layout. Similar terms attract; all nodes repel.
    rng = np.random.default_rng(42)
    pos = rng.normal(0, .45, (len(used), 2))
    for step in range(280):
        delta = pos[:, None, :] - pos[None, :, :]
        distance = np.maximum(np.linalg.norm(delta, axis=2), .01)
        disp = (delta * (.085**2 / distance**2 - adjacency * distance / .24)[:, :, None]).sum(axis=1)
        disp -= .14 * pos
        max_move = .1 * (1 - step / 280) + .002
        pos += disp * np.minimum(1, max_move / np.maximum(np.linalg.norm(disp, axis=1), .00001))[:, None]
    nodes = [{"name": names[i], "count": freq[names[i]], "group": int(groups[j]),
              "x": float(pos[j, 0]), "y": float(pos[j, 1])} for j, i in enumerate(used)]
    return nodes, edges, freq


def draw_png(path, nodes, edges, n, abstracts):
    fig, ax = plt.subplots(figsize=(13, 9), facecolor="#f5f9fa")
    fig.subplots_adjust(left=.07, right=.95, top=.83, bottom=.15)
    ax.set_facecolor("#f5f9fa")
    fig.text(.07, .935, "AgriShield | Research term map", fontsize=26, weight="bold", color="#163944")
    fig.text(.07, .894, f"Dimensions · Before screening · {n} publications · {abstracts} with abstracts",
             fontsize=13, color="#395864")
    for a, b, _, score in edges:
        x, y = nodes[a], nodes[b]
        ax.plot([x["x"], y["x"]], [x["y"], y["y"]], color="#75929e", alpha=.35,
                linewidth=.4 + score * 2, zorder=1)
    ax.scatter([r["x"] for r in nodes], [r["y"] for r in nodes],
               s=[38 + 2.2 * r["count"] for r in nodes], c=[COLORS[r["group"]] for r in nodes],
               edgecolor="white", linewidth=1.2, zorder=2)
    ax.margins(.18)
    ax.axis("off")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    occupied = []
    priorities = ["Mercury", "Artisanal mining", "Sediment", "Fish", "Fish consumption",
                  "Drinking water", "Remote sensing", "Turbidity", "Health risk",
                  "Tailings", "Surface water", "Lead", "Arsenic"]
    by_name = {r["name"]: r for r in nodes}
    for name in priorities:
        if name not in by_name:
            continue
        r = by_name[name]
        gap = 9 + np.sqrt(r["count"]) * .45
        for direction in (1, -1):
            ann = ax.annotate(name, (r["x"], r["y"]), xytext=(0, direction * gap),
                         textcoords="offset points", ha="center",
                         va="bottom" if direction > 0 else "top", color=COLORS[r["group"]],
                         fontsize=9, bbox=dict(fc="#f5f9fa", ec="none", alpha=.92, pad=1),
                         zorder=3)
            box = ann.get_window_extent(renderer).expanded(1.05, 1.15)
            if not any(box.overlaps(older) for older in occupied):
                occupied.append(box)
                break
            ann.remove()
    fig.text(.07, .092, "Larger circles = more papers  ·  Links = terms found together  ·  Colours = term clusters",
             color="#395864", fontsize=11)
    fig.text(.07, .062, "Selected terms only. Proximity does not establish causality or early-warning performance.",
             color="#395864", fontsize=10)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def draw_html(path, nodes, edges, n, abstracts, minimum):
    W, H = 1040, 650
    xx = [r["x"] for r in nodes]; yy = [r["y"] for r in nodes]
    xy = [(95 + 850 * (x-min(xx))/max(np.ptp(xx), .001),
           65 + 510 * (y-min(yy))/max(np.ptp(yy), .001)) for x,y in zip(xx, yy)]
    tag = []
    for a,b,count,score in edges:
        x,y = xy[a]; u,v = xy[b]
        tag.append(f'<line data-a="{a}" data-b="{b}" x1="{x:.1f}" y1="{y:.1f}" x2="{u:.1f}" y2="{v:.1f}" stroke-width="{1+4*score:.2f}"><title>{escape(nodes[a]["name"])} + {escape(nodes[b]["name"])}: {count} papers</title></line>')
    for i,r in enumerate(nodes):
        x,y=xy[i]; rad=4+np.sqrt(r["count"])*.65
        name=escape(r["name"])
        tag.append(f'<g class="node" data-i="{i}" tabindex="0" role="button" aria-label="{name}, {r["count"]} papers"><title>{name}: {r["count"]} papers</title><circle cx="{x:.1f}" cy="{y:.1f}" r="{rad:.1f}" fill="{COLORS[r["group"]]}"/><text fill="{COLORS[r["group"]]}" x="{x:.1f}" y="{y-rad-4:.1f}" class="{"" if i<9 else "minor"}">{name}</text></g>')
    data=json.dumps({"nodes":nodes,"edges":[[a,b,c,float(v)] for a,b,c,v in edges]},ensure_ascii=False).replace("<","\\u003c")
    html = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AgriShield research term map</title><style>
body{font:16px system-ui;margin:0;background:#f5f9fa;color:#163944}main{max-width:1280px;margin:auto;padding:28px}
h1{margin:0 0 8px}p{line-height:1.55}.layout{display:grid;grid-template-columns: minmax(0,3fr) minmax(220px,1fr);gap:18px}
svg,aside{width:100%;background:white;border:1px solid #d5e4e6;border-radius:12px;box-sizing:border-box}
aside{padding:16px} svg{min-height:360px}line{stroke:#75929e;opacity:.38}.node{cursor:pointer;outline:none}
circle{stroke:white;stroke-width:1.5}.node:focus circle{stroke:#163944;stroke-width:3}
text{text-anchor:middle;font-size:12px;paint-order:stroke;stroke:white;stroke-width:4px;stroke-linejoin:round;pointer-events:none}
.minor{display:none}.node:hover text,.selected text{display:block}.dim{opacity:.13}line.active{opacity:.9;stroke:#163944}
button,input{font:inherit;padding:6px;color:inherit}li{margin:7px 0}@media(max-width:850px){.layout{grid-template-columns:1fr}}
</style><main><h1>AgriShield | Research term map</h1>
<p>Dimensions · Before screening · <b>@@N@@ publications</b> · @@A@@ with abstracts · @@K@@ connected terms</p>
<p>Larger circles appear in more papers. Lines connect terms found together. Colours identify clusters. Hover or select a circle to inspect its connections.</p>
<p><label>Find a term <input id="query" list="terms" placeholder="e.g. Mercury"></label> <datalist id="terms"></datalist> <button id="reset">Reset</button></p>
<div class="layout"><svg viewBox="0 0 1040 650" role="group" aria-label="Interactive term network">@@SVG@@</svg>
<aside aria-live="polite"><h2 id="term">Select a term</h2><p id="count">See its publication count and top connections.</p><ol id="links"></ol></aside></div>
<p><b>Method:</b> A curated vocabulary was matched against titles and available abstracts; each term and pair counted once per publication. Terms needed at least @@MIN@@ papers; links needed at least four joint papers and cosine similarity of 0.17. Each term contributes up to four of its strongest links. Colours are computed from the resulting network.</p>
<p><b>Interpretation:</b> This is an exploratory map of search results. The search terms and vocabulary shape what appears. Narrow terms may overlap with broader ones (for example methylmercury and mercury). Co-occurrence does not establish causality or show that a signal works for early warning.</p></main>
<script>
const data=@@DATA@@, groups=[...document.querySelectorAll('.node')], lines=[...document.querySelectorAll('line')];
const q=document.querySelector('#query'), list=document.querySelector('#links'), term=document.querySelector('#term'), count=document.querySelector('#count');
data.nodes.forEach(r=>{const o=document.createElement('option');o.value=r.name;document.querySelector('#terms').append(o)});
function select(i){
 const near=new Set(), links=data.edges.filter(e=>e[0]===i||e[1]===i).sort((a,b)=>b[2]-a[2]);
 links.forEach(e=>near.add(e[0]===i?e[1]:e[0]));
 groups.forEach((g,j)=>{g.classList.toggle('dim',i>=0 && j!==i && !near.has(j));g.classList.toggle('selected',j===i)});
 lines.forEach(l=>{const yes=Number(l.dataset.a)===i||Number(l.dataset.b)===i;l.classList.toggle('dim',i>=0&&!yes);l.classList.toggle('active',yes)});
 list.replaceChildren();term.textContent=i<0?'Select a term':data.nodes[i].name;
 count.textContent=i<0?'See its publication count and top connections.':data.nodes[i].count+' papers contain this term.';
 links.forEach(e=>{const li=document.createElement('li');li.textContent=data.nodes[e[0]===i?e[1]:e[0]].name+' — '+e[2]+' papers together';list.append(li)});
}
groups.forEach((g,i)=>{g.onclick=()=>select(i);g.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();select(i)}}});
q.onchange=()=>{const v=q.value.trim().toLowerCase();select(v?data.nodes.findIndex(r=>r.name.toLowerCase().includes(v)):-1)};
document.querySelector('#reset').onclick=()=>{q.value='';select(-1)};
</script></html>"""
    for key, value in {"N":n,"A":abstracts,"K":len(nodes),"MIN":minimum,"SVG":"".join(tag),"DATA":data}.items():
        html=html.replace("@@"+key+"@@",str(value))
    path.write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, default=Path("bib_map_output"))
    parser.add_argument("--min-papers", type=int, default=8)
    args = parser.parse_args()
    records = load(args.input)
    nodes, edges, freq = analyse(records, args.min_papers)
    abstracts = sum(bool(r["Abstract"].strip()) for r in records)
    args.out.mkdir(parents=True, exist_ok=True)
    draw_html(args.out / "agrishield_bib_map.html", nodes, edges, len(records), abstracts, args.min_papers)
    draw_png(args.out / "agrishield_bib_map.png", nodes, edges, len(records), abstracts)
    print(f"{len(records)} publications, {abstracts} with abstracts, {len(nodes)} connected terms, {len(edges)} links")
    for cluster in sorted({r["group"] for r in nodes}):
        print(cluster + 1, [(r["name"], r["count"]) for r in nodes if r["group"] == cluster][:7])
    print("Selected warning terms:", {k: freq[k] for k in ["Remote sensing", "Turbidity", "Early warning"]})


if __name__ == "__main__":
    main()
