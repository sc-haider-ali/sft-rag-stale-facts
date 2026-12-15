"""Blind sheet for a second annotator: is the question answerable from the website? (docs/deviations.md, entry 42)

Writes to 06_paper/review_fixes/major/annotation/:
  annotation_sheet.xlsx   100 questions, empty label column (for the annotator)
  documents.html          all website documents with a search box, works offline (for the annotator)
  KEY_do_not_open.csv     existing labels (not for the annotator)
Run:  .venv/bin/python 04_evaluation/review_annotation_sheet.py
"""
import csv
import html
import json
import random
from collections import defaultdict
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "06_paper/review_fixes/major/annotation"
SEED, N = 20261214, 100
CHOICES = ["answerable", "not published", "opinion"]


def read(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


def main():
    sheet = OUT / "annotation_sheet.xlsx"
    if sheet.exists():
        raise SystemExit(f"{sheet} exists; delete it by hand if it is really empty")
    rng = random.Random(SEED)
    items = [t for t in read(ROOT / "04_evaluation/test_questions/test_set.jsonl") if t["kind"] != "guardrail"]
    yes, no = [t for t in items if t["kind"] == "answerable"], [t for t in items if t["kind"] == "no_answer"]
    k = round(N * len(yes) / len(items))
    pick = rng.sample(yes, k) + rng.sample(no, N - k)
    rng.shuffle(pick)

    wb = Workbook()
    ws = wb.active
    ws.title = "Questions"
    ws.append(["row", "question", "label", "where you found it (title of the document)", "comment (optional)"])
    for n, t in enumerate(pick, 1):
        ws.append([n, t["question"], None, None, None])
        ws.cell(n + 1, 2).data_type = "s"
        for c in range(1, 6):
            ws.cell(n + 1, c).alignment = Alignment(wrap_text=True, vertical="top")
        ws.cell(n + 1, 3).fill = PatternFill("solid", fgColor="FFF2CC")
    for c, w in zip("ABCDE", [6, 80, 18, 45, 40]):
        ws.column_dimensions[c].width = w
        ws[f"{c}1"].font = Font(bold=True)
    ws.freeze_panes = "A2"
    dv = DataValidation(type="list", formula1='"' + ",".join(CHOICES) + '"', allow_blank=True, showErrorMessage=True)
    ws.add_data_validation(dv)
    dv.add(f"C2:C{N + 1}")
    wb.save(sheet)

    with open(OUT / "KEY_do_not_open.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row", "id", "label_2", "label_3"])
        for n, t in enumerate(pick, 1):
            three = "answerable" if t["kind"] == "answerable" else {"not published": "not published", "opinion or comparison": "opinion"}.get(t["sub_kind"], "")
            w.writerow([n, t["id"], "answerable" if t["kind"] == "answerable" else "not answerable", three])

    rows = defaultdict(list)
    for r in read(ROOT / "02_dataset/tables/rows.jsonl"):
        rows[r["doc_id"]].append(r["text"])
    docs = [{"t": d.get("title") or "", "y": d.get("doc_year") or "", "u": d.get("url") or "",
             "x": d["text"] + ("\n\nTABLE ROWS\n" + "\n".join(rows[d["id"]]) if rows[d["id"]] else "")}
            for d in read(ROOT / "02_dataset/cleaned/docs.jsonl")]
    data = json.dumps(docs, ensure_ascii=False).replace("</", "<\\/")
    (OUT / "documents.html").write_text(PAGE.replace("@@N@@", html.escape(str(len(docs)))).replace("@@DATA@@", data), encoding="utf-8")
    print(len(pick), "questions;", k, "answerable;", len(docs), "documents")


PAGE = """<!doctype html><meta charset="utf-8"><title>Website documents</title>
<style>body{font:16px/1.5 sans-serif;max-width:60rem;margin:1rem auto;padding:0 1rem}input{font-size:1.1rem;width:100%;padding:.5rem;box-sizing:border-box}
details{border:1px solid #bbb;border-radius:6px;margin:.6rem 0;padding:.5rem .8rem}summary{cursor:pointer;font-weight:600}pre{white-space:pre-wrap;font:14px/1.45 sans-serif}
mark{background:#ffe066}.s{font-weight:400;color:#444;font-size:.9rem}</style>
<h1>Website documents (@@N@@)</h1>
<p>Type one or more words. A document is shown if it contains <b>all</b> of them. Click a result to read it. Try other words too
(fee, charges, dues) and English words for questions in another language.</p>
<input id="q" placeholder="for example: hostel charges" autofocus><p id="n"></p><div id="r"></div>
<script>const D=@@DATA@@;
const esc=s=>s.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const q=document.getElementById('q'),r=document.getElementById('r'),n=document.getElementById('n');
function go(){const w=q.value.toLowerCase().split(/\\s+/).filter(x=>x.length>1);r.textContent='';n.textContent='';if(!w.length)return;
const H=D.map(d=>{const l=(d.t+' '+d.x).toLowerCase();let s=0;for(const x of w){const c=l.split(x).length-1;if(!c)return null;s+=Math.min(c,5)+(d.t.toLowerCase().includes(x)?5:0)}return{d,s}}).filter(Boolean).sort((a,b)=>b.s-a.s);
n.textContent=H.length+' documents';
const re=new RegExp('('+w.map(x=>esc(x).replace(/[.*+?^${}()|[\\]\\\\]/g,'\\\\$&')).join('|')+')','gi');
for(const {d} of H.slice(0,60)){const e=document.createElement('details'),i=d.x.toLowerCase().indexOf(w[0]);
e.innerHTML='<summary>'+esc(d.t)+' '+esc(String(d.y))+'<br><span class="s">'+esc(d.x.slice(Math.max(0,i-80),i+160)).replace(re,'<mark>$1</mark>')+'</span></summary>';
e.addEventListener('toggle',()=>{if(e.open&&!e.dataset.f){e.dataset.f=1;const p=document.createElement('pre');p.innerHTML=esc(d.u)+'\\n\\n'+esc(d.x).replace(re,'<mark>$1</mark>');e.append(p)}});r.append(e)}}
let t;q.addEventListener('input',()=>{clearTimeout(t);t=setTimeout(go,200)});</script>"""

if __name__ == "__main__":
    main()
