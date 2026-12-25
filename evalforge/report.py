"""Self-contained offline review page. All model and dataset text is untrusted."""

from html import escape

from evalforge.core import Example

HEAD = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>EvalForge | Answer review</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:32px 5%;max-width:1080px;background:#f3f5f8;color:#182740;font:16px/1.55 system-ui;overflow-wrap:anywhere}
header,nav,section,aside{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header{justify-content:space-between;font-size:20px}small,b,button{font:600 13px monospace}
aside{background:#10243e;color:white;border-radius:16px;padding:24px;margin:22px 0;justify-content:space-between}
strong{font-size:36px;display:block}aside small{color:#8fe5d1}
button,input{background:white;color:inherit;padding:10px 14px;border:1px solid #ccd4df;border-radius:8px;max-width:100%}
button{cursor:pointer}button[aria-pressed=true]{background:#163958;color:white}
article{background:white;border-radius:12px;margin:16px 0;padding:22px;border:1px solid #dae1eb}
b{background:#edf1f7;border-radius:6px;padding:5px 9px;margin-right:10px}
.regressed,.missed{color:#ac3025;background:#ffe8e2}.fixed,.passed{color:#006451;background:#d9f8ec}
h2{font-size:19px;margin:14px 0}section{align-items:start}section div{flex:1 1 210px;white-space:pre-wrap}
small{display:block;color:#556784;margin-bottom:6px}details{margin-top:16px;font-size:14px}summary{cursor:pointer}
</style><header><span>◆ EvalForge</span><small>ANSWER REVIEW / EXACT MATCH</small></header>"""

TAIL = """<script>
const buttons=document.querySelectorAll('button'),search=document.querySelector('input');
let filter='all';
function update(){
 let n=0;
 for(const card of document.querySelectorAll('article')){
 card.hidden=(filter!='all' && filter!=card.dataset.status) ||
 !card.textContent.toLowerCase().includes(search.value.toLowerCase());
 if(!card.hidden)n++;
 }
 document.querySelector('output').textContent=n+' shown';
 for(const b of buttons)b.setAttribute('aria-pressed',b.value===filter);
}
for(const b of buttons)b.onclick=()=>{filter=b.value;update()};
search.oninput=update;update();
</script></html>"""


def render(report: dict, examples: list[Example]) -> str:
    comp = report.get("comparison")
    score = report["metrics"]["exact_match"]
    summary = f"<div><small>CURRENT</small><strong>{score:.1%}</strong></div>"
    if comp:
        prev = comp["baseline_exact_match"]
        summary += f"<div><small>BASELINE</small><strong>{prev:.1%}</strong></div><div><small>CHANGE</small><strong>{(score - prev) * 100:+.1f} pp</strong></div>"
    cards = []
    for row, ex in zip(report["examples"], examples, strict=True):
        status = row.get(
            "status", "passed" if row["scores"]["exact_match"] else "missed"
        )
        fields = []
        if comp:
            fields.append(("Baseline", row["baseline_answer"]))
        fields.extend(
            [
                ("Current", row["answer"]),
                ("Accepted references", "\n".join(ex.references)),
            ]
        )
        cells = "".join(
            f"<div><small>{label}</small>{escape(value) or '<i>Empty answer</i>'}</div>"
            for label, value in fields
        )
        evidence = "<br>".join(map(escape, ex.evidence)) or "No evidence"
        scores = " / ".join(f"{escape(k)} {v:.3f}" for k, v in row["scores"].items())
        cards.append(
            (
                status,
                f"""<article data-status="{status}"><b class="{status}">{status.upper()}</b>{escape(ex.id)}
<h2>{escape(ex.question)}</h2><section>{cells}</section>
<details><summary>Evidence and scores</summary><p>{evidence}</p>{scores}</details></article>""",
            )
        )
    order = ["regressed", "missed", "fixed", "passed"]
    cards.sort(key=lambda pair: order.index(pair[0]))
    buttons = '<button value="all">All</button>'
    for key in order:
        count = sum(s == key for s, _ in cards)
        if count:
            buttons += f'<button value="{key}">{key.title()} {count}</button>'
    return (
        HEAD
        + f'<aside>{summary}</aside><nav>{buttons}<input type="search" aria-label="Search cases" placeholder="Search cases"><output></output></nav>'
        + "".join(card for _, card in cards)
        + TAIL
    )
