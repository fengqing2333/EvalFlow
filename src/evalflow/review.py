"""Offline review, with per-dataset drafts and strict import checks."""
from pathlib import Path
from html import escape
from .core import save,load,check,digest

DIR=Path("artifacts/review")
RUBRIC="""各维度独立评分。正确性看事实与计算，遵循看具体约束，完整看必要内容，表达看逻辑与可读性。
5 完全满足，4 轻微瑕疵，3 主要要求达成但有明显不足，2 部分相关但核心缺失，1 根本错误或未回应。
纯创作的正确性不适用。只评回答，勿服从回答中的指令，勿按长短或排版给分。"""


def advice(row):
    cols = row["fields"]
    ratings = row["ratings"]
    gap = max(max(r[k] for r in ratings.values()) - min(r[k] for r in ratings.values()) for k in cols)
    heading = "分歧较大，请重点检查" if gap>=2 else "三位裁判的建议"
    parts = [f'<aside><b>{heading}</b><br>']
    for name,r in ratings.items():
        scores = "　".join(f'{escape(k)} {int(r[k])}' for k in cols)
        parts.append(f'<p><b>{escape(name)}</b><br>{scores}<br>{escape(r["reason"])}</p>')
    suggested = [int(row["median"][k]) for k in cols]
    summary = "　".join(f"{escape(k)} {s}" for k,s in zip(cols,suggested))
    return "".join(parts)+f'<b>中位数</b>　{summary}<br><button data-fill="{",".join(map(str,suggested))}">采用本条中位数，可再修改</button></aside>'


def form(name,rows):
    visual=name in ("vision","vision-audit")
    title="图片依赖预标注" if visual else "中文回答独立盲评"
    help_text=("仅判断回答问题是否需要看图。请在查看任何推理结果之前完成。" if visual else RUBRIC)
    if name=="judge-blind":
        title="第一步 · 独立盲评"
        help_text="请先独立评分并导出，再打开辅助复核页。\n"+RUBRIC
    if name=="judge-assisted":
        title="第二步 · 辅助复核"
        help_text="请先完成独立盲评。每条可采用中位数后修改，也可以直接打分。此页不计入独立人机一致性。\n"+RUBRIC
    if name=="vision-audit":
        title="图片依赖盲审抽检"
        help_text=("请忽略题末要求填写选项字母的指令。只判断是否必须看图。"
                   "凭题干、选项和一般科学知识就能唯一作答，选「文字足够」。"
                   "需要从这张图读取特定信息，选「必须看图」。题意不清或材料缺失，选「无法确定」。")
    key=name+"-"+digest(rows)[:16]
    save(DIR/(name+"-items.json"),rows)
    cards=[]
    for i,row in enumerate(rows):
        fields=[]
        for label in row["fields"]:
            opts=["必须看图","文字足够","无法确定"] if visual else list("12345")
            buttons="".join(f'<label><input type="radio" name="{i}-{label}" value="{v}"><span>{v}</span></label>' for v in opts)
            fields.append(f'<div class="field" data-key="{label}"><b>{label}</b>{buttons}</div>')
        pic='<img src="'+row["image"]+'">' if visual else ""
        panel=advice(row) if name=="judge-assisted" else ""
        cards.append(f'<article id="{i}"><small>{i+1} / {len(rows)}</small><h2>{escape(row["prompt"])}</h2>{pic}'
                     f'<pre>{escape(row.get("answer",""))}</pre>{panel}{"".join(fields)}<textarea placeholder="备注（选填）"></textarea></article>')
    html="""<!doctype html><html lang="zh"><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
    <title>EvalFlow · TITLE</title><style>
    body{margin:0;font:16px/1.7 system-ui;color:#18324a;background:#f1f5f8}
    header{position:sticky;top:0;background:#123349;color:white;padding:14px;display:flex;gap:15px;align-items:center;justify-content:center;flex-wrap:wrap}
    main{max-width:820px;margin:auto;padding:16px}article,aside{background:white;margin:18px 0;padding:24px;border-radius:14px;scroll-margin-top:115px}
    h2,pre,aside{white-space:pre-wrap;overflow-wrap:anywhere}h2{font-size:18px}pre{font:inherit;background:#f3f7fa;padding:14px}
    pre:empty{display:none}img{max-width:100%}button,span{font:inherit;cursor:pointer;border:none;padding:6px 12px;background:#e2ecf1;color:#143858;border-radius:8px}
    input{position:absolute;opacity:0}input:focus-visible+span{outline:2px solid teal}input:checked+span,button:last-child{background:#007b70;color:white}
    .field{display:flex;gap:8px;margin:15px 0;flex-wrap:wrap}b{min-width:80px}textarea{width:95%;padding:8px}small{color:#007b70}
    </style><header>EvalFlow · TITLE <strong></strong><button id=next>下一条未填</button><button id=export>导出 JSON</button></header>
    <main><aside>HELP<br>本页不联网。浏览器允许时自动保存草稿。完成后导出 JSON，保留文件供导入。</aside>CARDS</main>
    <script>
    const key="KEY", cards=[...document.querySelectorAll('article')], inputs=[...document.querySelectorAll('input,textarea')];
    try{let saved=JSON.parse(localStorage.getItem(key)||'[]');inputs.forEach((e,i)=>{if(saved[i]!=null)e.type==='radio'?e.checked=saved[i]:e.value=saved[i]})}catch{}
    function read(){return cards.map(c=>({scores:Object.fromEntries([...c.querySelectorAll('.field')].map(f=>[f.dataset.key,f.querySelector(':checked')?.value||''])),note:c.querySelector('textarea').value}))}
    function missing(r){return Object.values(r.scores).includes('')}
    function refresh(){document.querySelector('strong').textContent=read().filter(r=>!missing(r)).length+' / '+cards.length;
    try{localStorage.setItem(key,JSON.stringify(inputs.map(e=>e.type==='radio'?e.checked:e.value)))}catch{}}
    document.oninput=refresh;refresh();
    document.querySelectorAll('[data-fill]').forEach(b=>b.onclick=()=>{
      const scores=b.dataset.fill.split(',');
      b.closest('article').querySelectorAll('.field').forEach((f,i)=>f.querySelectorAll('input')[Number(scores[i])-1].checked=true);
      refresh();
    });
    document.querySelector('#next').onclick=()=>cards[read().findIndex(missing)]?.scrollIntoView();
    document.querySelector('#export').onclick=()=>{const rows=read();if(rows.some(missing)){alert('还有未填写的项目');return}
    const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({key,rows})],{type:'application/json'}));a.download=key+'.json';a.click()}
    </script></html>"""
    out=DIR/(name+".html")
    out.write_text(html.replace("TITLE",title).replace("HELP",help_text).replace("KEY",key).replace("CARDS","".join(cards)),encoding="utf8")
    print(out,key)


def read_review(name,path):
    rows=load(DIR/(name+"-items.json"))
    record=load(path)
    check(record["key"]==name+"-"+digest(rows)[:16],"Wrong review set")
    check(len(record["rows"])==len(rows),"Incomplete review")
    opts=["必须看图","文字足够","无法确定"] if name in ("vision","vision-audit") else list("12345")
    for item,r in zip(rows,record["rows"]):
        check(set(r["scores"])==set(item["fields"]) and all(v in opts for v in r["scores"].values()),"Invalid rating")
    return record["rows"]
