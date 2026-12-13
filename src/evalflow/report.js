'use strict';
const $=id=>document.getElementById(id), esc=v=>String(v).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;'),
 pct=x=>x==null?'—':(100*x).toFixed(2)+'%', pp=x=>(x>0?'+':'')+(x*100).toFixed(2)+' pp',
 table=(heads,rows)=>'<table><tr>'+heads.map(x=>'<th>'+x+'</th>').join('')+'</tr>'+rows.map(a=>'<tr>'+a.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</table>',
 box=(h,s)=>'<section><h2>'+h+'</h2>'+s+'</section>', chart=id=>'<div class="plot" id="'+id+'"></div>',
 tiles=rows=>'<div class="stats">'+rows.map(([k,v])=>'<div class="tile">'+k+'<strong>'+v+'</strong></div>').join('')+'</div>',
 hint=t=>'<p class="hint">'+esc(t)+'</p>', raw=x=>'<pre>'+esc(JSON.stringify(x,null,2))+'</pre>',
 options=(id,labels)=>$(id).replaceChildren(...labels.map((s,i)=>new Option(s,i))),
 nav=['实验总览','阶段对比','错误分析','统计可靠性','推理性能','模型裁判','多模态评测','实验溯源'],
 groups=['持续答对','对转错','错转对','持续答错'], colors=['#078474','#4377cc','#ce7743','#9462bd'],
 extra=db.extra, tips=db.demo.tips, app=$('app');
let page=0, group=1, d,p;
function plot(id,data,layout={}){
 const axis={gridcolor:'#e8edf3',automargin:true,zeroline:false};
 Plotly.newPlot(id,data,{font:{family:'Segoe UI, Microsoft YaHei',size:12,color:'#445e77'},margin:{l:45,t:18,r:18,b:42},
 colorway:colors,showlegend:data.length>1,legend:{orientation:'h',y:-.24},xaxis:{...axis,type:'category'},yaxis:axis,...layout},
 {responsive:true,displayModeBar:false,showLink:false});
}
const trace=(name,x,y,type='bar')=>({name,x,y,type,mode:'lines+markers',line:{width:3},marker:{size:9}});
const accuracy={tickformat:'.0%',gridcolor:'#e8edf3',automargin:true};
const matrix=()=>'<div class="matrix" id="groups">'+groups.map((t,i)=>'<button data-id="'+i+'" class="'+(i===group?'active':'')+'">'+t+'<strong>'+p['ABCD'[i]]+'</strong></button>').join('')+'</div>';
function stages(){
 const norm=$('metric').selectedIndex===1;
 const sets=db.datasets.filter(x=>x.config.task===d.config.task);
 const series=sets.map(x=>{
  const s=x.stages, y=s.map(r=>norm?r.norm:r.acc),ci=s.map(r=>norm?r.norm_ci:r.ci);
  return {...trace(x.config.model,s.map(r=>r.step.slice(4)),y,'scatter'),error_y:{type:'data',symmetric:false,array:y.map((v,i)=>ci[i][1]-v),arrayminus:y.map((v,i)=>v-ci[i][0]),thickness:1.4}};
 });
 plot('trend',series,{yaxis:accuracy});
 $('trend').on('plotly_click',ev=>{
  const i=ev.points[0].curveNumber;
  $('dataset').selectedIndex=db.datasets.indexOf(sets[i]);select(true);
 });
}
function overview(){
 const net=p.C-p.B;
 const headline=box('', '<div class="row"><div><h2>正确题数净变化 '+(net>=0?'+':'')+net+'，哪些题从对变错？</h2><p>'+p.C+' 道错转对，另有 '+p.B+' 道对转错。按相同题目配对比较。</p></div><button id="go">查看对转错　→</button></div>').replace('<section>','<section class="hero">');
 const stage=box('训练步数与准确率','<select id="metric" aria-label="曲线指标"><option>原始准确率</option><option>长度归一化准确率</option></select>'+chart('trend')+hint('误差线为 95% 区间。点击数据点切换模型。'));
 const stats=tiles([['配对题数',p.n],['准确率净变化',pp(p.delta)],['正确性翻转',pct(p.flip)],['预测选项改变',pct(p.changed/p.n)]]);
 app.innerHTML=(page===0?headline:'')+stats+'<div class="grid">'+stage+box('逐题转移 · 原始评分',matrix()+hint('点击任意分组查看'+(db.public?'交互示例':'逐题证据'))+hint('净变化区间 '+p.ci.map(pp).join(' 至 ')))+'</div>'+
 box('阶段明细 · '+esc(d.label),table(['训练步数','正确','准确率','95% 区间','长度归一化','敏感题'],d.stages.map(s=>[s.step.slice(4),s.correct,pct(s.acc),s.ci.map(pct).join(' – '),pct(s.norm),s.sensitive])))+
 (page===0?box('实验覆盖',tiles([['文本预测',db.datasets.reduce((n,x)=>n+x.config.size*x.stages.length,0)],['训练阶段实验',db.datasets.reduce((n,x)=>n+x.stages.length,0)],['裁判评分',extra.panel?extra.panel.count*3:'—'],['图文预测',extra.vision?extra.vision.total.count*3:'—']])+
 (extra.vision?hint('ScienceQA · 配原图比纯文字 '+pp(extra.vision.total.comparisons.image.delta)):'')+(extra.panel?hint('中文裁判 · '+extra.panel.large_gap+' 条回答存在至少 2 分的维度分歧'):''))
 :box('阶段配对',table(['比较','净变化','对转错','错转对','p','Holm p'],d.pairs.map(r=>[d.stages[r.i].step+' → '+d.stages[r.j].step,pp(r.delta),r.B,r.C,r.p.toPrecision(3),r.p_holm?.toPrecision(3)??'—']))));
 if($('go'))$('go').onclick=()=>{group=1;show(2)};
 stages();$('metric').onchange=stages;
}
function examples(){
 const data={};
 db.demo.questions.forEach((q,i)=>{
  const g=Math.floor(i/2),wrong=(q.gold+1)%4;
  const points=[g<2?q.gold:wrong,wrong,g%2?wrong:q.gold].map((pred,j)=>{
   const scores=q.options.map((_,k)=>k===pred?-.2:k===(pred+1)%4&&i%2?-.25:-1-k/10);
   const n=scores.map((v,k)=>v/q.options[k].length);
   return {pred,norm:n.indexOf(Math.max(...n)),scores};
  });
  data['Demo-'+(i+1)]={...q,points,group:g};
 });return data
}
function errors(){
 const data=db.public?examples():d.data;
 const ids=Object.keys(data).filter(id=>db.public?data[id].group===group:p.groups[id]==='ABCD'[group]);
 app.innerHTML=(db.public?'<div class="warn">交互示例，不计入正式实验。矩阵为真实汇总，右侧为自制题和模拟分数，固定演示首末两阶段。</div>':'')+
 '<div class="duo">'+box('真实统计 · '+esc(d.label),matrix()+'<h3>'+groups[group]+'</h3><input id="search" placeholder="题目或编号"><select id="flag" aria-label="筛选"></select><p id="hits"></p><select size="7" id="sample" aria-label="样本列表"></select>')+
 box(db.public?'自制交互示例 · 模拟分数':'逐题证据','<div id="case"></div>')+'</div>';
 const indices=db.public?[0,2]:[p.i,p.j];
 const gap=r=>{let s=[...r.scores].sort((x,y)=>y-x);return s[0]-s[1]};
 options('flag',['全部','评分敏感','错选项漂移','后期低分差 ≤ 0.1','持续答错（全部阶段）']);
 function view(){
  const id=$('sample').selectedOptions[0]?.textContent,r=data[id];
  if(!r){$('case').textContent='没有匹配记录';return}
  const abc=i=>String.fromCharCode(65+i);
  $('case').innerHTML='<b>'+esc(id)+' · 正确选项 '+abc(r.gold)+'</b><pre>'+esc(r.prompt)+'</pre>'+
   table(['阶段','预测','归一化预测','分差'],r.points.map((x,i)=>[db.public?'示例 '+(i+1):d.stages[i].step,abc(x.pred),abc(x.norm),gap(x).toFixed(4)]))+
   hint('候选分数 · 原始 / 长度归一化')+table(['选项',...indices.map(i=>db.public?'示例 '+(i+1):d.stages[i].step)],r.options.map((c,k)=>['<pre>'+abc(k)+'. '+esc(c)+'</pre>',...indices.map(j=>{const s=r.points[j].scores[k];return s.toFixed(4)+' / '+(s/Array.from(c).length).toFixed(4)})]))+
   (db.public?'':hint('原始下标 '+r.index)+indices.map(j=>'<code>runs/flow/'+d.stages[j].run+'/'+r.shard+'/valid.json</code>').join('<br>'));
 }
 function filter(){
  const list=ids.filter(id=>{const r=data[id],[a,b]=indices.map(i=>r.points[i]);return (id+' '+r.prompt).toLowerCase().includes($('search').value.toLowerCase())&&
   [true,a.pred!==a.norm||b.pred!==b.norm,group===3&&a.pred!==b.pred,gap(b)<=.1,r.points.every(x=>x.pred!==r.gold)][$('flag').selectedIndex]});
  $('hits').textContent=(db.public?'示例 ':'匹配 ')+list.length+' 条';options('sample',list);$('sample').selectedIndex=list.length?0:-1;view()
 }
 $('sample').onchange=view;$('search').oninput=filter;$('flag').onchange=filter;filter()
}
function stats(){
 const rows=Object.entries(p.stability||{});
 app.innerHTML=tiles([['配对净变化',pp(p.delta)],['95% 区间',p.ci.map(pp).join(' ～ ')],['McNemar p',p.p.toPrecision(3)],['Holm p',p.p_holm?.toPrecision(3)??'—']])+
 box('抽样规模与稳定性',rows.length?chart('sampling')+table(['题量','中央 95% 范围','平均绝对误差','排名翻转','持平'],rows.map(([n,x])=>[n,x.interval.map(pp).join(' – '),pp(x.mean_abs_error),pct(x.reversed),pct(x.ties)]))+hint('每档无放回抽样 1,000 次。'):'样本不足，未运行稳定性实验。')+
 box('指标说明',hint('按题配对 Bootstrap 10,000 次，种子 42。相邻阶段仅供探索。')+tips.slice(0,5).map(hint).join(''));
 if(rows.length)plot('sampling',['reversed','mean_abs_error'].map((k,i)=>trace(['排名翻转','差值绝对误差均值'][i],rows.map(x=>x[0]),rows.map(x=>x[1][k]),'scatter')),{yaxis:accuracy})
}
function perf(){
 const rows=db.performance[d.config.model]||[], batches=rows.filter(x=>/^\d+$/.test(x.name));
 app.innerHTML=hint('固定 ARC-Easy 200 题与末期权重。横轴为批大小，吞吐量不含加载。')+'<div class="duo">'+box('评分吞吐量 · 题/秒',chart('speed'))+box('显存峰值 · MiB',chart('peak'))+'</div>'+
 box('精度、提示词与批量对照',table(['条件','正确','预测变化','题/秒','加载秒','评分秒','总秒','MiB'],rows.map(x=>[esc(x.name),x.correct,x.changed,x.speed,x.load,x.sec,x.wall,x.peak]))+hint(tips[5])+
 db.changes.filter(c=>c.model===d.config.model).map(c=>'<details><summary>'+esc(c.id)+' · batch 1 → '+c.batch+'</summary>'+raw(c)+'</details>').join(''));
 for(const k of ['speed','peak'])plot(k,[trace(k,batches.map(x=>x.name),batches.map(x=>x[k]),'scatter')]);
}
function judges(){
 const a=extra.panel;
 if(!a){app.innerHTML=hint('本次没有三裁判数据');return}
 const pairs=Object.keys(a.pairs), keys=['正确性','遵循','完整','表达'], names=Object.keys(extra.distribution);
 const rows=map=>table(['对照','维度','数量','完全一致','±1 分内','加权 κ','MAE'],Object.entries(map).flatMap(([name,r])=>keys.filter(k=>r[k]).map(k=>{
  const x=r[k];return [esc(name),k,x.n,pct(x.exact),pct(x.within_one),x.kappa?.toFixed(3)??'—',x.mae.toFixed(2)]})));
 const h=a['ai-reviewed']||a.independent;
 app.innerHTML=tiles([['匿名回答',a.count],['机器评分',a.count*3],['分差 ≥ 2',a.large_gap],['复核调整回答',a.revised??'—']])+
 '<div class="duo">'+box('裁判两两一致性 · 加权 κ',chart('heat')+hint('A、B、C 依次为 '+pairs.join('；')))+box('各维度合计评分分布',chart('dist'))+'</div>'+
 box('评分混淆矩阵','<select id="judge"></select><select id="dim"></select>'+chart('conf')+hint('纵轴为第一位裁判，横轴为第二位。每格为回答数量。'))+
 box('按维度对照',hint(tips[3])+rows(a.pairs))+
 (h?box(a.independent?'独立盲评':'AI 辅助评分与人工审查',hint(a.independent?'仅含独立评分。':'20 条回答的参考分由 AI 辅助、人工审查。不能作为独立人工金标准。另 40 条基于三裁判建议复核。')+rows(h)+(a.edits?'<h3>各维度修改项数</h3>'+chart('edits'):'') ):'')+
 (extra.disputes?box('分歧案例 · 仅本机','<select id="dispute"></select><div id="evidence"></div>'):'')+
 box('复评与长度相关性','<details><summary>展开统计</summary>'+raw({length:a.length_rho,stability:extra.stability})+'</details>');
 function heat(id,x,y,z){plot(id,[{type:'heatmap',x,y,z,colorscale:[[0,'#ebf5f4'],[1,'#037667']],showscale:false,texttemplate:'%{z}',xgap:3,ygap:3}],{yaxis:{type:'category',autorange:'reversed'}})}
 heat('heat',keys,['A','B','C'],pairs.map(n=>keys.map(k=>a.pairs[n][k]?.kappa?.toFixed(3)??null).map(v=>v===null?null:Number(v))));
 plot('dist',names.map(n=>trace(n,[1,2,3,4,5],extra.distribution[n])));
 if(a.edits)plot('edits',[trace('修改项',keys,keys.map(k=>a.edits[k]||0))]);
 options('judge',pairs);options('dim',keys);
 function update(){const z=a.pairs[pairs[$('judge').selectedIndex]][keys[$('dim').selectedIndex]].confusion;heat('conf',[1,2,3,4,5],[1,2,3,4,5],z)}
 $('judge').onchange=$('dim').onchange=update;update();
 if(extra.disputes){
  options('dispute',extra.disputes.map((_,i)=>'案例 '+(i+1)));
  $('dispute').onchange=()=>{$('evidence').innerHTML=raw(extra.disputes[$('dispute').selectedIndex])};$('dispute').onchange()
 }
}
function vision(){
 const v=extra.vision;if(!v){app.innerHTML=hint('未加载正式图文对照');return}
 const sets=[['全部',v.total],...Object.entries(v.by_label)], ks=['text','image','wrong'], ns=['纯文字','原图','错配图'],a=v.annotation;
 app.innerHTML=tiles([['题数',v.total.count],...ks.map((k,i)=>[ns[i],pct(v.total.correct[k]/v.total.count)])])+
 box('ScienceQA · 输入条件与准确率',chart('imageplot')+table(['分组','题数','配原图净变化','95% 区间','无效输出（文字 / 原图 / 错配）'],sets.map(([n,r])=>[esc(n),r.count,pp(r.comparisons.image.delta),r.comparisons.image.ci.map(pp).join(' – '),ks.map(k=>r.invalid[k]).join(' / ')]))+
 hint(a.method==='human'?'全人工分组。':'同一模型分别看纯文字与图文。复核 '+a.conflicts+' 条分歧或不确定题，另抽检 '+a.sampled+' 条一致题，其中 '+a.matches+' 条吻合。其余 '+a.machine_only+' 条沿用机器标签。分组结果仅供探索。'))+
 (extra.cases?box('逐题核查','<select id="vf"></select><select id="vs"></select><div id="vc"></div>'):hint('原图与题面仅在本机显示。'));
 plot('imageplot',ks.map((k,i)=>trace(ns[i],sets.map(x=>x[0]),sets.map(x=>x[1].correct[k]/x[1].count))),{yaxis:accuracy});
 if(!extra.cases)return;
 options('vf',['全部','原图帮助答对','原图干扰答错','无效输出','必须看图','文字足够']);
 function filter(){
  const rows=extra.cases.filter(x=>[true,!x.text.correct&&x.image.correct,x.text.correct&&!x.image.correct,ks.some(k=>x[k].prediction===null),x.label==='必须看图',x.label==='文字足够'][$('vf').selectedIndex]);
  options('vs',rows.map(x=>'test ['+x.source.index+']'));
  $('vs').onchange=()=>{
   const x=rows[$('vs').selectedIndex];
   $('vc').innerHTML=x?'<pre>'+esc(x.source.prompt)+'</pre><div class="duo"><div>原图<br><img alt="原图" src="'+x.picture+'"></div><div>错配图<br><img alt="错配图" src="'+x.noise+'"></div></div>'+table(['条件','输出','预测','标签'],ks.map((k,i)=>[ns[i],esc(x[k].raw),esc(x[k].prediction),esc(x.source.gold)])):'没有匹配记录'
  };$('vs').onchange()
 }
 $('vf').onchange=filter;filter()
}
function proof(){
 app.innerHTML=box('冻结协议',table(['参数','运行值'],Object.entries(d.config).map(([k,v])=>[esc(k),esc(v)]))+hint('lm-eval '+d.framework+' · 每次配对固定任务与模型规模。'))+
 box('权重、样本摘要与运行编号',raw({dataset:d.dataset,manifest:d.manifest,stages:d.stages,environment:d.environment}))+box('离线复核','<code>evalflow audit --experiment artifacts/matrix/full.json</code>'+hint('复现命令及上游来源见 docs/reproduce.md。'))
}
function show(i){
 page=i;d=db.datasets[$('dataset').selectedIndex];p=d.pairs[$('pair').selectedIndex];
 $('title').textContent=nav[i];$('filters').hidden=[5,6].includes(i);$('pair').hidden=[4,7].includes(i);
 document.querySelectorAll('nav button').forEach((b,j)=>b.classList.toggle('active',j===i));
 app.querySelectorAll('.js-plotly-plot').forEach(el=>Plotly.purge(el));
 [overview,overview,errors,stats,perf,judges,vision,proof][i]();
 app.querySelectorAll('#groups button').forEach(b=>b.onclick=()=>{group=+b.dataset.id;show(2)});
 window.scrollTo(0,0)
}
function select(preserve=false){
 d=db.datasets[$('dataset').selectedIndex];const index=$('pair').selectedIndex;
 options('pair',d.pairs.map(r=>d.stages[r.i].step.slice(4)+' → '+d.stages[r.j].step.slice(4)+' 步'));
 if(preserve&&index>=0&&index<d.pairs.length)$('pair').selectedIndex=index;
 show(page)
}
$('mode').textContent=db.public?'公开汇总　/　PUBLIC':'本机完整报告　/　LOCAL';
document.querySelector('nav').innerHTML=nav.map((n,i)=>'<button><em>0'+(i+1)+'</em>'+n+'</button>').join('');
document.querySelectorAll('nav button').forEach((b,i)=>b.onclick=()=>show(i));
options('dataset',db.datasets.map(x=>x.label));$('dataset').onchange=()=>select(true);$('pair').onchange=()=>show(page);select();
