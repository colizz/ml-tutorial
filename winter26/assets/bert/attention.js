/* Inspect the two BERT forward passes from chapter 2.
   Single: 12×12×7×135, with [query (64), key (64), weights (7)] per row.
   Pair: 12×12×13×13, full attention matrices. No rounding during export. */
'use strict';
const $ = id => document.getElementById(id);
const all = selector => document.querySelectorAll(selector);
const range = n => Array.from({length:n}, (_,i)=>i);
const pair = document.body.dataset.mode === 'head';
const tokens = ['[CLS]', 'time', 'flies', 'like', 'an', 'arrow', '[SEP]'];
if (pair) tokens.push('fruit', 'flies', 'like', 'a', 'banana', '[SEP]');
const n = tokens.length, stride = pair ? n : 135;
const data = new Float32Array(Uint8Array.from(atob(encoded),c=>c.charCodeAt(0)).buffer);
if (data.length !== 144*n*stride) throw Error('注意力数据长度不匹配');
const colors = ['#406585','#914930','#55653d','#9c465c','#735782','#4b668b','#85532b','#547437','#18605c','#9d4c36','#4a5986','#9e3659'];
const opts = count=>range(count).map(i=>'<option>'+i+'</option>').join('');
let layer, heads, primary, multi, dim, source, target, rows, cols, mode, hover;
const offset = (head,i) => ((layer*12 + head)*n + i)*stride;
const weight = (head,i,j) => data[offset(head,i)+stride-n+j];
const q = d => data[offset(primary,source)+d];
const k = d => data[offset(primary,target)+64+d];
const name = i => tokens[i] + (pair ? '<small>' + (i<7?'A':'B') + '</small>' : '');
const pct = v => (v*100).toFixed(3)+'%';
const fmt = v => v.toFixed(4);
const visibleWeight = (i,j) => heads.reduce((total,h)=>total+weight(h,i,j),0) / heads.length;
$('layer').innerHTML = opts(12);
$('layer').onchange = () => {layer=+$('layer').value; paint()};
$('heads').innerHTML = range(12).map(h=>'<button title="头 '+h+'" data-h="'+h+'">'+h+'</button>').join('');
$('heads').onclick = e => {
  if (!e.target.matches('button')) return;
  const h = +e.target.dataset.h;
  if (multi && heads.includes(h)) {
    if (heads.length===1) return;
    heads= heads.filter(v=>v!==h);
    primary = heads[heads.length-1];
  } else {
    heads = multi ? heads.concat(h) : [h];
    primary = h;
  }
  paint();
};
if (pair) {
  $('filters').innerHTML = '<select id="filter" aria-label="句子范围"><option value="all">两句全部</option><option value="aa">A → A</option><option value="ab">A → B</option><option value="ba">B → A</option><option value="bb">B → B</option></select><button id="multi">多选头</button><button id="every">全部头</button>';
  $('multi').onclick = ()=>{multi=!multi; if(!multi) heads=[primary]; paint()};
  $('every').onclick = ()=>{multi=true; heads=range(12); paint()};
  $('filter').onchange = ()=>{mode=$('filter').value; build();paint()};
  $('help').textContent = '在两列中悬停或点选词，查看从左到右的注意力。切换句子范围，或多选几个头对比。';
  document.querySelector('footer').textContent = 'A · time flies like an arrow　　B · fruit flies like a banana　　筛选只改变可见区域，权重仍对完整序列归一化。';
} else {
  $('help').textContent = '分别选择左右两列的词。连线越粗，注意力越高。悬停或点按色块，查看第 i 维的乘积。';
  document.querySelector('footer').textContent = '先把 64 个分量的乘积相加，再除以 √64。对同一查询的 7 个分数做 softmax，就得到指向各个词的注意力。';
}

function reset() {
  layer=0; heads=[8]; primary=8; multi=false; dim=0; source=2; target=5; mode='all'; hover=null;
  $('layer').value=0;
  if (pair) $('filter').value='all';
  build();paint();
}
$('reset').onclick = reset;
function follow(el, fn, out) {
  el.onpointerenter=e=>{if(e.pointerType!=='touch') fn()};
  el.onclick=el.onfocus=fn;
  if (out) el.onpointerleave=el.onblur=out;
}
function build() {
  const get = type=>range(n).filter(i=>mode==='all'||(i<7?'a':'b')===type);
  rows=get(mode[0]);cols=get(mode[1]);
  if(!rows.includes(source)) source=rows.find(i=>tokens[i]==='flies');
  if(!cols.includes(target)) target=cols.find(i=>tokens[i]==='banana') ?? 5;
  const height=Math.max(rows.length,cols.length);
  document.querySelector('.web').style.setProperty('--n',height);
  $('arcs').setAttribute('viewBox','0 0 100 '+height*30);
  for (const [id,indices] of [['query',rows],['key',cols]]) {
    $(id).replaceChildren();
    for (const i of indices) {
      const b=document.createElement('button');
      b.className='tok'+(i>6?' second':'')+(tokens[i][0]==='['?' special':'')+(i===7&&mode==='all'?' split':'');
      b.textContent=tokens[i]; b.dataset.index=i;
      b.setAttribute('aria-label',(id==='query'?'查询':'键')+' · '+tokens[i]+' · '+i);
      follow(b,()=>{
        if (id==='query') source=i; else target=i;
        hover=id; paint();
      },()=>{hover=null;drawLinks()});
      $(id).append(b);
    }
  }
  if (pair) buildMatrix(); else buildVectors();
}
function drawLinks() {
  const links=[];
  for (const [a,i] of rows.entries()) {
    for (const [b,j] of cols.entries()) {
      if (hover==='query'&&i!==source || hover==='key'&&j!==target) continue;
      const route=(i===source && j===target);
      for (const [index,h] of heads.entries()) {
        const p=weight(h,i,j);
        if(!p&&!route) continue;
        const shift=(index-(heads.length-1)/2)*1.4;
        const y1=15+a*30+shift,y2=15+b*30+shift;
        const emphasized=route || hover || i===source;
        const alpha = (emphasized ? 1 : .45) * (route ? .45+.55*p : Math.sqrt(p));
        const width = (heads.length===1 ? 5 : 2) * Math.sqrt(p) + .45;
        const path='<path d="M0 '+y1+' C38 '+y1+' 62 '+y2+' 100 '+y2+'" stroke="'+(route&&heads.length===1?'#ac4b2b':colors[h])+'" opacity="'+alpha.toFixed(3)+'" fill="none" vector-effect="non-scaling-stroke" stroke-width="'+width.toFixed(2)+'"/>';
        links.push([route?2:emphasized?1:0,path]);
      }
    }
  }
  $('arcs').innerHTML=links.sort((a,b)=>a[0]-b[0]).map(v=>v[1]).join('');
}
function paint() {
  for(const b of all('#heads button')){
    const h=+b.dataset.h;
    b.setAttribute('aria-pressed',heads.includes(h));
    b.style.setProperty('--tone',colors[h]);
  }
  if(pair) $('multi').setAttribute('aria-pressed',multi);
  for (const b of all('.tok')) b.setAttribute('aria-pressed',+b.dataset.index===(b.parentElement.id==='query'?source:target));
  $('from').innerHTML=name(source);
  $('to').innerHTML=name(target);
  $('prob').textContent=(heads.length>1?'均值 ':'')+pct(visibleWeight(source,target));
  drawLinks();
  if (pair) paintMatrix(); else paintVectors();
}

function buildVectors() {
  $('detail').innerHTML='<div class="scale"><span>64 个分量</span><span><b class="neg">− 负值</b>　<b class="pos">+ 正值</b>　颜色越深，绝对值越大</span></div><div id="stripes"></div><div class="dimension"><label>维度 <select id="dim">'+opts(64)+'</select></label><span id="product"></span></div><div id="dot"></div>';
  $('dim').onchange=()=>{dim=+$('dim').value;showDim()};
  for (let start of [0,32]){
    const v=document.createElement('div');
    v.className='vector';
    for(const [line,label] of ['qᵢ','kᵢ','qᵢkᵢ'].entries()){
      const l=document.createElement('span');l.className='vl';l.textContent=label;v.append(l);
      for (let j=start;j<start+32;j++){
        const b=document.createElement('button');
        b.type='button';b.className='vcell';b.dataset.d=j;b.dataset.line=line;b.tabIndex=-1;
        follow(b,()=>{dim=j;showDim()});
        v.append(b);
      }
    }
    const axis=document.createElement('div');axis.className='vaxis';
    axis.innerHTML=[start,start+8,start+16,start+24,start+31].map(d=>'<span>'+d+'</span>').join('');
    v.append(axis);$('stripes').append(v);
  }
}
function showDim() {
  $('dim').value=dim;
  for(const b of all('.vcell')) b.classList.toggle('active',+b.dataset.d===dim);
  $('product').textContent=fmt(q(dim))+' × '+fmt(k(dim))+' = '+fmt(q(dim)*k(dim));
}
function paintVectors() {
  const values=[range(64).map(q),range(64).map(k),range(64).map(d=>q(d)*k(d))];
  const peak=Math.max(...values.flat().map(Math.abs));
  for(const b of all('.vcell')){
    const v=values[+b.dataset.line][+b.dataset.d];
    b.style.backgroundColor='rgba('+(v<0?'168,65,31':'16,93,86')+','+(.06+.94*Math.sqrt(Math.abs(v)/peak))+')';
    b.setAttribute('aria-label','维度 '+b.dataset.d+' · '+fmt(v));
  }
  showDim();
  const dot=values[2].reduce((a,b)=>a+b,0);
  $('dot').innerHTML='<span>点积 '+fmt(dot)+' ÷ 8</span><strong>分数 '+fmt(dot/8)+'</strong>';
}
function buildMatrix() {
  $('detail').innerHTML='<div id="matrix"></div><div class="details" id="weights"></div><div class="details">行是查询，列是键　0<span class="gradient"></span>1</div>';
  const m=$('matrix');m.style.setProperty('--x',cols.length);
  m.append(document.createElement('span'));
  function label(index,cls){
    const t=document.createElement('span');t.textContent=tokens[index];t.className=cls;t.dataset.index=index;m.append(t);
  }
  for(const j of cols) label(j,'xt');
  for(const i of rows){
    label(i,'yt');
    for(const j of cols){
      const b=document.createElement('button');
      b.className='mc'+(j===7?' breakX':'')+(i===7?' breakY':'');b.dataset.i=i;b.dataset.j=j;
      b.tabIndex=-1;
      follow(b,()=>{source=i;target=j;paint()});
      m.append(b);
    }
  }
}
function paintMatrix() {
  for (const el of all('.xt,.yt')) el.classList.toggle('ontext',+el.dataset.index===(el.classList.contains('xt')?target:source));
  for(const b of all('.mc')){
    const i=+b.dataset.i,j=+b.dataset.j;
    const p=visibleWeight(i,j);
    b.classList.toggle('on',i===source&&j===target);
    b.style.backgroundColor='rgba(24,96,92,'+(.05+.95*Math.sqrt(p))+')';
    b.setAttribute('aria-label',tokens[i]+' → '+tokens[j]+' '+pct(p));
  }
  $('weights').innerHTML=heads.map(h=>'<span class="value" style="color:'+colors[h]+'">H'+h+' '+pct(weight(h,source,target))+'</span>').join(' ');
}
reset();
new ResizeObserver(()=>{
  const iframe=window.frameElement;
  if(iframe) iframe.style.height=Math.ceil(document.querySelector('main').getBoundingClientRect().height+2)+'px';
}).observe(document.querySelector('main'));
