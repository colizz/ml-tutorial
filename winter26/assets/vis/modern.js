'use strict';
// All values in the two figures are computed locally, using the same editable vector.
const normalizing = Boolean($('#norm'));
const initialVector = normalizing ? [1.35, -.6, 1.9, .45, -.94, 1.65, .72, -.26] : [1.3, -.85, .6, 1.65, -.45, .95];
let input = initialVector.slice(), chosen = 2;
const fixed = (v,n=2) => Math.abs(v)<.5*10**(-n) ? (0).toFixed(n) : v.toFixed(n);
const scale = () => normalizing ? +$('#scale').value : 1;
const shift = () => normalizing ? +$('#shift').value : 0;
const limit = normalizing ? 6.8 : 3.3;
const charts = Array.from(document.querySelectorAll('.barchart'),(chart,k)=>{
  return input.map((v,i)=>{
    const bar=document.createElement('div');
    bar.className='channel';
    bar.innerHTML='<i></i><span></span>';
    chart.append(bar);
    const select=()=>{ chosen=i; render(); };
    bar.onpointerenter=()=>{if(normalizing)select();};
    if(k===0){
      const handle=document.createElement('input');
      handle.type='range';handle.min='-2';handle.max='2';handle.step='.01';
      handle.setAttribute('aria-label','原始向量第 '+(i+1)+' 个分量');
      bar.append(handle);
      handle.oninput=()=>{ input[i]=+handle.value; if(normalizing)chosen=i; render(); };
      handle.onfocus=()=>{if(normalizing)select();};
      function slide(e){
        const box=bar.getBoundingClientRect();
        const value=(.5-(e.clientY-box.top)/box.height)*2*limit;
        input[i]=Math.round(clamp((value-shift())/scale(),-2,2)*100)/100;
        if(normalizing)chosen=i;
        render();
      }
      handle.onpointerdown=e=>{
        if(!e.isPrimary || e.button!==0)return;
        e.preventDefault();handle.focus({preventScroll:true});
        handle.setPointerCapture(e.pointerId);slide(e);
      };
      handle.onpointermove=e=>{if(handle.hasPointerCapture(e.pointerId))slide(e);};
      // Native range widgets can re-apply their horizontal position on click.
      handle.onclick=e=>e.preventDefault();
    }
    return bar;
  });
});
function bars(n,x,bound){
  charts[n].forEach((el,i)=>{
    const v=x[i],y=50+50*v/bound;
    el.style.setProperty('--y',y+'%');
    el.querySelector('i').style.height=Math.abs(y-50)+'%';
    el.classList.toggle('negative',v<0);
    el.classList.toggle('active',normalizing && chosen===i);
    el.querySelector('span').textContent=fixed(v,normalizing&&innerWidth<930?1:2);
    if(!n){
      const handle=el.querySelector('input');
      handle.value=input[i];
      handle.setAttribute('aria-valuetext',fixed(input[i])+'，输入值 '+fixed(v));
    }
  });
}
const mean=x=>x.reduce((a,b)=>a+b,0)/x.length;
const ms=x=>mean(x.map(v=>v*v));
const normalize=x=>{const r=Math.sqrt(ms(x)+1e-6);return x.map(v=>v/r);};
function normalization(x){
  const avg=mean(x), layer=normalize(x.map(v=>v-avg)), rms=normalize(x);
  const stats=document.querySelectorAll('.stats');
  [x,layer,rms].forEach((v,k)=>{
    bars(k,v,k===0?limit:4.15);
    stats[k].innerHTML='<span>均值 <output>'+fixed(mean(v),3)+'</output></span><span>RMS <output>'+fixed(Math.sqrt(ms(v)),3)+'</output></span>';
  });
  for(const slider of [$('#scale'),$('#shift')]) slider.nextElementSibling.value=fixed(+slider.value);
  $('#inspect').innerHTML='<b>分量 '+index(chosen)+'</b>输入 '+fixed(x[chosen])+'　LayerNorm <output>'+fixed(layer[chosen],3)+'</output>　RMSNorm <output>'+fixed(rms[chosen],3)+'</output>';
}

// A small, deterministic set of linear projections, with no additive biases.
// Use the same first and last projection to isolate the intermediate computation.
const matrix=(rows,cols,phase)=>Array.from({length:rows},(_,r)=>
  Array.from({length:cols},(_,c)=>.58*Math.sin((r+1)*(c+2)*1.91+phase+c*.57)));
const W=matrix(8,6,.5), V=matrix(8,6,2.7), D=matrix(6,8,1.4);
const project=(w,x)=>w.map(row=>row.reduce((sum,v,i)=>sum+v*x[i],0));
const silu=z=>z/(1+Math.exp(-z));
// Standard tanh approximation of GELU for the illustration.
const gelu=z=>.5*z*(1+Math.tanh(Math.sqrt(2/Math.PI)*(z+.044715*z**3)));
let lastTensor='product', preview=null;
const nodes={};
function tensor(id,label,n=8){
  nodes[id]={label,n};
  return '<div class="tensor"><div class="name">'+label+'<small>['+n+']</small></div><div class="vector" id="'+id+'"></div></div>';
}
function arrows(kind='down'){
  const split=kind==='split', merge=kind==='merge';
  const path=split?'M50 0V10H23.75V24M50 10H76.25V24':merge?'M23.75 0V9H76.25V0M50 9V24':'M50 0V24';
  return '<svg class="arrows '+kind+'" aria-hidden="true" viewBox="0 0 100 30" preserveAspectRatio="none"><path d="'+path+'"/>'+
    (split?[23.75,76.25]:[50]).map(x=>'<polygon points="'+(x-1)+',23 '+(x+1)+',23 '+x+',28"/>').join('')+'</svg>';
}
function setupGate(){
  $('#gelu').insertAdjacentHTML('beforeend',arrows()+tensor('linear','线性投影')+arrows('long')+
    '<div class="equation" id="eq-left"></div>'+tensor('activated','GELU')+arrows()+tensor('left-out','输出投影',6));
  $('#gate').insertAdjacentHTML('beforeend',arrows('split')+'<div class="fork">'+tensor('pre','门控投影')+
    tensor('up','值投影')+'</div><div class="fork"><div>'+arrows()+tensor('silu','SiLU')+'</div><div>'+arrows()+tensor('value','保持原值')+'</div></div>'+
    arrows('merge')+'<div class="equation" id="eq-right"></div>'+tensor('product','逐元素相乘')+arrows()+tensor('right-out','输出投影',6));
  for(const [id,node] of Object.entries(nodes)){
    node.cells=Array.from({length:node.n},(_,i)=>{
      const btn=document.createElement('button');
      btn.innerHTML='<span></span>';
      $('#'+id).append(btn);
      function inspect(){preview={id,i}; showTensor();}
      function clear(){preview=null;showTensor();}
      btn.onfocus=inspect;btn.onblur=clear;
      btn.onpointerenter=inspect;btn.onpointerleave=clear;
      btn.onclick=()=>{
        if(node.n===8)chosen=i;
        lastTensor=id;node.pos=i;preview=null;
        showTensor();
      };
      return btn;
    });
  }
}
function showTensor(){
  const id=preview?.id??lastTensor, node=nodes[id];
  const pos=preview?.i??(node.n===8?chosen:node.pos);
  const k=node.n===8?pos:chosen;
  for(const [key,t] of Object.entries(nodes))t.cells.forEach((b,j)=>{
    b.classList.toggle('sel',t.n===8?j===k:key===id&&j===pos);
  });
  const val=name=>fixed(nodes[name].values[k]);
  $('#eq-left').innerHTML='GELU('+val('linear')+') ≈ <output>'+val('activated')+'</output>';
  $('#eq-right').innerHTML=val('silu')+' × '+val('value')+' ≈ <output>'+val('product')+'</output>';
  $('#inspect').innerHTML='<b>'+(document.getElementById(id).closest('#gelu')?'GELU':'SwiGLU')+' / '+node.label+'</b>['+node.n+']　分量 '+index(pos)+' = <output>'+fixed(node.values[pos],4)+'</output>';
}
function feedForward(x){
  const pre=project(W,x), up=project(V,x), a=pre.map(gelu), g=pre.map(silu), p=g.map((v,j)=>v*up[j]);
  bars(0,x,limit);
  const values={linear:pre,activated:a,'left-out':project(D,a),pre,up,silu:g,value:up,product:p,'right-out':project(D,p)};
  for(const [id,v] of Object.entries(values)){
    const t=nodes[id];t.values=v;
    t.cells.forEach((b,i)=>{
      const z=v[i],strength=Math.tanh(Math.abs(z)*.62);
      b.style.backgroundColor='rgba('+(z<0?'164,62,35':'10,96,84')+','+(.055+strength*.94)+')';
      b.style.color=strength>.63?'white':'#1c322d';
      b.firstElementChild.textContent=fixed(z,1);
      b.setAttribute('aria-label',t.label+' 第 '+(i+1)+' 个分量 '+fixed(z,4));
    });
  }
  showTensor();
}
function render(){
  const x=input.map(a=>a*scale()+shift());
  if(normalizing)normalization(x);else feedForward(x);
}
if(normalizing)$('#shift').oninput=$('#scale').oninput=render;
else setupGate();
$('#random').onclick=()=>{input=input.map(()=>Math.round(Math.random()*400-200)/100);render();};
$('#reset').onclick=()=>{
  input=initialVector.slice();chosen=2;lastTensor='product';preview=null;
  if(normalizing){$('#scale').value=1;$('#shift').value=0;}
  render();
};
window.addEventListener('resize',render);
render();
