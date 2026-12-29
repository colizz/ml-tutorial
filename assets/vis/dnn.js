'use strict';
const classes=['b','c','light'];
const names=['ln(pₜ / GeV)','|η|','喷注质量（GeV）','有效径迹数','横动量占比均值','|Δη| 均值','|Δφ| 均值','Pixel 命中数均值','SCT 命中数均值',
 ...['带符号 d₀','带符号 z₀ sin θ','带符号 d₀ 显著度','带符号 z₀ sin θ 显著度'].flatMap(v=>['均值','最小值','最大值'].map(op=>v+' '+op))];
const widths=[21,256,256,3], titles=['输入层','隐藏层 1','隐藏层 2','输出层'];
const number=v=>Math.abs(v)<.0001&&v!==0?v.toExponential(2):v.toFixed(4);
function unpack(buffer){
  const weights=new Float32Array(buffer);
  let offset=0;
  function take(n){offset+=n;return weights.subarray(offset-n,offset)}
  const layers=widths.slice(1).map((n,i)=>({w:Array.from({length:n},()=>take(widths[i])),b:take(n)}));
  if(weights.length!==offset)throw Error('模型参数数量有误');
  return layers;
}
function forward(layers,x,off){
  const a=[x],z=[x];
  layers.forEach(({w,b},l)=>{
    const raw=w.map((row,i)=>row.reduce((v,t,j)=>v+t*a[l][j],b[i]));
    z.push(raw);
    if(l<2)a.push(raw.map((v,i)=>off[l+1].has(i)?0:Math.max(0,v)));
    else{
      const m=Math.max(...raw), ex=raw.map(v=>Math.exp(v-m)),sum=ex.reduce((a,b)=>a+b,0);
      a.push(ex.map(v=>v/sum));
    }
  });
  return {a,z};
}
function start(data,layers){
  const nodes=['#input','#h1','#h2','#scores'],buttons=[],off=[null,new Set(),new Set()];
  let sample,x,initial,layer,unit,pre=false,result;
  const valueAt=(l,i)=>pre&&l>0&&l<3?result.z[l][i]:result.a[l][i];
  const label=(l,i)=>l===0?names[i]:l===3?classes[i]+' 分数':titles[l]+' · 神经元 '+index(i);
  const paint=(v,limit)=>{
    const f=Math.sqrt(Math.min(1,Math.abs(v)/limit)),rgb=v<0?[177,74,42]:[14,103,91];
    return 'rgb('+rgb.map((channel,i)=>Math.round([239,238,229][i]*(1-f)+channel*f)).join(',')+')';
  };
  function select(l,i,focus=false){
    layer=l;unit=i;render();
    if(focus)buttons[l][i].focus({preventScroll:true});
  }
  function choose(l){
    const v=result.a[l];
    select(l,l===0?15:v.indexOf(Math.max(...v)));
  }
  function reset(){
    sample=data.samples[$('#sample').selectedIndex];
    initial=sample.raw.map((t,i)=>(t-data.mean[i])/data.std[i]);
    x=initial.slice();off[1].clear();off[2].clear();pre=false;
    $('#event').textContent='事例 '+sample.event+' · 真值 '+classes[sample.label];
    select(0,15);
  }
  data.samples.forEach((s,i)=>$('#sample').add(new Option(index(i)+' · '+classes[s.label]+' 喷注'+(!i?'（1.2 节）':i===3?'（误判）':''),i)));
  $('#source').textContent='JetSet · '+data.split[0].toLocaleString('en-US')+' 个训练喷注 · 第 '+data.epoch+' 轮';
  $('#sample').onchange=reset;
  $('#reset').onclick=reset;
  document.querySelectorAll('.stage').forEach(b=>b.onclick=()=>choose(+b.dataset.layer));
  $('#prev').onclick=()=>select(layer,unit-1);
  $('#next').onclick=()=>select(layer,unit+1);
  for(const id of ['pre','post'])$('#'+id).onclick=()=>{pre=id==='pre';render()};
  $('#value').oninput=e=>{x[unit]=+e.target.value;render()};
  $('#original').onclick=()=>{x[unit]=initial[unit];render()};
  $('#switch').onclick=()=>{
    if(off[layer].has(unit))off[layer].delete(unit);else off[layer].add(unit);
    render();
  };
  const hint=$('#hover').textContent;
  nodes.forEach((selector,l)=>{
    const box=$(selector);
    buttons[l]=Array.from({length:widths[l]},(_,i)=>{
      const b=document.createElement('button');
      if(l===0)b.textContent=index(i);
      if(l===3){
        b.innerHTML='<span><b>'+classes[i]+'</b><code></code></span><em><i></i></em>';
        b.querySelector('i').style.background=['#326ba5','#c4622d','#208465'][i];
      }
      b.onclick=()=>select(l,i);
      b.onpointerenter=()=>$('#hover').textContent=label(l,i)+' = '+number(valueAt(l,i));
      b.onpointerleave=()=>$('#hover').textContent=hint;
      b.onkeydown=e=>{
        const stride=[3,16,16,1][l];
        const dest={ArrowLeft:i-1,ArrowRight:i+1,ArrowDown:i+stride,ArrowUp:i-stride,Home:0,End:widths[l]-1}[e.key];
        if(dest===undefined)return;
        e.preventDefault();select(l,clamp(dest,0,widths[l]-1),true);
      };
      box.appendChild(b);
      return b;
    });
  });
  function render(){
    result=forward(layers,x,off);
    const {a,z}=result;
    const changed=x.some((v,i)=>v!==initial[i])||off[1].size+off[2].size>0;
    $('#state').textContent=changed?'已修改，可复位':'';
    $('#pre').setAttribute('aria-pressed',pre);
    $('#post').setAttribute('aria-pressed',!pre);
    document.querySelectorAll('.stage').forEach(b=>b.setAttribute('aria-pressed',+b.dataset.layer===layer));
    buttons.forEach((group,l)=>{
      const display=pre&&(l===1||l===2)?z[l]:a[l];
      const limit=Math.max(.01,...z[l].map(Math.abs));
      const focusIndex=l===layer?unit:display.indexOf(Math.max(...display));
      group.forEach((b,i)=>{
        const v=display[i];
        b.tabIndex=i===focusIndex?0:-1;
        b.setAttribute('aria-pressed',l===layer&&i===unit);
        b.setAttribute('aria-label',label(l,i)+' = '+number(v));
        if(l<3){
          b.style.background=paint(v,limit);
          b.style.color=Math.abs(v)/limit>.44?'white':'#132722';
          if(l>0&&off[l].has(i))b.style.backgroundImage='linear-gradient(45deg,transparent 43%,#a4482b 44% 56%,transparent 57%)';
        }else{
          b.querySelector('code').textContent=number(v);
          b.querySelector('i').style.width=(v*100)+'%';
        }
      });
    });
    for(const l of [1,2]){
      $('#status'+l).textContent=pre?z[l].filter(v=>v<0).length+' 个负值':a[l].filter(v=>v>0).length+' 个神经元有输出';
    }
    $('#prediction').textContent='预测类别 '+classes[a[3].indexOf(Math.max(...a[3]))];
    $('#title').textContent=label(layer,unit);
    $('#position').textContent=index(unit)+' / '+widths[layer];
    $('#prev').disabled=unit===0;
    $('#next').disabled=unit===widths[layer]-1;
    $('#feature').hidden=layer!==0;
    $('#neuron').hidden=layer===0;
    if(layer===0){
      const i=unit,slider=$('#value'),bound=Math.max(4,Math.ceil(Math.abs(initial[i])+1));
      slider.min=-bound;slider.max=bound;slider.value=x[i];
      $('#amount').textContent=number(x[i]);
      $('#original').disabled=x[i]===initial[i];
      $('#field').textContent=data.features[i];
      $('#normal').textContent='原始值 '+number(sample.raw[i])+'，减去训练集均值 '+number(data.mean[i])+'，再除以标准差 '+number(data.std[i])+'，得到 '+number(initial[i])+'。';
      return;
    }
    const L=layers[layer-1],bias=L.b[unit],raw=z[layer][unit],out=a[layer][unit];
    $('#calc').textContent='加权和 '+number(raw-bias)+' + 偏置 ('+number(bias)+') = '+number(raw);
    $('#switch').hidden=layer===3;
    if(layer===3){
      $('#explain').textContent='三个原始分数为 '+z[3].map(number).join('、')+'。经过 softmax，'+classes[unit]+' 的分数为 '+number(out)+'。';
    }else{
      $('#explain').textContent='ReLU('+number(raw)+') = '+number(Math.max(0,raw))+'。'+(off[layer].has(unit)?'当前已把这个神经元的输出设为 0。':raw<=0?'这个神经元的输出为 0。':'试着将输出设为 0，观察预测分数。');
      $('#switch').disabled=raw<=0&&!off[layer].has(unit);
      $('#switch').textContent=off[layer].has(unit)?'恢复这个神经元':'将这个神经元的输出设为 0';
    }
    const terms=Array.from(L.w[unit],(w,i)=>({i,w,v:a[layer-1][i],p:w*a[layer-1][i]}));
    terms.sort((a,b)=>Math.abs(b.p)-Math.abs(a.p));
    $('#terms').replaceChildren(...terms.slice(0,3).map(({i,w,v,p})=>{
      const b=document.createElement('button');
      b.innerHTML='<span>'+label(layer-1,i)+'</span><code>'+number(w)+' × '+number(v)+' = '+number(p)+'</code>';
      b.onclick=()=>select(layer-1,i,true);
      return b;
    }));
  }
  $('#loading').hidden=true;
  $('#demo').hidden=false;
  reset();
}
Promise.all([openJSON('dnn.json?v=3'),fetch('dnn.bin?v=3').then(r=>{
  if(!r.ok)throw Error('无法读取权重');
  return r.arrayBuffer();
})]).then(([data,buffer])=>start(data,unpack(buffer))).catch(loadError);
