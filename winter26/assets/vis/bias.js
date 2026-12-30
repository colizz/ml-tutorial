'use strict';
Promise.all(['jet.json','decay.json','flow.json'].map(openJSON)).then(([jet,decay,flow])=>{
  const n=jet.tracks.length, view={canvas:$('#cone'),axes:initial()}, paths=curves(jet.tracks);
  const tracks=jet.tracks.map((t,i)=>({
    pt:decay.tracks[i].pt/1000, eta:decay.jet.eta+t.deta,
    phi:Math.atan2(Math.sin(decay.jet.phi+t.dphi),Math.cos(decay.jet.phi+t.dphi))
  }));
  const mass2=tracks.map(t=>tracks.map(u=>Math.max(0,
    2*t.pt*u.pt*(Math.cosh(t.eta-u.eta)-Math.cos(t.phi-u.phi)))));
  const features=mass2.map(row=>row.map(Math.log1p));
  const biggest=Math.max(...features.flat());
  const pct=v=>(v*100).toFixed(2)+'%';
  const q=$('#query'), k=$('#key'), layer=$('#layer'), head=$('#head'), alpha=$('#alpha');
  const pair=()=>[q.selectedIndex,k.selectedIndex];
  function fillOptions(select,count,track=false){
    for(let i=0;i<count;i++)select.add(new Option(track?index(i):i+1,i));
  }
  for(const select of [q,k])fillOptions(select,n,true);
  fillOptions(layer,flow.layers.length);
  fillOptions(head,flow.layers[0].scores.length);
  let scores, bias, original, weights, choosingKey=false;
  const charts=Array.from(document.querySelectorAll('.matrices section'),section=>{
    const grid=section.querySelector('.matrix');
    const axis=label=>{const s=document.createElement('span');s.textContent=label;grid.append(s);return s;};
    axis('');
    const cols=tracks.map((_,j)=>axis(index(j))),rows=[];
    const cells=tracks.map((_,i)=>{
      rows.push(axis(index(i)));
      return tracks.map((_,j)=>{
        const cell=document.createElement('button');cell.tabIndex=-1;
        cell.onpointerenter=e=>{if(e.pointerType!=='touch')show(i,j);};
        cell.onclick=()=>selectPair(i,j);
        cell.onkeydown=e=>{
          const step={ArrowLeft:[0,-1],ArrowRight:[0,1],ArrowUp:[-1,0],ArrowDown:[1,0]}[e.key];
          if(!step)return;
          e.preventDefault();
          const r=clamp(i+step[0],0,n-1),c=clamp(j+step[1],0,n-1);
          selectPair(r,c);cells[r][c].focus({preventScroll:true});
        };
        grid.append(cell);return cell;
      });
    });
    grid.onpointerleave=()=>show(...pair());
    return {section,rows,cols,cells,output:section.querySelector('output')};
  });
  const bars=tracks.map((_,j)=>{
    const el=document.createElement('button');
    el.innerHTML='<i></i><i></i><span>'+index(j)+'</span>';
    el.onpointerenter=e=>{if(e.pointerType!=='touch')show(q.selectedIndex,j);};
    el.onclick=()=>selectPair(q.selectedIndex,j);
    $('#bars').append(el);return el;
  });
  $('#bars').onpointerleave=()=>show(...pair());
  function softmax(row){
    const max=Math.max(...row), exps=row.map(x=>Math.exp(x-max));
    const total=exps.reduce((a,b)=>a+b,0);
    return exps.map(x=>x/total);
  }
  function heat(v){
    const base=[244,240,229], end=v<0?[171,73,44]:[16,95,86];
    return 'rgb('+mix(base,end,Math.abs(v)).map(Math.round).join(',')+')';
  }
  function paintMatrix(chart,values,limit,probability){
    const lo=probability?'0%':(-limit).toFixed(1),hi=probability?'100%':limit.toFixed(1);
    chart.section.querySelector('.scale').innerHTML=lo+'<i></i>'+hi;
    const name=chart.section.querySelector('h3').textContent;
    values.forEach((r,i)=>r.forEach((v,j)=>{
      const cell=chart.cells[i][j];
      cell.style.background=heat(v/limit);
      cell.setAttribute('aria-label',name+' '+index(i)+' 到 '+index(j)+'，'+(probability?pct(v):v.toFixed(4)));
    }));
  }
  function update(){
    const l=flow.layers[layer.selectedIndex], h=head.selectedIndex, a=+alpha.value;
    scores=l.scores[h];
    // Hold Q and K fixed. Only this layer and head are reweighted.
    original=scores.map(softmax);
    bias=features.map(row=>row.map(v=>a*v));
    weights=scores.map((row,i)=>softmax(row.map((s,j)=>s+bias[i][j])));
    $('#a').value=a.toFixed(2);
    $('#zero').disabled=a===0;
    paintMatrix(charts[0],scores,Math.max(1,...scores.flat().map(Math.abs)),false);
    paintMatrix(charts[1],bias,biggest,false);
    paintMatrix(charts[2],weights,1,true);
    show(...pair());
  }
  function show(i,j){
    draw(view,paths,[i,j],true);
    $('#q-name').textContent='径迹 '+index(i);
    $('#k-name').textContent='径迹 '+index(j);
    document.querySelectorAll('tbody tr').forEach((tr,idx)=>{
      const key=['pt','eta','phi'][idx];
      tr.cells[1].textContent=tracks[i][key].toFixed(3);
      tr.cells[2].textContent=tracks[j][key].toFixed(3);
    });
    $('#mass').value=Math.sqrt(mass2[i][j]).toFixed(3);
    const values=[scores[i][j].toFixed(3),bias[i][j].toFixed(3),pct(weights[i][j])];
    charts.forEach(({cells,cols,rows,output},m)=>{
      output.value=values[m];
      cols.forEach((a,c)=>a.classList.toggle('axis',j===c));
      rows.forEach((a,r)=>a.classList.toggle('axis',i===r));
      cells.forEach((row,r)=>row.forEach((cell,c)=>{
        cell.classList.toggle('in-row',r===i);
        cell.classList.toggle('in-col',c===j);
        cell.classList.toggle('chosen',r===i&&c===j);
        cell.tabIndex=r===q.selectedIndex&&c===k.selectedIndex?0:-1;
      }));
    });
    $('#row-title').textContent='径迹 '+index(i)+' 的注意力';
    $('#weights').textContent=index(i)+' → '+index(j)+'　'+pct(original[i][j])+' → '+pct(weights[i][j]);
    const max=Math.max(...original[i],...weights[i]);
    bars.forEach((el,c)=>{
      el.children[0].style.height=100*original[i][c]/max+'%';
      el.children[1].style.height=100*weights[i][c]/max+'%';
      el.classList.toggle('chosen',c===j);
      el.setAttribute('aria-label','键 '+index(c)+'，原始 '+pct(original[i][c])+'，加入偏置后 '+pct(weights[i][c]));
    });
  }
  function selectPair(i,j,waiting=false){
    q.selectedIndex=i;k.selectedIndex=j;choosingKey=waiting;
    $('#action').textContent=waiting?'已选查询 '+index(i)+'，再点击一条径迹作为键':'拖动旋转，依次点选两条径迹';
    show(i,j);
  }
  function turn(dx,dy){
    view.axes=view.axes.map(v=>rotate(rotate(v,1,dx*.012),0,-dy*.012));
    draw(view,paths,pair(),true);
  }
  bindDrag(view.canvas,{
    move(p){
      const id=pick(view,p);view.canvas.style.cursor=id<0?'grab':'pointer';
      if(id<0)show(...pair());
      else if(choosingKey)show(q.selectedIndex,id);
      else show(id,k.selectedIndex);
    },
    leave(){show(...pair());},drag:turn,
    click(p){
      const id=pick(view,p);
      if(id<0)return;
      if(choosingKey)selectPair(q.selectedIndex,id);
      else selectPair(id,k.selectedIndex,true);
    }
  });
  view.canvas.onkeydown=e=>{
    const d={ArrowLeft:[-10,0],ArrowRight:[10,0],ArrowDown:[0,10],ArrowUp:[0,-10]}[e.key];
    if(d){e.preventDefault();turn(...d);}
  };
  q.onchange=k.onchange=()=>selectPair(...pair());
  $('#swap').onclick=()=>selectPair(k.selectedIndex,q.selectedIndex);
  layer.onchange=head.onchange=alpha.oninput=update;
  $('#zero').onclick=()=>{alpha.value=0;update();};
  function reset(){
    view.axes=initial();
    q.selectedIndex=0;k.selectedIndex=2;layer.selectedIndex=3;head.selectedIndex=2;
    alpha.value=1;update();selectPair(...pair());
  }
  $('#event').textContent='JetSet 事例 '+jet.event+'　'+n+' 条径迹';
  $('#reset').onclick=reset;
  reset();
  new ResizeObserver(()=>draw(view,paths,pair(),true)).observe(view.canvas);
}).catch(loadError);
