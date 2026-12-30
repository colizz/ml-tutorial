'use strict';
const SKeys = [
  'log_pt_GeV','abs_eta','mass_GeV','n_valid_tracks','mean_ptfrac','mean_abs_deta','mean_abs_dphi',
  'mean_numberOfPixelHits','mean_numberOfSCTHits',
  ...['D0','Z0SinTheta','D0Significance','Z0SinThetaSignificance'].flatMap(k=>['mean','min','max'].map(fn=>fn+'_lifetimeSigned'+k))
];
const SNames = [
  'ln(pₜ / GeV)','|η|','质量 (GeV)','有效径迹数','平均 pₜ 占比','平均 |Δη|','平均 |Δφ|',
  '平均像素命中','平均 SCT 命中',...['d₀','z₀ sin θ','d₀ 显著度','z₀ sin θ 显著度'].flatMap(k=>['均值','最小','最大'].map(fn=>k+' '+fn))
];
const tau=2*Math.PI;
const lineColors=['#18665d','#b54c2c'];
function rotate([x,y,z],axis,t) {
  const c=Math.cos(t),s=Math.sin(t);
  if(axis===0) return [x,c*y-s*z,s*y+c*z];
  if(axis===1) return [c*x+s*z,y,c*z-s*x];
  return [c*x-s*y,s*x+c*y,z];
}
function initial() {
  return [[1,0,0],[0,1,0],[0,0,1]].map(v=>rotate(rotate(rotate(v,0,.2),1,-.46),2,-.5));
}
const mix=(a,b,t)=>a.map((el,i)=>el+(b[i]-el)*t);
const dot=(a,b)=>a.reduce((t,el,i)=>t+el*b[i],0);
const circle=(t,u)=>[u-.5,.38*u*Math.cos(t),.38*u*Math.sin(t)];
function curves(tracks) {
  // Jet-aligned toy geometry. Normalize the angular extent for readability.
  const scale=.357/Math.max(.12,...tracks.map(t=>Math.hypot(t.deta,t.dphi)));
  return tracks.map((t,id)=>{
    const dy=.105*Math.tanh(t.d0/.32),dz=.075*Math.tanh(t.z0SinTheta/.48);
    const curvature=.04*Math.tanh(t.qOverP*2500);
    const path=Array.from({length:37},(_,i)=>{
      const s=i/36;
      return [s-.5,dy*(1-s*.65)+s*scale*t.dphi+curvature*s*s,s*scale*t.deta+dz*(1-s*.65)];
    });
    return {id,path,kind:+(Math.abs(t.d0)>=.2)};
  });
}
function draw(view,paths,highlight,labels) {
  const {ctx:c,w,h}=fit(view.canvas);
  const cam=view.axes;
  function camera(v) {return [0,1,2].map(j=>v.reduce((s,e,k)=>s+e*cam[k][j],0));}
  function project(v) {
    const [x,y,z]=camera(v),p=1/(1-.21*z);
    return [x*p,y*p,z];
  }
  // Fit once to the whole cone at this orientation, including any displaced trajectories.
  const bounds=[...Array.from({length:48},(_,i)=>circle(tau*i/48,1)),...paths.flatMap(p=>[p.path[0],p.path[36]]),[-.5,0,0]].map(project);
  const min=d=>Math.min(...bounds.map(p=>p[d])),max=d=>Math.max(...bounds.map(p=>p[d]));
  const scale=Math.min((w-96)/(max(0)-min(0)),(h-42)/(max(1)-min(1)),h*1.48);
  const cx=w*.5-(min(0)+max(0))*scale*.5,cy=h*.5-(min(1)+max(1))*scale*.5;
  function xy(v) {const [x,y,z]=project(v);return [cx+scale*x,cy+scale*y,z];}
  function path(points,color,width=1,dash=[],fill=null){
    c.beginPath();
    points.forEach(([x,y],i)=>i?c.lineTo(x,y):c.moveTo(x,y));
    if(fill){c.fillStyle=fill;c.fill();}
    if(color){c.lineWidth=width;c.strokeStyle=color;c.setLineDash(dash);c.stroke();}
  }
  function disc([x,y],r,color,edge=null){
    c.beginPath();c.arc(x,y,r,0,tau);c.fillStyle=color;c.fill();
    if(edge){c.setLineDash([]);c.strokeStyle=edge;c.lineWidth=1.3;c.stroke();}
  }
  function label([x,y],t,col,align='center'){
    c.textAlign=align;c.textBaseline='middle';c.font='12px system-ui,sans-serif';
    c.lineJoin='round';c.strokeStyle='#faf9f2';c.lineWidth=4;c.setLineDash([]);c.strokeText(t,x,y);c.fillStyle=col;c.fillText(t,x,y);
  }
  const origin=xy([-.5,0,0]),tip=xy([.5,0,0]);
  const ring=u=>Array.from({length:97},(_,i)=>xy(circle(tau*i/96,u)));
  const rim=ring(1);
  const cone=[origin,...rim.slice(0,-1)];
  // Convex hull of the projected circumference and the apex.
  const sorted=[...cone].sort((a,b)=>a[0]-b[0]);
  const half=arr=>{
    const out=[];
    for(const p of arr){
      while(out.length>=2) {
        const a=out.at(-2),b=out.at(-1);
        if((b[0]-a[0])*(p[1]-a[1])>(b[1]-a[1])*(p[0]-a[0]))break;
        out.pop();
      }
      out.push(p);
    }
    out.pop();return out;
  };
  const hull=[...half(sorted),...half(sorted.reverse())];
  const ink=c.createLinearGradient(...origin.slice(0,2),...tip.slice(0,2));
  ink.addColorStop(0,'#86b9a816');ink.addColorStop(.74,'#7eb9aa32');ink.addColorStop(1,'#9bc8ba1f');
  path([...hull,hull[0]],'#407e777a',1,[],ink);
  path(rim,'#4d898180',1,[],'#8bc4b621');
  for(const s of [.25,.5,.75])path(ring(s),'#64978b61',.9,[2,3]);
  for(let i=0;i<12;i++)path([origin,rim[i*8]],'#82aa9e59',.6);
  path([xy([-.59,0,0]),xy([.58,0,0])],'#7a8378',1.15,[5,4]);
  disc(tip,2,'#6e7c70');
  c.lineCap='round';
  const tracks=paths.map(p=>({...p,path:p.path.map(xy)}));
  view.projected=tracks;
  // In Chapter 04 the two highlighted trajectories are the query and key.
  const pair=Array.isArray(highlight);
  const rank=id=>pair?highlight.indexOf(id):id===highlight?0:-1;
  tracks.sort((a,b)=>rank(a.id)-rank(b.id)||a.path.at(-1)[2]-b.path.at(-1)[2]);
  for (const p of tracks){
    const a=p.path[0],end=p.path.at(-1);
    const role=rank(p.id),selected=role>=0;
    const color=pair?(selected?lineColors[role]:'#62716c'):lineColors[p.kind];
    c.globalAlpha=selected?1:pair?.39:highlight<0?.9:.45;
    if(Math.hypot(a[0]-origin[0],a[1]-origin[1])>6)path([origin,a],color,.95,[2,3]);
    path(p.path,'#fcfaf2',selected?5:3.4);
    path(p.path,color,selected?3.25:1.6);
    disc(a,selected?3:1.7,color);
    disc(end,selected?4.3:2.7,color,'#fffefa');
    c.globalAlpha=1;
    if(selected && labels){
      const side=pair?(role===0?-1:1):(end[0]>w/2?1:-1);
      label([clamp(end[0]+side*16,16,w-16),end[1]],index(p.id),pair?color:'#9c351e');
    }
  }
  disc(origin,5,'#faf7ef','#203a34');disc(origin,2.15,'#203a34');
  const left=origin[0]<w/2;
  label([clamp(origin[0]+(left?-29:29),42,w-42),clamp(origin[1]+(origin[1]>h*.5?18:-18),12,h-12)],'主顶点','#384b43');
  // Rotating corner triad.
  const [gx,gy]=[34,35];
  ['Jet','φ','η'].forEach((t,i)=>{
    const a=cam[i],col=['#445d58','#a34629','#175e59'][i];
    path([[gx,gy],[gx+a[0]*19,gy+a[1]*19]],col,1.4);
    label([gx+a[0]*28,gy+a[1]*27],t,col);
  });
}
function pick(view,{x,y}){
  let best=9*9,idx=-1;
  for(const track of view.projected){
    const path=track.path;
    for(let i=1;i<path.length;i++){
      const a=path[i-1].slice(0,2),b=path[i].slice(0,2),v=[b[0]-a[0],b[1]-a[1]];
      const p=mix(a,b,clamp(dot([x-a[0],y-a[1]],v)/(dot(v,v)||1),0,1));
      const d=(x-p[0])**2+(y-p[1])**2;
      if(d<best){idx=track.id;best=d;}
    }
  }
  return idx;
}
function fields(container,keys,names,data) {
  container.replaceChildren(...keys.map((k,i)=>{
    const row=document.createElement('div');row.className='entry';
    row.title=k+' = '+(data[k]??'—');row.dataset.col=i;
    if(keys===trackKeys && i>=19)row.classList.add('shared');
    row.innerHTML='<i>'+index(i)+'</i><span>'+names[i]+'</span><code>'+fmt(data[k])+'</code>';
    return row;
  }));
}
function strip(canvas,n,selected,col) {
  const {ctx:c,w,h}=fit(canvas);
  for(let r=0;r<n;r++)for(let j=0;j<21;j++){
    const right=canvas.id==='matrix',jet=right && j>=19;
    const color=right?(jet?'#a1432c':'#155e56'):(j<3?'#155e56':j<9?'#568e83':'#84a080');
    c.fillStyle=color;
    c.globalAlpha=j===col?1:n===1?.86:(r===selected?.98:.23);
    c.fillRect(j*w/21+1,r*h/n,w/21-2,h/n-(n===1?0:.7));
    if(n===1 && w>383){
      c.fillStyle='#fffefa';c.textAlign='center';c.font='11px monospace';c.globalAlpha=1;
      c.fillText(index(j),(j+.5)*w/21,h*.5+4);
    }
  }
  c.globalAlpha=1;
}
if($('#left') && $('#right')) openJSON('jet.json').then(data=>{
  const {tracks,jet,summary}=data,n=tracks.length;
  const paths=curves(tracks),views=['#left','#right'].map(s=>({canvas:$(s),axes:initial()}));
  const tip=$('#tip'),sync=$('#sync'),matrix=$('#matrix'),vector=$('#vector');
  const first=Math.max(0,paths.findIndex(p=>p.kind));
  let focus=first,hover=-1,row=-1,lastView=0,column=-1,summaryColumn=-1,pending=false;
  $('#event').textContent='JetSet 事例 '+data.event+'　'+n+' 条径迹';
  $('#dim').textContent=n+' × 21';
  fields($('#summary'),SKeys,SNames,summary);
  const buttons=tracks.map((_,i)=>{
    const b=document.createElement('button');b.textContent=index(i);b.setAttribute('aria-label','径迹 '+index(i));
    b.onclick=()=>{focus=i;hover=-1;render();};$('#list').append(b);return b;
  });
  function render(){
    const id=hover<0?focus:hover;
    views.forEach((v,i)=>draw(v,paths,i===0&&hover<0?-1:id,i===1));
    strip(matrix,n,id,column);strip(vector,1,-1,summaryColumn);
    if(row===id)return;
    row=id;
    buttons.forEach((b,i)=>b.setAttribute('aria-pressed',i===row));
    $('#row').textContent='径迹 '+index(id)+' / '+n;
    fields($('#record'),trackKeys,trackNames,{...jet,...tracks[id]});
  }
  function lazy(){if(!pending){pending=true;requestAnimationFrame(()=>{render();pending=false;});}}
  function hide(){tip.hidden=true;hover=-1;lazy();}
  function show(i,e){
    const small=innerHeight<340;
    if(tip.hidden || hover!==i){
      $('#tip h3').textContent='径迹 '+index(i)+'　19 + 2';
      fields($('#tip .fields'),trackKeys,trackNames,{...jet,...tracks[i]});
    }
    hover=i;tip.hidden=false;lazy();
    const w=tip.offsetWidth,h=tip.offsetHeight;
    if(small){tip.hidden=true;return;}
    const x=e.clientX+w+18<innerWidth?e.clientX+14:e.clientX-w-14;
    const y=e.clientY+h+24<innerHeight?e.clientY+18:e.clientY-h-14;
    tip.style.left=clamp(x,6,innerWidth-w-6)+'px';
    tip.style.top=clamp(y,6,innerHeight-h-6)+'px';
  }
  function turn(i,dx,dy){
    lastView=i;
    const axes=views[i].axes.map(v=>rotate(rotate(v,1,dx*.012),0,-dy*.012));
    views[i].axes=axes;
    if(sync.checked)views[1-i].axes=axes;
    lazy();
  }
  views.forEach((v,i)=>{
    bindDrag(v.canvas,{
      drag:(dx,dy)=>turn(i,dx,dy),leave:hide,
      move:(p,e)=>{const k=pick(v,p);v.canvas.style.cursor=k<0?'grab':'pointer';if(k>=0)show(k,e);else hide();},
      click:(p,e)=>{const k=pick(v,p);if(k>=0){focus=k;show(k,e);}else hide();}
    });
    v.canvas.addEventListener('keydown',e=>{
      const d={ArrowLeft:[-10,0],ArrowRight:[10,0],ArrowDown:[0,10],ArrowUp:[0,-10]}[e.key];
      if(d){e.preventDefault();turn(i,...d);}
    });
  });
  sync.onchange=()=>{if(sync.checked){views[1-lastView].axes=views[lastView].axes;lazy();}};
  $('#reset').onclick=()=>{for(const v of views)v.axes=initial();sync.checked=true;focus=first;hide();};
  for(const [canvas,rows,box] of [[matrix,n,$('#record')],[vector,1,$('#summary')]]){
    const pos=e=>clamp(Math.floor(local(canvas,e).y*rows/canvas.clientHeight),0,rows-1);
    function mark(j){
      if(canvas===matrix)column=j;else summaryColumn=j;
      [...box.children].forEach((s,i)=>s.classList.toggle('hot',j===i));
      lazy();
    }
    canvas.onpointermove=e=>{
      if(canvas===matrix)hover=pos(e);
      render();mark(Math.floor(local(canvas,e).x*21/canvas.clientWidth));
    };
    canvas.onpointerleave=()=>{mark(-1);hide();};
    canvas.onclick=e=>{if(canvas===matrix){focus=pos(e);hide();}};
    box.onpointerover=e=>{
      const item=e.target.closest('.entry');
      if(item){mark(+item.dataset.col);$('#colkey').textContent=item.title;}
    };
    box.onpointerleave=()=>{mark(-1);$('#colkey').textContent='';};
  }
  new ResizeObserver(()=>{hide();render();}).observe($('main'));render();
}).catch(loadError);
