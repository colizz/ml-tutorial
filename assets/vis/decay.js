'use strict';
// A common camera looks at two coordinate systems with the jet pointing along x.
const tones=['#18665d','#b7472b','#99610a'], names=['主顶点','B⁻','D⁰'];
const zero=[0,0,0];
function rotate(p,i,j,a){
  const q=p.slice(),c=Math.cos(a),s=Math.sin(a);
  q[i]=p[i]*c-p[j]*s;q[j]=p[j]*c+p[i]*s;
  return q;
}
const original=()=>[[1,0,0],[0,1,0],[0,0,1]].map(v=>
  rotate(rotate(rotate(v,1,2,-.48),0,2,-.43),0,1,-.32));
const diff=(a,b)=>a.map((v,i)=>v-b[i]);
const mix=(a,b,t)=>a.map((v,i)=>v+(b[i]-v)*t);
const radius=(t,u)=>[u,.34*u*Math.cos(t),.34*u*Math.sin(t)];
const rim=u=>Array.from({length:81},(_,i)=>radius(i*Math.PI/40,u));
const dist=(a,b)=>Math.hypot(...diff(a,b));
function pointDistance(p,a,b){
  const x=b[0]-a[0],y=b[1]-a[1];
  const t=clamp(((p.x-a[0])*x+(p.y-a[1])*y)/(x*x+y*y||1),0,1);
  return Math.hypot(p.x-a[0]-t*x,p.y-a[1]-t*y);
}
function init([sample,raw]){
  const {jet,hadrons}=raw;
  const rows=raw.tracks.map((r,i)=>({...r,...sample.tracks[i]}));
  const origin=rows.map(r=>r.ftagTruthParentBarcode===0?0:
    1+hadrons.findIndex(h=>h.barcode===r.ftagTruthParentBarcode));
  const ids=names.map((_,g)=>rows.flatMap((r,i)=>origin[i]===g?[i]:[]));
  if(raw.event!==sample.event||hadrons[1].ftagTruthParentBarcode!==hadrons[0].barcode||
     rows.length!==sample.tracks.length||ids.map(a=>a.length).join()!=='4,5,2')throw Error('JetSet association mismatch');
  // All displacements refer to the interaction point, including the D vertex.
  const xyz=[zero,...hadrons.map(h=>[h.Lxy*Math.cos(h.decayVertexDPhi),
    h.Lxy*Math.sin(h.decayVertexDPhi),h.decayVertexZ])];
  const lengths=[0,dist(xyz[0],xyz[1]),dist(xyz[1],xyz[2])];
  const segment=g=>lengths[g].toFixed(2)+' mm';
  // Rotate into a jet-aligned basis, then magnify transverse displacements.
  const stretch=2.9, range=14;
  const vertices=xyz.map(p=>{
    const [x,y,z]=rotate(p,0,2,-Math.atan(Math.sinh(jet.eta)));
    return [x/range,y*stretch/range,z*stretch/range];
  });
  const paths=truth=>rows.map((r,i)=>{
    const start=truth?vertices[origin[i]]:[0,r.d0*stretch/range,r.z0SinTheta*stretch/range];
    // Compress only wide-angle tracks so the full fan stays inside the illustration.
    const scale=Math.min(stretch,.32/Math.hypot(r.dphi,r.deta));
    return Array.from({length:41},(_,j)=>{
      const t=j/40,s=t*(1-start[0]);
      return [start[0]+s,start[1]+scale*s*r.dphi-.066*Math.tanh(2200*r.qOverP)*s*s,
        start[2]+scale*s*r.deta];
    });
  });
  const views=['truth','reco'].map((id,i)=>({canvas:$('#'+id),truth:!i,axes:original(),lines:paths(!i)}));
  const sync=$('#sync'),link=$('#link'),tip=$('#tip');
  let zoom=false,locked=null,hover=null,last=0,prev,raf=0,source=0;
  const group=k=>k<0?-k-1:origin[k]; // -1 PV, -2 B, -3 D; nonnegative track indices
  const title=k=>k<0?['主顶点 PV','B⁻ → 次级顶点 SV','D⁰ → 三级顶点 TV'][group(k)]:'径迹 '+index(k);
  const buttons=new Map();
  function add(key,text,parent){
    const b=document.createElement('button');
    b.textContent=text;b.setAttribute('aria-label',title(key));buttons.set(key,b);
    b.onpointerenter=e=>{if(e.pointerType!=='touch')change(key);};
    b.onpointerleave=clearHover;
    b.onclick=()=>lock(key);
    $(parent).appendChild(b);
  }
  names.forEach((n,g)=>add(-1-g,n+'：'+ids[g].length+' 条','#groups'));
  rows.forEach((_,i)=>add(i,index(i),'#tracks'));
  $('#event').textContent='JetSet 事例 '+raw.event+'　/　'+rows.length+' 条径迹';
  $('#jet').innerHTML=[['模拟真值',jet.ptFromTruthJet,jet.etaFromTruthJet,jet.phiFromTruthJet,jet.mFromTruthJet],
    ['重建结果',jet.pt,jet.eta,jet.phi,jet.mass]].map(([name,pt,eta,phi,m])=>
    '<tr><td>'+name+'</td>'+[(pt/1000).toFixed(2),eta.toFixed(4),phi.toFixed(4),(m/1000).toFixed(2)]
      .map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('');

  function draw(view,active){
    const {ctx:c,w,h}=fit(view.canvas),truth=view.truth,close=truth&&zoom;
    const basis=view.axes;
    function camera(v){
      return [0,1,2].map(j=>v[0]*basis[0][j]+v[1]*basis[1][j]+v[2]*basis[2][j]);
    }
    const extent=[zero,...rim(1),...view.lines.flatMap(p=>[p[0],p.at(-1)])].map(camera);
    const bound=(j,fn)=>fn(...extent.map(p=>p[j]));
    const size=[0,1].map(j=>bound(j,Math.max)-bound(j,Math.min));
    const center=close?camera(mix(vertices[1],vertices[2],.5)):size.map((s,j)=>bound(j,Math.min)+s/2);
    const scale=close?Math.min(w*5.8,h*9):Math.min((w-68)/size[0],(h-55)/size[1]);
    const xy=v=>{const p=camera(v);return [w/2+(p[0]-center[0])*scale,h/2+(p[1]-center[1])*scale,p[2]]};
    const pv=xy(zero),sv=xy(vertices[1]),tv=xy(vertices[2]);
    const hit=view.hit=[];
    function line(points,color,width,dash=[],fill){
      c.beginPath();points.forEach(([x,y],i)=>i?c.lineTo(x,y):c.moveTo(x,y));
      if(fill){c.fillStyle=fill;c.fill()}
      c.setLineDash(dash);c.lineWidth=width;c.strokeStyle=color;c.stroke();
    }
    function disc(p,r,color){
      c.beginPath();c.arc(p[0],p[1],r,0,Math.PI*2);c.fillStyle=color;c.fill();
    }
    function text(s,x,y,color,align='center',font='12px system-ui'){
      c.font=font;c.textAlign=align;c.textBaseline='middle';
      c.lineWidth=4;c.strokeStyle='#faf9f2';c.setLineDash([]);c.strokeText(s,x,y);
      c.fillStyle=color;c.fillText(s,x,y);
    }
    c.lineCap=c.lineJoin='round';
    if(!close){
      const ring=rim(1).map(xy);
      const points=[pv,...ring.slice(1)].sort((a,b)=>a[0]-b[0]);
      function side(points){
        const result=[];
        for(const p of points){
          while(result.length>=2){
            const a=result.at(-2),b=result.at(-1);
            if((b[0]-a[0])*(p[1]-a[1])>(b[1]-a[1])*(p[0]-a[0]))break;
            result.pop();
          }
          result.push(p);
        }
        return result.slice(0,-1);
      }
      const hull=[...side(points),...side(points.reverse())];
      const ink=c.createLinearGradient(0,0,w,h);
      ink.addColorStop(0,'#b0cabe16');ink.addColorStop(1,'#5a9a882e');
      line([...hull,hull[0]],'#77a194ad',1,[],ink);
      line(ring,'#68988899',1,[],'#78a69310');
      for(const u of [.25,.5,.75])line(rim(u).map(xy),'#63938366',.9,[4,4]);
      for(let j=0;j<80;j+=8)line([pv,ring[j]],'#76a99d50',.8);
      line([xy([-.04,0,0]),xy([1.06,0,0])],'#6a81788a',1.1,[6,5]);
    }
    const relevant=active!==null&&(link.checked||truth===(source===0));
    const selected=i=>relevant&&(active===i||(active<0&&origin[i]===group(active)));
    view.lines.map((p,i)=>({i,path:p.map(xy)})).sort((a,b)=>
      selected(a.i)-selected(b.i)||a.path.at(-1)[2]-b.path.at(-1)[2]).forEach(({i,path})=>{
        const on=selected(i),color=tones[truth||link.checked&&on?origin[i]:0];
        c.globalAlpha=on?1:relevant?.19:.84;
        if(on)line(path,'#fffdf7',5.4);
        line(path,color,on?2.9:1.6,truth?[5,3]:[]);
        disc(path.at(-1),on?3.8:2.5,color);
        if(!truth)disc(path[0],2.5,color);
        hit.push({path,id:i});
        c.globalAlpha=1;
        if(on&&!close){
          const [x,y]=path.at(-1);
          text(index(i),x+(x>w/2?14:-14),y,color,'center','bold 11px monospace');
        }
      });
    function arrow(a,b,g){
      const color=tones[g],emphasis=relevant&&group(active)===g;
      const r=Math.atan2(b[1]-a[1],b[0]-a[0]);
      line([a,b],'#fffdf7',8);
      line([a,b],color,emphasis?5.5:4);
      hit.push({id:-1-g,path:[a,b]});
      if(Math.hypot(b[0]-a[0],b[1]-a[1])>12){
        const p=mix(a,b,close?.8:.63);
        line([-.55,.55].map(t=>[p[0]-7*Math.cos(r+t),p[1]-7*Math.sin(r+t)]).flatMap((v,i)=>i?[p,v]:[v]),color,2.6);
      }
    }
    function mark(p,id,caption,x,y){
      const color=tones[group(id)],r=active===id?6:4.5;
      c.font='bold 12px system-ui';
      const half=c.measureText(caption).width/2+5;
      x=clamp(x,half+6,w-half-6);y=clamp(y,16,h-16);
      line([p,[x,y]],color+'ab',1);
      disc(p,r+2,'#fffdf7');disc(p,r,color);
      text(caption,x,y,color,'center','bold 12px system-ui');
      hit.push({id,path:[p,p],label:[x-half,y-10,x+half,y+10]});
    }
    if(truth){
      arrow(pv,sv,1);arrow(sv,tv,2);
      if(!close)mark(pv,-1,'PV',pv[0],pv[1]+(pv[1]>h-48?-31:31));
      mark(sv,-2,'SV: B⁻  '+segment(1),sv[0]-18,sv[1]-58);
      mark(tv,-3,'TV: D⁰  '+segment(2),tv[0]+36,tv[1]+57);
      if(close)text('衰变顶点局部放大',12,16,tones[0],'left');
    }else{
      disc(pv,7,'#fffdf7');disc(pv,4,'#294039');
      text('重建 PV',pv[0],clamp(pv[1]+(pv[1]>h-54?-43:43),15,h-15),'#294039');
    }
  }
  function pick(view,p){
    let best=8,key=null;
    for(const {id,path,label} of view.hit){
      if(label&&p.x>=label[0]&&p.x<=label[2]&&p.y>=label[1]&&p.y<=label[3])return id;
      for(let j=1;j<path.length;j++){
        const v=pointDistance(p,path[j-1],path[j])-(id<0?2:0);
        if(v<=best){best=v;key=id}
      }
    }
    return key;
  }
  const info=k=>{
    const g=group(k),h=hadrons[g-1];
    if(k===-1)return [['顶点','PV'],['参考坐标 (mm)','(0, 0, 0)'],['关联径迹数',ids[0].length],['真值顶点编号',0]];
    if(k<0)return [
      ['飞行距离',segment(g)],['pₜ (GeV)',(h.pt/1000).toFixed(2)],['质量 (GeV)',(h.mass/1000).toFixed(3)],
      ['粒子编号 PDG ID',h.pdgId],['Lₓᵧ（相对 PV） (mm)',h.Lxy.toFixed(3)],
      ['衰变点 z (mm)',h.decayVertexZ.toFixed(3)],['衰变点 Δφ (rad)',fmt(h.decayVertexDPhi)],
      ['起点 → 终点',g===1?'PV → SV':'SV → TV'],['Δη',fmt(h.deta)],['Δφ (rad)',fmt(h.dphi)],
      ['粒子条码',h.barcode],['母强子条码',h.ftagTruthParentBarcode||'—']];
    const r=rows[k];
    return [['pₜ (GeV)',fmt(r.pt/1000)],['d₀ (mm)',fmt(r.d0)],['z₀ sin θ (mm)',fmt(r.z0SinTheta)],
      ['带符号 d₀ 显著度',fmt(r.lifetimeSignedD0Significance)],
      ...trackKeys.slice(0,19).flatMap((key,j)=>[0,1,5].includes(j)?[]:[[trackNames[j],fmt(r[key])]]),
      ['pₜ 占比',fmt(r.ptfrac)],['θ (rad)',fmt(r.theta)],['带符号 d₀ (mm)',fmt(r.lifetimeSignedD0)],
      ['带符号 z₀ sin θ (mm)',fmt(r.lifetimeSignedZ0SinTheta)]];
  };
  function subtitle(k){
    const g=group(k);
    if(!link.checked)return k<0?'模拟真值（已关闭关联）':'重建测量值';
    if(k<0)return (g?'直接关联':'关联')+'径迹 '+ids[g].map(index).join('、');
    return '真值来源 '+['主顶点 PV','B⁻ 衰变 SV','D⁰ 衰变 TV'][g]+'　顶点编号 '+rows[k].ftagTruthVertexIndex;
  }
  const tone=k=>tones[k>=0&&!link.checked?0:group(k)];
  const fields=(k,n)=>info(k).slice(0,n).map(([name,value])=>
    '<div><span>'+name+'</span><code>'+value+'</code></div>').join('');
  function render(){
    raf=0;
    const active=locked??hover;
    for(const v of views)draw(v,active);
    const signature=[active,locked,link.checked,source].join('/');
    if(signature===prev)return;
    prev=signature;
    for(const [key,b] of buttons){
      const visible=link.checked||key<0||source===1;
      b.style.setProperty('--tone',tone(key));
      b.setAttribute('aria-pressed',visible&&key===locked);
      b.classList.toggle('hot',visible&&active===key||link.checked&&active!==null&&
        ((active<0&&key>=0)||(key<0&&active>=0))&&group(key)===group(active));
    }
    const item=active??(link.checked?-2:0);
    $('#what').textContent=title(item);
    $('#what').style.color=tone(item);
    $('#relation').textContent=subtitle(item);
    $('#fields').innerHTML=fields(item);
    $('#unlock').hidden=locked===null;
  }
  function lazy(){if(!raf)raf=requestAnimationFrame(render)}
  function change(k,side=k<0?0:1){if(locked===null)source=side;hover=k;lazy()}
  function clearHover(){tip.hidden=true;change(null)}
  function lock(k,side=k<0?0:1){
    source=side;
    locked=locked===k?null:k;
    clearHover();
  }
  function show(k,e,side){
    if(k===null||locked!==null){clearHover();return}
    if(hover!==k||tip.hidden){
      tip.style.setProperty('--tone',tone(k));
      tip.innerHTML='<b>'+title(k)+'</b><p>'+subtitle(k)+'</p>'+fields(k,4);
      tip.hidden=false;
      change(k,side);
    }
    const w=tip.offsetWidth,h=tip.offsetHeight;
    const x=e.clientX+w+16<innerWidth?e.clientX+14:e.clientX-w-14;
    const y=e.clientY+h+18<innerHeight?e.clientY+14:e.clientY-h-14;
    tip.style.left=clamp(x,5,innerWidth-w-5)+'px';
    tip.style.top=clamp(y,5,innerHeight-h-5)+'px';
  }
  views.forEach((v,i)=>{
    function turn(dx,dy){
      last=i;
      v.axes=v.axes.map(a=>rotate(rotate(a,0,2,dx*.012),1,2,dy*.012));
      if(sync.checked)views[1-i].axes=v.axes;
      lazy();
    }
    bindDrag(v.canvas,{
      move:(p,e)=>{
        const k=pick(v,p);v.canvas.style.cursor=k===null?'grab':'pointer';show(k,e,i);
      },
      click:p=>lock(pick(v,p),i),leave:clearHover,drag:turn
    });
    v.canvas.onkeydown=e=>{
      const d={ArrowLeft:[-9,0],ArrowRight:[9,0],ArrowDown:[0,9],ArrowUp:[0,-9]}[e.key];
      if(d){e.preventDefault();turn(...d)}
    };
  });
  document.addEventListener('keydown',e=>{if(e.key==='Escape')lock(null)});
  $('#unlock').onclick=()=>lock(null);
  sync.onchange=()=>{if(sync.checked)views[1-last].axes=views[last].axes;lazy()};
  link.onchange=()=>lock(null);
  function focusVertices(on){
    zoom=on;
    $('#zoom').textContent=on?'查看完整喷注':'放大衰变顶点';
    $('#zoom').setAttribute('aria-pressed',on);
    lazy();
  }
  $('#zoom').onclick=()=>focusVertices(!zoom);
  $('#reset').onclick=()=>{
    for(const v of views)v.axes=original();
    sync.checked=link.checked=true;
    focusVertices(false);lock(null);
  };
  new ResizeObserver(lazy).observe($('#truth'));
  render();
}
Promise.all([openJSON('jet.json'),openJSON('decay.json')]).then(init).catch(loadError);
