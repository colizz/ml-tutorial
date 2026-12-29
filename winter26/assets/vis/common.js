'use strict';
const $ = s => document.querySelector(s);
const clamp = (x,l,r) => Math.min(r,Math.max(l,x));
const index = i => String(i+1).padStart(2,'0');
const fmt = (v,n=4) => !Number.isFinite(v)?'—':+v.toPrecision(n)+'';
const trackKeys = [
  'd0','z0SinTheta','dphi','deta','qOverP','lifetimeSignedD0Significance',
  'lifetimeSignedZ0SinThetaSignificance','phiUncertainty','thetaUncertainty',
  'qOverPUncertainty','numberOfPixelHits','numberOfSCTHits',
  'numberOfInnermostPixelLayerHits','numberOfNextToInnermostPixelLayerHits',
  'numberOfInnermostPixelLayerSharedHits','numberOfInnermostPixelLayerSplitHits',
  'numberOfPixelSharedHits','numberOfPixelSplitHits','numberOfSCTSharedHits',
  'pt_btagJes','eta_btagJes'
];
const trackNames = [
  'd₀ (mm)','z₀ sin θ (mm)','Δφ (rad)','Δη','q/p (MeV⁻¹)','带符号 d₀ 显著度','带符号 z₀ sin θ 显著度',
  'σ(φ) (rad)','σ(θ) (rad)','σ(q/p) (MeV⁻¹)','像素命中','SCT 命中','最内像素层命中','次内像素层命中',
  '最内层共享命中','最内层分裂命中','像素共享命中','像素分裂命中','SCT 共享命中',
  'Jet pₜ (MeV)','Jet η'
];
function fit(canvas) {
  const r=canvas.getBoundingClientRect(),s=clamp(window.devicePixelRatio,1,3);
  const w=Math.round(s*r.width),h=Math.round(s*r.height);
  if (w!==canvas.width || h!==canvas.height) { canvas.width=w;canvas.height=h; }
  const ctx=canvas.getContext('2d');
  ctx.setTransform(s,0,0,s,0,0);
  ctx.clearRect(0,0,r.width,r.height);
  return {ctx,w:r.width,h:r.height};
}
function local(canvas,e) {
  const r=canvas.getBoundingClientRect();
  return {x:e.clientX-r.left,y:e.clientY-r.top};
}
function bindDrag(canvas,{move,click,drag,leave}) {
  let origin=null,prev=null,dragging=false;
  canvas.addEventListener('pointerdown',e=>{
    if(!e.isPrimary || e.button!==0) return;
    origin=prev=local(canvas,e);canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointermove',e=>{
    if(!e.isPrimary) return;
    const p=local(canvas,e);
    if (!origin) { if(e.pointerType!=='touch') move(p,e);return; }
    if (!dragging && Math.hypot(p.x-origin.x,p.y-origin.y)>3) {
      dragging=true;leave();document.body.classList.add('dragging');
    }
    if(dragging) { drag(p.x-prev.x,p.y-prev.y);prev=p; }
  });
  function end(e){
    if(!e.isPrimary || !origin) return;
    const p=local(canvas,e);
    if(!dragging && e.type==='pointerup') click(p,e);
    origin=prev=null;dragging=false;document.body.classList.remove('dragging');
  }
  for(const ev of ['pointerup','pointercancel','lostpointercapture']) canvas.addEventListener(ev,end);
  canvas.addEventListener('pointerleave',()=>{if(!origin) leave();});
}
async function openJSON(file) {
  const r=await fetch(file);
  if(!r.ok) throw Error('HTTP '+r.status+' '+file);
  return r.json();
}
function loadError(e) {
  console.error(e);
  $('main').innerHTML='<p class="bad">暂时无法读取图表数据。请从课程网站打开，或刷新重试。</p>';
}
if(window.parent!==window) new ResizeObserver(()=>{
  parent.postMessage({type:'tutorial-resize',height:Math.ceil($('main').getBoundingClientRect().height)+1},'*');
}).observe($('main'));
