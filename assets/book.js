const all = document.querySelector('#all'), toc = document.querySelector('.toc');
const toggles = [...document.querySelectorAll('.toggle')];
function toggle(button,open){
  button.closest('.listing').classList.toggle('closed',!open);
  button.innerText = open?'收起解读 −':'展开解读 ＋';
  button.setAttribute('aria-expanded',open);
}
function refresh(){
  const on=toggles.some(b=>b.getAttribute('aria-expanded')==='true');
  all.setAttribute('aria-pressed',on);
  all.innerText=on?'收起全部代码块解读':'展开全部代码块解读';
}
all?.addEventListener('click',()=>{
 const open=all.getAttribute('aria-pressed')!=='true';
 toggles.forEach(b=>toggle(b,open));
 refresh();
});
document.addEventListener('click',async e=>{
 let b=e.target;
 if(toc && !b.closest('summary'))toc.open=false;
 if(b.matches('.toggle')){
    toggle(b,b.getAttribute('aria-expanded')!=='true');
    refresh();
 }
 if(b.matches('.copy')){
   const code=b.closest('.listing').querySelector('pre code');
   try{await navigator.clipboard.writeText(code.textContent);b.innerText='已复制'}
   catch {getSelection().selectAllChildren(code);b.innerText='已选中'}
   setTimeout(()=>b.innerText='复制',1800)
 }
});
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&toc)toc.open=false});
function progress(){
 let length=document.documentElement.scrollHeight-innerHeight;
 document.querySelector('#progress').style.width=(length>0?Math.min(100,100*scrollY/length):0)+'%';
}
addEventListener('scroll',progress,{passive:true});
addEventListener('load',progress);
addEventListener('message', e=>{
 if(e.origin!==location.origin||e.data?.type!=='tutorial-resize')return;
 for(const f of document.querySelectorAll('iframe')){
   if(f.contentWindow===e.source&&Number.isFinite(e.data.height))f.style.height=Math.ceil(e.data.height)+'px';
 }
});

// Mirror the graph in the copyable PyTorch example directly below it.
addEventListener('message', event=>{
  if(event.origin!==location.origin || event.data?.type!=='autograd-demo')return;
  const frame=document.querySelector('iframe[src="assets/vis/autograd.html"]');
  if(!frame || frame.contentWindow!==event.source)return;
  const {square,values}=event.data;
  const weight=document.querySelector('#demo-weight'), loss=document.querySelector('#demo-loss');
  if(!weight || !loss || !Array.isArray(values) || values.length!==8 || !values.every(Number.isFinite))return;
  weight.textContent=Number.isInteger(values[0])?values[0].toFixed(1):String(values[0]);
  loss.innerHTML=square?'L = e ** <span class="hljs-number">2</span>':'L = <span class="hljs-built_in">abs</span>(e)';
  const row=(a,arrow)=>a.map(x=>String(x).padStart(6)).join(arrow);
  weight.closest('.listing').nextElementSibling.querySelector('.stdout').textContent=
    '          w        p        e        L\n前向 '+row(values.slice(0,4),' → ')+'\n反向 '+row(values.slice(4),' ← ');
});

// All three columns carry the first line of the source group they describe.
// Highlight that same group from the code, the gutter or the margin note.
const fadeEdges=pre=>{
  pre.classList.toggle('has-left',pre.scrollLeft>1);
  pre.classList.toggle('has-right',pre.scrollWidth-pre.clientWidth-pre.scrollLeft>1);
};
const sourceSizes=new ResizeObserver(entries=>{
  for(const {target} of entries)fadeEdges(target.closest('pre'));
});
// A native selection may collapse an empty line between two grid cells.
// Use the underlying text nodes to keep the selected Python source intact.
document.addEventListener('copy',event=>{
  const sel=getSelection();
  if(!event.clipboardData||sel?.rangeCount!==1||sel.isCollapsed)return;
  const range=sel.getRangeAt(0),parent=range.commonAncestorContainer;
  const el=parent.nodeType===Node.TEXT_NODE?parent.parentElement:parent;
  if(!el.closest?.('.listing pre code'))return;
  event.clipboardData.setData('text/plain',range.toString());
  event.preventDefault();
});
document.querySelectorAll('.split').forEach(split=>{
  const listing=split.closest('.listing');
  const pre=split.querySelector('pre');
  sourceSizes.observe(pre);
  sourceSizes.observe(pre.querySelector('code'));
  pre.addEventListener('scroll',()=>fadeEdges(pre),{passive:true});
  const rows=new Map();
  for(const el of split.querySelectorAll('[data-line]')){
    const key=el.dataset.line;
    if(!rows.has(key))rows.set(key,[]);
    rows.get(key).push(el);
  }
  let active,pinned;
  function mark(key){
    if(key===active)return;
    rows.get(active)?.forEach(el=>el.classList.remove('linked'));
    active=key;
    rows.get(active)?.forEach(el=>el.classList.add('linked'));
  }
  const line=e=>e.target.closest('[data-line]')?.dataset.line;
  split.addEventListener('pointerover',e=>{
    if(e.pointerType!=='touch'&&!pinned&&!listing.classList.contains('closed'))mark(line(e));
  });
  split.addEventListener('pointerleave',()=>mark(pinned));
  split.addEventListener('focusin',e=>{
    if(e.target.matches('.annotation:focus-visible')){
      pinned=undefined;
      mark(line(e));
    }
  });
  split.addEventListener('focusout',()=>mark(pinned));
  split.addEventListener('click',e=>{
    if(e.target.closest('a')||!getSelection().isCollapsed||listing.classList.contains('closed'))return;
    const key=line(e);
    pinned=pinned===key?undefined:key;
    mark(pinned);
  });
  split.addEventListener('keydown',e=>{
    if(e.key==='Escape'){
      pinned=undefined;
      mark();
    }
  });
  listing.querySelector('.toggle').addEventListener('click',()=>{
    pinned=undefined;
    mark();
  });
  // On older engines that predate row subgrids, measure and share the
  // maximum natural height of the three cells in each group.
  if(!CSS.supports('grid-template-rows','subgrid')){
    const fit=()=>{
      for(const group of rows.values())for(const el of group)el.style.minHeight='';
      const sizes=Array.from(rows.values(),group=>[group,Math.max(...group.map(el=>el.offsetHeight))]);
      for(const [group,h] of sizes)for(const el of group)el.style.minHeight=h+'px';
    };
    new ResizeObserver(fit).observe(split.querySelector('pre'));
    document.fonts.ready.then(fit);
  }
});
