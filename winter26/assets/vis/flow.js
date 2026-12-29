'use strict';
// Every colored cell comes from one evaluated jet. Keep all axes in tensor order.
const ink='#24423c',green='#175e59',red='#ad4e32',gray='#60776c';
const labels=['b','c','light'];
const cfg = {
  input:['输入','标准化输入','X = [tracks, jet]','每一条有效径迹都占一行。前 19 列来自径迹，末两列是共享的喷注属性。在底图阅读对应的列名。','径迹','输入列'],
  mask:['掩码','有效位置','valid ∈ {0, 1}ᵀ','1 是真实径迹，0 是补齐长度的空位。注意力和池化都在 softmax 前把无效位置置为负无穷，得到零权重。','掩码','槽位'],
  project:['投影','输入投影','X₀ = Linear(X)','把 21 个输入特征映射到同一隐空间。每条径迹独立通过相同的线性层，暂时还没有交换信息。','径迹','通道'],
  block:['编码器','编码器输出','Y = EncoderLayer(X, valid)','每层先通过多头注意力让径迹交换信息，再通过前馈网络逐条处理。两条支路都先做归一化，并把结果与支路输入相加。','径迹','通道'],
  start:['层输入','本层输入','X = 上一步的输出','第一层接收投影后的径迹，后面的层读取前一层的输出。虚线表示绕开子层的残差路径。','径迹','通道'],
  norm1:['归一化','第一次层归一化','Z = LayerNorm₁(X)','在同一条径迹的特征维度上做归一化。每个头都从 Z 生成自己的查询、键和值。','径迹','通道'],
  q:['Q','查询向量','Qₕ = Linear_q(Z)','这一行描述当前径迹要查找的信息。它与各条径迹的键做点积，决定从哪里读取信息。','径迹','头内通道'],
  k:['K','键向量','Kₕ = Linear_k(Z)','每条径迹生成一个键，供其他径迹的查询匹配。计算注意力分数时，键矩阵先转置。','径迹','头内通道'],
  v:['V','值向量','Vₕ = Linear_v(Z)','每行是对应径迹能够传递的内容。注意力矩阵控制每个查询能读到多少内容。','径迹','头内通道'],
  scores:['打分','缩放点积','S = Qₕ Kₕᵀ / √dₕ','行是发出查询的径迹，列是被查询的径迹。除以头维度的平方根，让点积的尺度更稳定。','查询','键'],
  attention:['注意力','掩码与注意力','A = softmax(mask(S), dim=−1)','每一行表示一条径迹如何分配注意力。沿行做 softmax，所有有效列的权重之和为 1。切换注意力头可比较不同的关系。','查询','键'],
  context:['加权','单头输出','Cₕ = A Vₕ','用每行注意力权重对所有值向量求加权和。每条径迹都获得了其他径迹的上下文。','径迹','头内通道'],
  merge:['拼接','合并注意力头','C = cat([C₁, …, Cₕ], dim=−1)','按列拼接所有头。拖动热图下面的滑块，可以查看每个头的输出落在哪些列。','径迹','通道'],
  out:['线性层','输出投影','ΔX = Linear(C)','用线性层重新组合各头的通道。输出和本层输入的形状相同，才能相加。','径迹','通道'],
  add1:['残差 ①','第一次残差相加','U = X + ΔX','沿虚线保留层输入，把注意力分支计算出的增量加上去。得到的 U 也是前馈网络的输入。','径迹','通道'],
  norm2:['归一化','第二次层归一化','Z′ = LayerNorm₂(U)','在前馈网络之前，沿最后一维再做一次归一化。这一层的缩放和平移参数与第一次归一化相互独立。','径迹','通道'],
  ff1:['展开','前馈隐层','M = GELU(Linear₁(Z′))','先把每行特征映射到更宽的隐层，再应用 GELU 非线性函数。各条径迹共享这一组参数。','径迹','隐层通道'],
  ff2:['压缩','前馈输出','ΔU = Dropout(Linear₂(M))','第二个线性层将通道数投影回原来的宽度。图中使用评估模式，Dropout 不会随机丢弃任何元素。','径迹','通道'],
  add2:['残差 ②','本层输出','Y = U + ΔU','第二条残差支路加回 U。编码器改变每条径迹携带的内容，保留径迹数与通道数。','径迹','通道'],
  final:['编码器输出','最后一层的输出','Y = EncoderLayerₗ(…, valid)','所有编码器都已经计算完毕。每一行对应一条有效径迹，行内的特征融合了其他径迹提供的信息。','径迹','通道'],
  norm:['末次归一化','汇聚前的归一化','Z = LayerNorm(Y)','最后一个编码器之后再做层归一化。下一步将可变行数的矩阵汇聚成一个固定长度的喷注向量。','径迹','通道'],
  weight:['池化权重','全局注意力权重','w = softmax(mask(Linear(Z)))','每条径迹得到一个标量分数。屏蔽无效位置后对所有径迹做 softmax，得到一组总和为 1 的权重。','权重','径迹'],
  pool:['汇聚','喷注向量','g = Σᵢ wᵢ Zᵢ','用同一组池化权重加权每个通道。所有径迹合成一个向量，每个喷注的表示具有相同长度。','喷注','通道'],
  logits:['分类','三类原始分数','logits = Linear(g)','线性层按 b、c、light 的顺序给出三个分数。训练时把这些分数直接送入交叉熵损失。','喷注','类别'],
  prob:['概率','分类概率','p = softmax(logits)','在三个类别之间做 softmax。三个输出的和为 1，其中最大的分量决定预测类别。','喷注','类别']
};

function pages(f) {
  const stages=[], L=f.layers.length;
  const edge=(a,b,mode='')=>[a,b,mode];
  function node(key,data,x,y=0,target=null,override) {
    const multi=Array.isArray(data[0]?.[0]);
    const vector=!Array.isArray(data[0]);
    const shape=multi?[data.length,data[0].length,data[0][0].length]:vector?[data.length]:[data.length,data[0].length];
    return {key,label:override??cfg[key][0],cube:multi?data:[vector?[data]:data],multi,shape:shape.join('×'),x,y,target,
            headWidth:f.layers[0].q[0][0].length};
  }
  function stage(name,part,nodes,edges,start=0) {
    stages.push({name,part,nodes,edges:edges??nodes.slice(1).map((_,i)=>edge(i,i+1)),start});
  }
  const mask=f.mask.map(Number);
  const global=[node('input',f.input,0),node('project',f.project,1),
    ...f.layers.map((l,i)=>node('block',l.add2,i+2,0,2*i+1,'编码器 '+(i+1))),
    node('norm',f.norm,L+2),node('pool',f.pool,L+3,0,2*L+1),node('logits',f.logits,L+4,0,2*L+1),
    node('prob',f.prob,L+5),node('mask',mask,0,.98)];
  const edges=global.slice(1,-1).map((_,i)=>edge(i,i+1));
  for(const n of [ ...f.layers.map((_,i)=>2+i),L+3 ])edges.push(edge(global.length-1,n,'mask'));
  // Place the padding mask beside the input in the keyboard / button traversal.
  const reorder=id=>id===0?0:id===global.length-1?1:id+1;
  stage('全图','overview',[global[0],global.at(-1),...global.slice(1,-1)],edges.map(([a,b,k])=>edge(reorder(a),reorder(b),k)));
  f.layers.forEach((l,i)=>{
    const name='第 '+(i+1)+' 层';
    const merge=l.context[0].map((_,r)=>l.context.flatMap(m=>m[r]));
    const input=i===0?f.project:f.layers[i-1].add2;
    stage(name,'attention',[
      node('start',input,0),node('norm1',l.norm1,1),node('q',l.q,2,-1),node('k',l.k,2,0),
      node('v',l.v,2,1),node('scores',l.scores,3,-.45),node('mask',mask,3,.48),
      node('attention',l.attention,4),node('context',l.context,5),node('merge',merge,6),
      node('out',l.out,7),node('add1',l.add1,8,0,2*i+2)
    ],[edge(0,1),edge(1,2),edge(1,3),edge(1,4),edge(2,5),edge(3,5),edge(5,7),
       edge(6,7,'weight'),edge(4,8,'value'),edge(7,8),edge(8,9),edge(9,10),edge(10,11),edge(0,11,'skip')],7);
    stage(name,'ffn',[
      node('add1',l.add1,0),node('norm2',l.norm2,1),node('ff1',l.ff1,2),node('ff2',l.ff2,3),
      node('add2',l.add2,4,0,2*i+3)
    ],[edge(0,1),edge(1,2),edge(2,3),edge(3,4),edge(0,4,'skip')],2);
  });
  stage('汇聚与分类','pool',[
    node('final',f.layers.at(-1).add2,0),node('norm',f.norm,1),
    node('mask',mask,1,1),node('weight',f.weight,2),node('pool',f.pool,3),
    node('logits',f.logits,4),node('prob',f.prob,5)
  ],[edge(0,1),edge(1,3),edge(2,3,'weight'),edge(3,4),edge(1,4,'parallel'),edge(4,5),edge(5,6)],3);
  return stages;
}

function range(n){
  // Compare heads and column windows using one color scale per tensor.
  if(n.scale)return n.scale;
  if(n.key==='mask'||n.key==='prob')return n.scale=[0,1];
  let abs=1e-12;
  for(const m of n.cube)for(const row of m)for(const v of row)abs=Math.max(abs,Math.abs(v));
  return n.scale=[n.key==='weight'||n.key==='attention'?0:-abs,abs];
}
function color(v,m) {
  const s=Math.min(1,Math.abs(v/m)),base=[245,242,232],target=v<0?[177,71,42]:[12,103,94];
  return 'rgb('+base.map((b,i)=>Math.round(b*(1-s)+target[i]*s)).join(',')+')';
}
function layout(graph,w){
  // Keep overview labels readable when the encoder stack grows to 6–7 layers.
  const count=1+Math.max(...graph.nodes.map(n=>n.x));
  const canonical=Math.max(count*(graph.part==='overview'?94:112),Math.min(w,1140));
  return {count,canonical,step:canonical/count};
}
function graphView(canvas,graph,selection,over,head,pan) {
  const {ctx:c,w,h}=fit(canvas);
  const {count,canonical,step}=layout(graph,w);
  const g=pan.zoom;
  // Zoom and pan in diagram coordinates. Keep a few nodes in reach at every scale.
  const room=Math.max(0,(g*canonical-w)/2)+Math.min(140,w*.32);
  pan.x=clamp(pan.x,-room,room);
  pan.y=clamp(pan.y,-105*g,105*g);
  const center=graph.part==='attention'?0:graph.part==='ffn'?23:-18;
  const nodes=graph.nodes.map(n=>{
    const featureCount=n.cube[0][0].length;
    const wide=n.cube[0].length===1;
    const small=graph.part==='attention';
    const width=Math.min(step*.6,wide?87:small?53:71);
    const height=wide?(featureCount>3?17:27):small?35:61;
    return {...n,x:(n.x-(count-1)/2)*step,y:n.y*90+center,w:width,h:height};
  });
  const X=w*.5+pan.x,Y=h*.5+pan.y;
  graph.hit=nodes.map(n=>({x:X+g*n.x,y:Y+g*n.y,w:g*(n.w+22),h:g*(n.h+49)}));
  c.save();c.translate(X,Y);c.scale(g,g);
  const is=(i)=>over===i||over===-1&&selection===i;
  graph.edges.forEach(([a,b,mode])=>{
    const A=nodes[a],B=nodes[b];
    const hi=is(b)||is(a),skip=['skip','parallel'].includes(mode);
    const col=hi?red:(mode==='mask'||mode==='weight')?'#977e56':'#7f9488';
    let x=A.x+A.w*.5+9,y=A.y,end=B.x-B.w*.5-8,ey=B.y,angle=0;
    const mid=(x+end)*.5;
    c.beginPath();c.lineWidth=hi?2:1.22;c.strokeStyle=col;
    if(skip){
      c.setLineDash([5,4]);c.moveTo(A.x,A.y-A.h/2-30);
      const y0=graph.part==='attention'?-142:-94;
      end=B.x;ey=B.y-B.h/2-30;angle=Math.PI/2;
      c.lineTo(A.x,y0+10);c.quadraticCurveTo(A.x,y0,A.x+10,y0);
      c.lineTo(B.x-10,y0);c.quadraticCurveTo(B.x,y0,B.x,y0+10);c.lineTo(end,ey);
    }else if(mode==='mask'){
      c.setLineDash([3,4]);c.moveTo(x,y);
      end=B.x;ey=B.y+B.h/2+29;angle=-Math.PI/2;
      c.lineTo(end-8,y);c.quadraticCurveTo(end,y,end,y-8);c.lineTo(end,ey);
    }else if(mode==='value'){
      end=B.x;ey=B.y+B.h/2+29;angle=-Math.PI/2;
      c.moveTo(x,y);c.lineTo(end-8,y);c.quadraticCurveTo(end,y,end,y-8);c.lineTo(end,ey);
    }else{
      c.moveTo(x,y);c.bezierCurveTo(mid,y,mid,ey,end,ey);
    }
    c.stroke();c.setLineDash([]);c.save();c.translate(end,ey);c.rotate(angle);
    c.beginPath();c.moveTo(0,0);c.lineTo(-6,3.3);c.lineTo(-6,-3.3);c.fillStyle=col;c.fill();c.restore();
  });
  nodes.forEach((n,i)=>{
    const active=selection===i,hot=over===i,fg=active?red:hot?green:ink;
    const m=n.cube[n.multi?head:0],max=range(n)[1];
    const W=n.w,H=n.h;
    c.save();c.translate(n.x,n.y);
    if(active||hot){
      c.fillStyle=active?'#f6e6d7':'#e3eee4';c.beginPath();c.roundRect(-W/2-12,-H/2-27,W+24,H+51,8);c.fill();
    }
    c.textBaseline='middle';c.textAlign='center';c.fillStyle=fg;c.font='600 13px system-ui';
    c.fillText(n.label,0,-H/2-17);
    c.font='12px SFMono-Regular,Consolas,monospace';c.fillStyle=active?red:gray;c.fillText(n.shape,0,H/2+15);
    c.save();c.transform(1,-.09,0,1,0,0);
    if(n.multi || n.key==='block'){
      const depth=n.multi?Math.min(5,n.cube.length):3;
      for(let j=depth-1;j>0;j--){
        c.fillStyle='#dce8df';c.fillRect(-W/2+j*2,-H/2-j*1.4,W,H);
        c.strokeStyle='#7ba093';c.lineWidth=.7;c.strokeRect(-W/2+j*2,-H/2-j*1.4,W,H);
      }
    }
    c.fillStyle='#f8f5ee';c.fillRect(-W/2,-H/2,W,H);
    // Only the miniature subsamples. Every value is inspectable in the lower matrix.
    const stride=Math.ceil(m[0].length/25),cols=Math.ceil(m[0].length/stride),dw=W/cols,dh=H/m.length;
    m.forEach((r,row)=>{
      for(let j=0;j<cols;j++){
        const val=r[j*stride];
        c.fillStyle=color(val,max);
        c.fillRect(-W/2+j*dw,-H/2+row*dh,dw-.26,dh-.26);
      }
    });
    c.lineWidth=active?2:1;c.strokeStyle=active?red:'#6b9589';c.strokeRect(-W/2,-H/2,W,H);
    c.restore();c.restore();
  });
  c.restore();
  if(graph.hit.some(n=>n.x<0 || n.x>w)) {
    for(const sign of [-1,1]){
      if(!graph.hit.some(n=>sign<0?n.x<0:n.x>w))continue;
      const start=sign===1?w:0;
      const fade=c.createLinearGradient(start,0,start-sign*25,0);
      fade.addColorStop(0,'#faf9f2');fade.addColorStop(1,'#faf9f200');
      c.fillStyle=fade;c.fillRect(start,0,-sign*25,h);
      c.fillStyle=green;c.font='24px sans-serif';c.textAlign='center';c.fillText(sign<0?'‹':'›',start-sign*10,h/2+8);
    }
  }
}

function inspectGrid(canvas,n,head,cursor) {
  const {ctx:c,w,h}=fit(canvas),m=n.cube[n.multi?head:0];
  const rows=m.length,cols=m[0].length,[lo,hi]=range(n);
  const W=w-65,H=rows===1?Math.min(80,h*.4):h-43;
  // A 640-channel FFN would be subpixel even at desktop widths.
  const visible=cols<=40?cols:Math.min(cols,W>=444?64:32);
  const sx=39,sy=(h-H)*.5+7,dx=W/visible,dy=H/rows;
  const r=cursor.r=clamp(cursor.r,0,rows-1),s=cursor.s=clamp(cursor.s,0,cols-1);
  const start=cursor.start=clamp(cursor.start,Math.max(0,s-visible+1),Math.min(cols-visible,s));
  const end=start+visible;
  $('#columnWindow').hidden=cols===visible;
  if(cols!==visible){
    $('#rangeLabel').textContent='列 '+(start+1)+'–'+end+' / '+cols;
    $('#columnStart').max=cols-visible+1;
    $('#columnStart').value=start+1;
    $('#older').disabled=start===0;
    $('#newer').disabled=end===cols;
  }
  c.font='11px SFMono-Regular,Consolas,monospace';c.textAlign='center';c.textBaseline='middle';
  const space=clamp(dx*.07,.26,1.5);
  const gap=Math.ceil(29/dx);
  const classes=n.key==='logits'||n.key==='prob';
  for(let j=start;j<end;j++){
    c.fillStyle=j===s?red:gray;
    if(j===s || ((j-start)%gap===0 && Math.abs(j-s)>=gap))c.fillText(classes?labels[j]:j+1,sx+(j-start+.5)*dx,sy-13);
  }
  m.forEach((row,i)=>{
    c.fillStyle=i===r?red:gray;
    if(dy>12||i===r||i%2===0&&Math.abs(i-r)>1)c.fillText(i+1,sx-15,sy+(i+.5)*dy);
    for(let j=0;j<visible;j++){
      const v=row[start+j];
      c.fillStyle=color(v,hi);c.fillRect(sx+j*dx,sy+i*dy,dx-space,dy-space);
      if(dx>44 && dy>17){
        c.fillStyle=Math.abs(v)>hi*.58?'#fff':ink;
        c.fillText(n.key==='prob'||dx>110?fmt(v,6):v.toFixed(3),sx+(j+.5)*dx,sy+(i+.5)*dy);
      }
    }
  });
  const x=sx+(s-start)*dx,y=sy+r*dy;
  c.fillStyle='#ad4e3215';
  if(rows>1){c.fillRect(sx,y,W,dy);c.fillRect(x,sy,dx,H);}
  c.lineWidth=3;c.strokeStyle='#fffff0';c.strokeRect(x,y,dx-space,dy-space);
  c.lineWidth=1.8;c.strokeStyle=red;c.strokeRect(x,y,dx-space,dy-space);
  $('#min').textContent=fmt(lo,3);$('#max').textContent=fmt(hi,3);
  $('#legend i').style.background=lo<0?'':'linear-gradient(90deg,#f4f1e8,#0c675e)';
  const [, , , ,rowName,colName]=cfg[n.key];
  const input=n.key==='input';
  const name=classes?labels[s]:input?trackNames[s].split(' (')[0]+'（标准化）':colName+' '+(s+1);
  let coords=rows===1?name:rowName+' '+index(r)+'  ›  '+name;
  if(n.key==='merge'){
    const size=n.headWidth;
    coords+='　头 '+(1+Math.floor(s/size))+' 内第 '+(s%size+1)+' 列';
  }
  if(n.key==='attention'||n.key==='weight')coords+='　Σ = '+fmt(m[r].reduce((a,b)=>a+b,0),4);
  if(n.multi)coords='头 '+(head+1)+'　'+coords;
  $('#coords').textContent=coords;$('#number').textContent=fmt(m[r][s],8);
  return {sx,sy,dx,dy,rows,cols,start,visible};
}

function initFlow([f,jet]){
  if(f.input.length!==jet.tracks.length || f.mask.filter(Boolean).length!==jet.tracks.length)throw Error('Jet and tensor count mismatch');
  const stages=pages(f),graph=$('#graph'),grid=$('#grid');
  const N=f.input.length,H=f.layers[0].q.length,D=f.project[0].length,L=f.layers.length;
  const pan={x:0,y:0,zoom:1},cursor={r:0,s:0,start:0};
  let stage=0,pos=0,over=-1,head=0,bounds,queued=false;
  $('#source').textContent='事例 '+jet.event+'　'+N+' 条径迹　'+L+' 层　'+H+' 头　'+D+' 维';
  f.prob.forEach((p,i)=>{
    const s=document.createElement('span');s.className='score';
    const name=labels[i],color=['#326ba5','#c4622d','#208465'][i];
    // Exported probabilities have six decimal places, or four as percentages.
    const percent=(100*p).toFixed(4).replace(/0{1,2}$/,'');
    s.innerHTML='<b>'+name+'</b><u><i style="background:'+color+';width:'+(100*p)+'%"></i></u><code>'+percent+'%</code>';
    $('#scores').append(s);
  });
  const stageButtons=[];
  function btn(where,name,handler) {
    const b=document.createElement('button');
    b.type='button';b.textContent=name;b.onclick=handler;where.append(b);return b;
  }
  stages.forEach((s,i)=>{
    if(s.part==='ffn')return;
    if(i>0){
      const sep=document.createElement('span');sep.className='sep';sep.textContent='›';
      $('#stages').append(sep);
    }
    stageButtons.push([btn($('#stages'),s.name,()=>change(i)),s.name]);
  });
  function heatmap(){
    bounds=inspectGrid(grid,stages[stage].nodes[pos],head,cursor);
  }
  function render(){
    graphView(graph,stages[stage],pos,over,head,pan);
    heatmap();
    $('#zoomNow').textContent=Math.round(100*pan.zoom)+'%';
  }
  function redraw(){
    if(!queued){queued=true;requestAnimationFrame(()=>{render();queued=false;});}
  }
  function reset(){
    pan.x=pan.y=0;pan.zoom=clamp((graph.clientWidth-18)/layout(stages[stage],graph.clientWidth).canonical,.87,1);
    over=-1;render();ensureVisible();
  }
  function ensureVisible(zooming=false){
    const n=stages[stage].hit[pos];
    const w=graph.clientWidth,h=graph.clientHeight;
    const padx=n.w*.5+(zooming?5:12),pady=n.h*.5+(zooming?3:9);
    pan.x+=clamp(n.x,padx,w-padx)-n.x;
    pan.y+=clamp(n.y,pady,h-pady)-n.y;
    redraw();
  }
  function pick(i,show=true){
    const s=stages[stage],node=s.nodes[i];
    pos=i;over=-1;cursor.r=cursor.s=cursor.start=0;
    const [,title,code,desc,r,c]=cfg[node.key];
    $('#steps').textContent=index(i)+' / '+s.nodes.length;
    $('#prev').disabled=i===0;$('#next').disabled=i===s.nodes.length-1;
    $('#title').textContent=node.key==='block'?node.label+' 输出':title;
    $('#tshape').textContent=node.shape;
    $('#formula').textContent=code;
    $('#desc').textContent=desc;
    const axis=node.key==='mask'?'保留文件中的 '+f.mask.length+' 个槽位，含 '+N+' 条有效径迹。':node.cube[0].length===1?'横轴为'+c+'。':'纵轴为'+r+'，横轴为'+c+'。';
    $('#units').textContent=(node.multi?'依次按头、行、列排列，各头共用色标。':'')+axis+(node.key==='mask'?'':node.cube[0].length===1?'省略批维度。':'图中只画有效行，省略批维度。');
    const enter=$('#enter');
    enter.hidden=node.target==null;
    if(!enter.hidden){
      const dest=stages[node.target];
      enter.textContent='进入 '+dest.name+(dest.part==='ffn'?'的前馈网络':'')+' →';
      enter.onclick=()=>change(node.target);
    }
    if(show){render();ensureVisible();}
  }
  function change(i) {
    const s=stages[i];stage=i;over=-1;
    stageButtons.forEach(([b,name])=>b.setAttribute('aria-pressed',s.name===name));
    const sub=$('#sub');sub.replaceChildren();
    if(['attention','ffn'].includes(s.part)){
      const start=s.part==='attention'?i:i-1;
      ['多头注意力','前馈网络'].forEach((label,j)=>{
        btn(sub,label,()=>change(start+j)).setAttribute('aria-pressed',i===start+j);
      });
      if(s.part==='attention'){
        const select=document.createElement('select');select.id='head';
        select.setAttribute('aria-label','选择注意力头');
        for(let j=0;j<H;j++)select.add(new Option('头 '+(j+1),j));
        select.value=head;
        select.onchange=()=>{head=Number(select.value);if(!s.nodes[pos].multi)pick(7);else render();};
        sub.append(select);
      }
    }else{
      const desc=document.createElement('b');desc.textContent=s.part==='pool'?'从 '+N+' 条径迹到 3 类概率':'选择上方的层，展开内部计算';
      sub.append(desc);
    }
    pick(s.start,false);reset();
  }
  function step(d){pick(clamp(pos+d,0,stages[stage].nodes.length-1));}
  function zoom(d){
    const n=stages[stage].hit[pos];
    const z=clamp(pan.zoom*d,.55,2.4);
    pan.x-=(n.x-graph.clientWidth/2-pan.x)*(z/pan.zoom-1);
    pan.y-=(n.y-graph.clientHeight/2-pan.y)*(z/pan.zoom-1);
    pan.zoom=z;render();ensureVisible(true);
  }
  $('#prev').onclick=()=>step(-1);$('#next').onclick=()=>step(1);
  $('#zoomIn').onclick=()=>zoom(1.2);$('#zoomOut').onclick=()=>zoom(1/1.2);$('#reset').onclick=reset;
  const hit=p=>stages[stage].hit.findIndex(n=>Math.abs(p.x-n.x)<=n.w/2 && Math.abs(p.y-n.y)<=n.h/2);
  bindDrag(graph,{
    move:p=>{over=hit(p);graph.style.cursor=over<0?'grab':'pointer';redraw();},
    click:p=>{const i=hit(p);if(i>=0)pick(i);},
    drag:(dx,dy)=>{pan.x+=dx;pan.y+=dy;redraw();},
    leave:()=>{over=-1;redraw();}
  });
  graph.onkeydown=e=>{
    if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();step(e.key==='ArrowLeft'?-1:1);}
  };
  grid.onpointermove=grid.onpointerdown=e=>{
    const {x,y}=local(grid,e),{sx,sy,dx,dy,visible,start,rows}=bounds;
    const j=Math.floor((x-sx)/dx),i=Math.floor((y-sy)/dy);
    if(j>=0&&i>=0&&j<visible&&i<rows && (cursor.s!==j+start || cursor.r!==i)){
      cursor.s=j+start;cursor.r=i;heatmap();
    }
  };
  function columns(start){
    const first=clamp(start,0,bounds.cols-bounds.visible);
    cursor.s+=first-cursor.start;
    cursor.start=first;
    heatmap();
  }
  $('#older').onclick=()=>columns(bounds.start-bounds.visible);
  $('#newer').onclick=()=>columns(bounds.start+bounds.visible);
  $('#columnStart').oninput=e=>columns(Number(e.target.value)-1);
  grid.onkeydown=e=>{
    const d={ArrowLeft:[0,-1],ArrowRight:[0,1],ArrowUp:[-1,0],ArrowDown:[1,0]}[e.key];
    if(d){e.preventDefault();cursor.r+=d[0];cursor.s+=d[1];heatmap();}
    else if(e.key==='Home'||e.key==='End'){
      e.preventDefault();cursor.s=e.key==='Home'?0:bounds.cols-1;heatmap();
    }
  };
  change(0);
  new ResizeObserver(reset).observe(graph);
  new ResizeObserver(redraw).observe(grid);
}
Promise.all([openJSON('flow.json'),openJSON('jet.json')]).then(initFlow).catch(loadError);
