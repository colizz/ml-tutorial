// Browser-only, three-class adaptation of TensorFlow Playground's interaction model.
// The HTML/CSS and control layout are derived from tensorflow/playground (see LICENSE).
import { Network, randomStream, shuffle } from './model.js';

const $ = sel => document.querySelector(sel);
const $$ = sel => [...document.querySelectorAll(sel)];
const labels = ['b', 'c', 'light'];
const colors = [[8,119,189], [245,147,34], [18,147,111]];
const neutral = [232,234,235];
const clip = x => Math.max(0, Math.min(1, x));
const rgb = c => 'rgb(' + c.join(',') + ')';
const px = x => x + 'px';
const enabled = id => $('#' + id).checked;
const value = id => $('#' + id).value;
const fmt = x => Math.abs(x) > 999 ? x.toPrecision(3) : x.toFixed(3);
const controls = ['learningRate','activations','regularizations','regularRate','percTrainData',
  'noise','batchSize','show-test-data','discretize','hide-points','full-range'];
const settings = {
  learningRate:'学习率',activation:'激活函数',regularization:'正则化',regularizationRate:'正则化强度',
  problem:'任务类型',dataset:'样本数',ratio:'训练集占比',noise:'标签噪声',batch:'批大小',
  layers:'增减隐藏层',test:'显示测试集',discrete:'离散化输出'
};
let data, samples, perClass, sampleIndex = 1;
let train, test, net, domain, history, epoch, frame;
let shape = [4,4], mask = [true,true], seed = 1829;
let nodes, parameters, hovered, pin, editing, probe;
const heat = $('#field'), ctx = heat.getContext('2d');
const large = ctx.createImageData(heat.width, heat.height);
const histCtx = $('#linechart').getContext('2d');

function el(parent, type, className, text) {
  const n = document.createElement(type);
  if (className) n.className = className;
  if (text !== undefined) n.textContent = text;
  parent.appendChild(n);
  return n;
}

function button(parent, label, action, className, symbol) {
  const n = el(parent, 'button', className, symbol);
  n.setAttribute('aria-label', label);
  n.onclick = action;
  return n;
}

function locate(elem, left, top) {
  elem.style.left = px(left);
  elem.style.top = px(top);
}

// Bind only allowlisted values from the fragment. Keep it independent of trained parameters.
function readSettings() {
  const hash = new URLSearchParams(location.hash.slice(1));
  if (hash.has('shape')) {
    const s = hash.get('shape');
    if (!s) shape = [];
    else if (/^[1-8](,[1-8]){0,5}$/.test(s)) shape = s.split(',').map(Number);
  }
  if (['11','01','10'].includes(hash.get('mask'))) mask = [...hash.get('mask')].map(c => c === '1');
  if (hash.has('seed')) seed = Number(hash.get('seed')) >>> 0;
  if (hash.has('sample') && /^[0-3]$/.test(hash.get('sample'))) sampleIndex = Number(hash.get('sample'));
  for (const id of controls) {
    const field = $('#' + id), v = hash.get(id);
    if (v === null) continue;
    if (field.type === 'checkbox') field.checked = v === '1';
    else if (field.type === 'range' || [...field.options].some(o => o.value === v)) field.value = v;
  }
  const hidden = (hash.get('hide') || '').split(',');
  for (const [id, name] of Object.entries(settings)) {
    const label = el($('#hide-controls'), 'label');
    const toggle = el(label, 'input');
    toggle.type = 'checkbox';
    toggle.value = id;
    label.append(name);
    toggle.checked = !hidden.includes(id);
    const apply = () => $('.ui-' + id).classList.toggle('off', !toggle.checked);
    apply();
    toggle.onchange = () => { apply(); saveSettings(); };
  }
}

function saveSettings() {
  const hash = new URLSearchParams({
    seed, shape:shape.join(','), mask:mask.map(Number).join(''), sample:sampleIndex
  });
  for (const id of controls) {
    const field = $('#' + id);
    hash.set(id, field.type === 'checkbox' ? Number(field.checked) : field.value);
  }
  const hidden = $$('#hide-controls input:not(:checked)').map(e => e.value);
  if (hidden.length) hash.set('hide', hidden.join(','));
  const link = '#' + hash.toString();
  if (location.hash !== link) window.history.replaceState(null, '', link);
  $('#share').href = link;
}

// The 4 dataset buttons show nested, balanced subsets of the same real distribution.
function prepareData() {
  const rng = randomStream(seed);
  const groups = labels.map((_, label) => shuffle(data.filter(r => r[2] === label), rng));
  const limit = Math.min(...groups.map(a => a.length));
  perClass = [Math.min(50, Math.floor(limit / 8)), Math.min(150, Math.floor(limit / 3)),
    Math.floor(limit / 3), limit];
  samples = perClass.map(n => groups.map(group => group.slice(0,n)));
  const list = $('.dataset-list');
  list.replaceChildren();
  perClass.forEach((n, i) => {
    const b = button(list, '每类抽取 ' + n + ' 个 jet', () => { sampleIndex = i; splitData(); });
    const c = el(b, 'canvas');
    c.width = c.height = 76;
    const rows = shuffle(samples[i].flat(), rng);
    plotPoints(c.getContext('2d'), rows, false, getDomain(rows, false), 76, 1.5);
    b.append((3*n).toLocaleString('en-US'));
  });
  splitData();
}

function splitData() {
  const groups = samples[sampleIndex];
  const rng = randomStream(seed + 1);
  const n = Math.round(perClass[sampleIndex] * value('percTrainData') / 100);
  train = shuffle(groups.flatMap(g => g.slice(0,n).map(row => row.slice())), rng);
  test = shuffle(groups.flatMap(g => g.slice(n)), rng);
  const noisy = Math.round(train.length * value('noise') / 100);
  for (let i = 0; i < noisy; i++) train[i][2] = (train[i][2] + 1 + Math.floor(2*rng())) % 3;
  $$('.dataset-list button').forEach((b,i) => b.setAttribute('aria-pressed', i === sampleIndex));
  $('#counts').textContent = '训练 ' + train.length + ' · 测试 ' + test.length;
  $('#data-note').textContent = '本页从第一章的训练集中读取 ' + data.length.toLocaleString('en-US') +
    ' 个 jet，每个事件最多选取一个。当前从每类抽取 ' + perClass[sampleIndex] +
    ' 个，其中 ' + n + ' 个用于训练。标签噪声会把指定比例的训练标签随机换成另外两类之一，测试标签保持不变。当前已更改 ' +
    noisy + ' 个训练标签。这里的损失用于课堂演示，不能和使用全部特征的模型直接比较。';
  reset();
}

function getDomain(rows, all) {
  const xs = rows.map(row => row[0]).sort((a,b) => a-b);
  const ys = rows.map(row => row[1]).sort((a,b) => a-b);
  const i = all ? 0 : Math.floor(ys.length * .01);
  const rounded = v => Math.ceil(v / 5) * 5;
  const step = v => v >= 10 ? 5 : v >= 4 ? 2 : v >= 2 ? 1 : .5;
  const x1 = Math.max(5, rounded(xs[xs.length - i - 1] + .5));
  const high = ys[ys.length - i - 1], low = ys[i];
  const dy = step(high-low);
  const y0 = Math.min(-dy, Math.floor((low - .02) / dy) * dy);
  const y1 = Math.max(dy, Math.ceil((high + .02) / dy) * dy);
  return { x1, y0, y1, dy, dx:x1 <= 10 ? 2 : 5 };
}

function plotPoints(c, rows, isTest, d, length, radius) {
  c.lineWidth = radius / 3;
  c.strokeStyle = isTest ? '#111b' : '#fffe';
  let count = 0;
  for (const [x,y,label] of rows) {
    if (x > d.x1 || y < d.y0 || y > d.y1) { count++; continue; }
    c.beginPath();
    c.arc(x/d.x1 * length, (d.y1-y)/(d.y1-d.y0) * length, radius, 0, 2*Math.PI);
    c.fillStyle = rgb(colors[label]);
    c.fill();
    c.stroke();
  }
  return count;
}

function drawPoints() {
  domain = getDomain(train.concat(test), enabled('full-range'));
  const {x1,y0,y1,dx,dy} = domain;
  const ticks = $('#ticks');
  ticks.replaceChildren();
  for (let x = 0; x <= x1; x += dx) {
    el(ticks, 'span', 'tick xtick', x).style.left = 100*x/x1 + '%';
  }
  for (let y = y0; y <= y1; y += dy) {
    el(ticks, 'span', 'tick ytick', y).style.top = 100*(y1-y)/(y1-y0) + '%';
  }
  const c = $('#points').getContext('2d');
  c.clearRect(0,0,520,520);
  const size = train.length > 750 ? 4 : 5.5;
  let omitted = 0;
  if (!enabled('hide-points')) {
    omitted += plotPoints(c, train, false, domain, 520, size);
    if (enabled('show-test-data')) omitted += plotPoints(c, test, true, domain, 520, size);
  }
  $('#domain-note').textContent = omitted ? '图外另有 ' + omitted + ' 个点，仍计入损失' : '';
}

// Fixed coordinates and one shared color function for the large map and all thumbnails.
function tint(buffer, pos, color, strength) {
  for (let k=0; k<3; k++) buffer[pos+k] = neutral[k] + strength * (color[k] - neutral[k]);
  buffer[pos+3] = 255;
}

function nodeColor(buffer, pos, node, discrete) {
  const z = net.values[node.layer][node.unit];
  if (node.kind === 'prob') {
    tint(buffer, pos, colors[node.unit], z);
  } else {
    tint(buffer, pos, colors[z < 0 ? 1 : 0], discrete ? Number(z !== 0) : clip(Math.abs(z)));
  }
}

function selected() {
  return hovered || pin;
}

function drawMaps(small = true) {
  const d = domain, sel = selected(), size = heat.width, discrete = enabled('discretize');
  heat.style.imageRendering = discrete && sel?.kind !== 'prob' ? 'pixelated' : 'auto';
  $('#map-name').textContent = sel ? sel.name : '三类决策区域';
  for (const node of nodes) node.elem.classList.toggle('active', node === sel);
  $$('.legend button').forEach(b => b.setAttribute('aria-pressed', sel ?
    sel.kind === 'prob' && Number(b.dataset.class) === sel.unit : b.id === 'overview'));
  const prob = sel && sel.kind === 'prob';
  $('#scale-label').textContent = prob ? '类别概率' : '神经元与权重';
  $('.gradient').style.background = prob ?
    'linear-gradient(to right,#e8eaeb,' + rgb(colors[sel.unit]) + ')' : '';
  $$('.scale-ticks span').forEach((n,i) => n.textContent = (prob ? ['0','0.5','1'] : ['−1','0','1'])[i]);
  for (let j = 0; j < size; j++) {
    const y = d.y1 - (j+.5)/size*(d.y1-d.y0);
    for (let i = 0; i < size; i++) {
      const p = net.forward((i+.5)/size*d.x1, y);
      const pos = 4 * (size*j + i);
      if (sel) nodeColor(large.data, pos, sel, discrete);
      else {
        const max = Math.max(p[0], p[1], p[2]);
        const cls = p[0] === max ? 0 : p[1] === max ? 1 : 2;
        tint(large.data, pos, colors[cls], discrete ? .85 : clip(1.5*max-.5));
      }
      // 24x24 representative samples from the same 96x96 evaluation.
      if (small && j%4 === 2 && i%4 === 2) {
        const idx = 4 * ((j>>2)*24 + (i>>2));
        for (const n of nodes) nodeColor(n.image.data, idx, n, discrete);
      }
    }
  }
  ctx.putImageData(large, 0, 0);
  if (small) for (const n of nodes) n.context.putImageData(n.image, 0, 0);
  if (probe) showProbe(probe);
}

function displayBox(box, event) {
  box.hidden = false;
  const left = event.clientX + 15, top = event.clientY + 12;
  const w = box.offsetWidth, h = box.offsetHeight;
  locate(box, Math.max(3, Math.min(innerWidth-w-5,left)),
    top+h >= innerHeight ? Math.max(4,event.clientY-h-12) : top);
}

function tip(event, msg) {
  if (editing) return;
  $('#tooltip').textContent = msg;
  displayBox($('#tooltip'), event);
}

function showProbe(event) {
  const box = heat.getBoundingClientRect();
  const x = clip((event.clientX-box.x)/box.width)*domain.x1;
  const y = domain.y1 - clip((event.clientY-box.y)/box.height)*(domain.y1-domain.y0);
  const p = net.forward(x,y);
  const sel = selected();
  const point = 'X₁ = '+x.toFixed(2)+'   X₂ = '+y.toFixed(3);
  const val = sel ? '\n'+sel.name+' = '+fmt(net.values[sel.layer][sel.unit]) : '';
  tip(event,point+val+'\n'+labels.map((name,i) => name+'  '+(p[i]*100).toFixed(1)+'%').join('   '));
}

function hideTip() {
  probe = null;
  $('#tooltip').hidden = true;
}

function record() {
  const row = [net.loss(test), net.loss(train)];
  history.push(row);
  if (history.length > 5000) history.shift();
  $('#loss-test').textContent = fmt(row[0]);
  $('#loss-train').textContent = fmt(row[1]);
  $('#iter-number').textContent = String(epoch).padStart(6, '0').replace(/(\d+)(\d{3})$/, '$1,$2');
  const min = Math.min(...history.flat()), max = Math.max(...history.flat());
  histCtx.clearRect(0,0,268,106);
  for (const curve of [1,0]) {
    histCtx.beginPath();
    histCtx.strokeStyle = curve ? '#999' : '#111';
    histCtx.lineWidth = 3;
    history.forEach(([testLoss,trainLoss],i) => {
      const v = curve ? trainLoss : testLoss;
      histCtx.lineTo(i / Math.max(1, history.length-1) * 267, 102 - (v-min)/(max-min || 1)*98);
    });
    histCtx.stroke();
  }
}

// Interactive network diagram. All hit targets share the same parameter buffers as SGD.
function parameterTarget(elem, array, index, isBias, display) {
  const name = isBias ? '偏置' : '权重';
  const item = { array, index, isBias, display };
  parameters.push(item);
  elem.onpointermove = e => tip(e, name + ' = ' + fmt(array[index]) + '\n点击修改');
  elem.onpointerleave = hideTip;
  elem.onclick = e => {
    pause();
    hideTip();
    editing = item;
    $('#editor span').textContent = name;
    $('#editor input').value = Number(array[index].toPrecision(6));
    displayBox($('#editor'), e);
    $('#editor input').focus();
    $('#editor input').select();
  };
}

function updateParameters() {
  for (const item of parameters) {
    const v = item.array[item.index], el = item.display, t = clip(Math.abs(v));
    const sign = colors[v < 0 ? 1 : 0];
    const color = rgb(neutral.map((n,k) => Math.round(n+t*(sign[k]-n))));
    if (item.isBias) el.style.background = color;
    else {
      el.setAttribute('stroke', color);
      el.setAttribute('stroke-width', .8 + 4.2 * clip(Math.abs(v) / 2.8));
      el.classList.toggle('reverse', v < 0);
    }
  }
}

function closeEditor() {
  $('#editor').hidden = true;
  editing = null;
}

function drawDiagram() {
  const network = $('#network'), w = $('.model-header').clientWidth;
  const compact = w < 530;
  const minWidth = 160 + shape.length*67;
  const width = Math.max(w, minWidth);
  network.style.width = px(width);
  network.replaceChildren();
  const maxRows = Math.max(...shape,3);
  const height = maxRows*55 + (compact ? 0 : 69);
  network.style.height = px(height);
  const wires = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  wires.setAttribute('width',width);
  wires.setAttribute('height',height);
  wires.classList.add('wires');
  network.appendChild(wires);
  const previous = pin;
  hovered = pin = null;
  nodes = [];
  parameters = [];
  const inputX = compact ? 43 : 66;
  const outputX = width - 50;
  const count = shape.length;
  const dx = (outputX - inputX) / (count + 1);
  const centers = [inputX, ...shape.map((_,l) => Math.round(inputX + (l+1)*dx)), outputX];
  const y = unit => unit*55 + 17;
  const sizes = [2,...shape,3];
  for (let layer = 0; layer < sizes.length; layer++) {
    const cx = centers[layer];
    const isInput = layer === 0, isOutput = layer === sizes.length-1;
    const n = sizes[layer];
    if (!isInput && !isOutput) {
      const group = el(network, 'div', 'size');
      group.style.left = px(cx - 31);
      for (const diff of [1,-1]) {
        const title = '第 ' + layer + ' 层' + (diff === 1 ? '增加' : '减少') + '一个神经元';
        const b = button(group, title, () => { shape[layer-1] += diff; reset(); }, '', diff === 1 ? '+' : '−');
        b.disabled = n+diff < 1 || n+diff > 8;
        b.title = title;
      }
      el(group, 'p', '', n+' 个节点');
    }
    for (let unit = 0; unit < n; unit++) {
      const cy = y(unit);
      const name = isInput ? ['X₁ 标准化','X₂ 标准化'][unit] :
        isOutput ? 'P(' + labels[unit] + ')' : '第 ' + layer + ' 层 · 节点 ' + (unit+1);
      const kind = isInput ? 'input' : isOutput ? 'prob' : 'neuron';
      const elem = button(network, name, () => {
        if (isInput) {
          mask[unit] = !mask[unit];
          if (!mask.some(Boolean)) mask[1-unit] = true;
          reset();
        } else {
          pin = pin === node ? null : node;
          hovered = null;
          drawMaps(false);
        }
      }, 'node '+kind);
      const context = el(elem, 'canvas').getContext('2d');
      context.canvas.width = context.canvas.height = 24;
      const node = {layer,unit,kind,name,elem,context,image:context.createImageData(24,24)};
      if (previous && previous.layer === layer && previous.unit === unit) pin = node;
      nodes.push(node);
      locate(elem,cx-17,cy-17);
      elem.onpointerenter = e => {
        if (e.pointerType === 'touch') return;
        hovered = node;
        drawMaps(false);
      };
      elem.onpointerleave = () => { if (hovered) { hovered = null; drawMaps(false); } };
      if (isInput) {
        el(elem,'span','',unit ? 'X₂' : 'X₁');
        elem.setAttribute('aria-pressed',mask[unit]);
        elem.classList.toggle('inactive',!mask[unit]);
        continue;
      }
      if (isOutput) el(elem,'span','',labels[unit]);
      const block = net.blocks[layer-1];
      const bias = button(network, name+' 的偏置', null, 'bias');
      locate(bias,cx-27,cy+12);
      parameterTarget(bias,block.b,unit,true,bias);
      for (let i=0;i<sizes[layer-1];i++) {
        if (layer === 1 && !mask[i]) continue;
        const sx = centers[layer-1]+17, sy = y(i), ex = cx-17;
        const ey = cy+16*((i+.5)/sizes[layer-1]-.5);
        const middle = (sx+ex)/2;
        const path = 'M '+sx+' '+sy+' C '+middle+' '+sy+' '+middle+' '+ey+' '+ex+' '+ey;
        const pathElem = name => {
          const pathEl = document.createElementNS(wires.namespaceURI, 'path');
          pathEl.setAttribute('d',path);
          pathEl.setAttribute('class',name);
          wires.appendChild(pathEl);
          return pathEl;
        };
        const hit = pathElem('hit');
        parameterTarget(hit,block.w,unit*sizes[layer-1]+i,false,pathElem('wire'));
      }
    }
  }
  if (!compact && count) {
    const callout = (x, top, msg) => {
      const note = el(network, 'div','callout');
      note.innerHTML = '<svg viewBox="0 0 25 30"><path d="M15 29 Q3 16 14 2 M9 5 L14 2 L15 7" fill="none" stroke="#999"/></svg>';
      note.append(msg);
      locate(note, x, top);
    };
    callout(centers[1]-2,y(maxRows-1)+48,'悬停放大单个神经元的输出');
    callout(centers.at(-2)+dx/2-10,y(maxRows-1)+48,'线越粗，权重的绝对值越大');
  }
  $('#num-layers').textContent = count;
  $('#add-layers').disabled = count >= 6;
  $('#remove-layers').disabled = !count;
  updateParameters();
  drawMaps();
}

function pause() {
  cancelAnimationFrame(frame);
  frame = null;
  $('#network').classList.remove('running');
  const play = $('#play-pause-button');
  play.classList.remove('playing');
  play.title = '开始训练';
  play.setAttribute('aria-label',play.title);
}

function reset() {
  pause();
  closeEditor();
  hideTip();
  pin = hovered = null;
  epoch = 0;
  history = [];
  net = new Network(train, shape, mask, value('activations'), seed+2);
  drawPoints();
  drawDiagram();
  record();
  saveSettings();
}

function step() {
  net.trainEpoch(+value('batchSize'), +value('learningRate'), value('regularizations'), +value('regularRate'));
  epoch++;
  record();
  updateParameters();
  drawMaps();
}

function toggle() {
  if (frame !== null) { pause(); return; }
  const play = $('#play-pause-button');
  play.classList.add('playing');
  play.title = '暂停训练';
  play.setAttribute('aria-label',play.title);
  $('#network').classList.add('running');
  let last = -Infinity;
  const loop = now => {
    if (now-last >= 45) {
      step();
      last = now;
    }
    frame = requestAnimationFrame(loop);
  };
  frame = requestAnimationFrame(loop);
}

function bindControls() {
  $('#reset-button').onclick = reset;
  $('#play-pause-button').onclick = toggle;
  $('#next-step-button').onclick = () => { pause(); step(); };
  $('#add-layers').onclick = () => { shape.push(2); reset(); };
  $('#remove-layers').onclick = () => { shape.pop(); reset(); };
  $('#data-regen-button').onclick = () => { seed = (seed+104729)>>>0; prepareData(); };
  for (const field of $$('.data input[type=range]')) {
    field.oninput = () => {
      field.previousElementSibling.value = field.value;
      field.style.setProperty('--pos', (field.value-field.min)/(field.max-field.min)*100 + '%');
    };
    field.oninput();
    field.onchange = () => {
      field.oninput();
      if (field.id !== 'batchSize') splitData();
      else saveSettings();
    };
  }
  for (const field of $$('#top-controls select')) {
    field.onchange = () => {
      if (field.id === 'activations') reset();
      else {
        if (field.id === 'regularizations' && field.value !== 'none' && +value('regularRate') === 0)
          $('#regularRate').value = '0.001';
        saveSettings();
      }
    };
  }
  for (const field of $$('.visibility input')) {
    field.onchange = () => { drawPoints(); drawMaps(); saveSettings(); };
  }
  $('#overview').onclick = () => { pin = hovered = null; drawMaps(false); };
  for (const b of $$('[data-class]')) {
    b.onclick = () => {
      pin = nodes.find(n => n.kind === 'prob' && n.unit === Number(b.dataset.class));
      drawMaps(false);
    };
  }
  $('#heatmap').onpointermove = e => { probe = e; showProbe(e); };
  $('#heatmap').onpointerleave = hideTip;
  $('#linechart').onpointermove = e => {
    const box = e.target.getBoundingClientRect();
    const i = Math.round(clip((e.clientX-box.left)/box.width) * (history.length-1));
    tip(e,'轮次 '+(epoch-history.length+1+i)+'\n测试损失 '+fmt(history[i][0])+'\n训练损失 '+fmt(history[i][1]));
  };
  $('#linechart').onpointerleave = hideTip;
  $('#editor').onsubmit = e => {
    e.preventDefault();
    if (!editing) return;
    editing.array[editing.index] = $('#editor input').valueAsNumber;
    closeEditor();
    history.pop();
    record();
    updateParameters();
    drawMaps();
  };
  $('#cancel').onclick = closeEditor;
  document.addEventListener('pointerdown', e => {
    if (!$('#editor').contains(e.target)) closeEditor();
  });
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape') {
      closeEditor();
      pin = hovered = null;
      drawMaps(false);
    }
  });
  let width = $('.model').clientWidth;
  new ResizeObserver(() => {
    if (width === $('.model').clientWidth) return;
    width = $('.model').clientWidth;
    hideTip();
    closeEditor();
    drawDiagram();
  }).observe($('.model'));
}

async function start() {
  const res = await fetch('./jets.json');
  if (!res.ok) throw Error('无法读取 jets.json，HTTP '+res.status);
  data = await res.json();
  if (!Array.isArray(data) || !data.every(r => Array.isArray(r) && r.length === 3 &&
      Number.isInteger(r[0]) && r[0] >= 1 && r[0] <= 40 && Number.isFinite(r[1]) && [0,1,2].includes(r[2])) ||
      labels.some((_,i) => data.filter(r => r[2] === i).length < 80)) {
    throw Error('jets.json 的特征格式或样本数量不符合要求');
  }
  $('#lab').hidden = false;
  readSettings();
  bindControls();
  prepareData();
  $('#loading').hidden = true;
}

start().catch(err => {
  $('#lab').hidden = true;
  $('#loading').textContent = '启动失败，请通过网站访问并刷新重试。'+err.message;
  console.error(err);
});
