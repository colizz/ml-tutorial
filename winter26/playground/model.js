// A small dense network for inspecting each unit in the browser.
// Weights for one destination neuron are contiguous: w[output * nIn + input].
export function randomStream(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

export function shuffle(a, rng) {
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

const activation = {
  relu: [x => Math.max(0, x), y => Number(y > 0)],
  tanh: [Math.tanh, y => 1 - y * y],
  sigmoid: [x => 1 / (1 + Math.exp(-x)), y => y * (1 - y)],
  linear: [x => x, () => 1],
};

function meanSd(data, i) {
  const mean = data.reduce((s, row) => s + row[i], 0) / data.length;
  const variance = data.reduce((s, row) => s + (row[i] - mean) ** 2, 0) / data.length;
  return [mean, Math.sqrt(variance) || 1];
}

export class Network {
  constructor(train, hiddenSizes, mask, name, seed) {
    this.rng = randomStream(seed);
    this.mask = mask;
    [this.f, this.derivative] = activation[name];
    [this.mx, this.sx] = meanSd(train, 0);
    [this.my, this.sy] = meanSd(train, 1);

    const sizes = [2, ...hiddenSizes, 3];
    this.logProb = new Float64Array(3);
    this.values = sizes.map(n => new Float64Array(n));
    this.blocks = sizes.slice(1).map((nOut, l) => {
      const nIn = sizes[l];
      const scale = Math.sqrt(6 / (nIn + nOut));
      const w = Float64Array.from({ length: nOut * nIn }, () => (2 * this.rng() - 1) * scale);
      return { w, b: new Float64Array(nOut), dw: new Float64Array(w.length),
        db: new Float64Array(nOut), delta: new Float64Array(nOut) };
    });
    this.order = train.slice();
  }

  // Reuse buffers for the many evaluations needed by the live heatmaps.
  forward(x, y) {
    this.values[0][0] = (x - this.mx) / this.sx;
    this.values[0][1] = (y - this.my) / this.sy;
    const last = this.blocks.length;
    for (let l = 0; l < last; l++) {
      const a = this.values[l], out = this.values[l + 1], block = this.blocks[l];
      for (let j = 0; j < out.length; j++) {
        let z = block.b[j];
        for (let i = 0; i < a.length; i++) {
          if (l || this.mask[i]) z += block.w[j * a.length + i] * a[i];
        }
        out[j] = l + 1 === last ? z : this.f(z);
      }
    }
    const p = this.values[last];
    const top = Math.max(p[0], p[1], p[2]);
    let sum = 0;
    for (let i = 0; i < 3; i++) {
      this.logProb[i] = p[i] - top;
      sum += (p[i] = Math.exp(this.logProb[i]));
    }
    const logSum = Math.log(sum);
    for (let i = 0; i < 3; i++) {
      this.logProb[i] -= logSum;
      p[i] /= sum;
    }
    return p;
  }

  accumulate(label) {
    const blocks = this.blocks;
    for (let l = blocks.length - 1; l >= 0; l--) {
      const a = this.values[l], out = this.values[l + 1], block = blocks[l];
      for (let j = 0; j < out.length; j++) {
        let dz = 0;
        if (l === blocks.length - 1) {
          // Softmax followed by categorical cross-entropy.
          dz = out[j] - Number(j === label);
        } else {
          const next = blocks[l + 1];
          for (let k = 0; k < next.delta.length; k++) {
            dz += next.delta[k] * next.w[k * out.length + j];
          }
          dz *= this.derivative(out[j]);
        }
        block.delta[j] = dz;
        block.db[j] += dz;
        for (let i = 0; i < a.length; i++) {
          if (l || this.mask[i]) block.dw[j * a.length + i] += dz * a[i];
        }
      }
    }
  }

  update(n, lr, reg, lambda) {
    let norm2 = 0;
    for (const b of this.blocks) {
      for (let i = 0; i < b.w.length; i++) {
        const dReg = reg === 'L1' ? Math.sign(b.w[i]) : reg === 'L2' ? b.w[i] : 0;
        b.dw[i] = b.dw[i] / n + lambda * dReg;
        norm2 += b.dw[i] ** 2;
      }
      for (let i = 0; i < b.b.length; i++) norm2 += (b.db[i] /= n) ** 2;
    }
    const step = lr * Math.min(1, 5 / Math.sqrt(norm2 || 1));
    for (const b of this.blocks) {
      for (let i = 0; i < b.w.length; i++) {
        b.w[i] = Math.max(-20, Math.min(20, b.w[i] - step * b.dw[i]));
      }
      for (let i = 0; i < b.b.length; i++) {
        b.b[i] = Math.max(-20, Math.min(20, b.b[i] - step * b.db[i]));
      }
      b.dw.fill(0);
      b.db.fill(0);
    }
  }

  trainEpoch(batch, lr, reg, lambda) {
    const data = shuffle(this.order, this.rng);
    let n = 0;
    for (const [x, y, label] of data) {
      this.forward(x, y);
      this.accumulate(label);
      if (++n === batch) {
        this.update(n, lr, reg, lambda);
        n = 0;
      }
    }
    if (n) this.update(n, lr, reg, lambda);
  }

  loss(data) {
    let total = 0;
    for (const [x, y, label] of data) {
      this.forward(x, y);
      total -= this.logProb[label];
    }
    return total / data.length;
  }
}
