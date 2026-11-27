/**
 * Omi 10.0 Pure-JS Real Neural Mind Engine (RecurrentOmiCore + 3-member JEPA Ensemble + Exact Counterfactual Causal Influence D_KL).
 * Numerically identical (< 1e-3) to PyTorch agents/core.py & agents/export_js.py — ZERO heuristics.
 */
(function (root) {
  'use strict';

  function decodeQ16(entry) {
    let bin;
    if (typeof atob === 'function') {
      bin = atob(entry.b);
    } else {
      bin = Buffer.from(entry.b, 'base64').toString('binary');
    }
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const n = bytes.byteLength >> 1;
    const data = new Float32Array(n);
    const k = entry.k;
    for (let i = 0; i < n; i++) data[i] = dv.getInt16(i * 2, true) * k;
    return { data, shape: entry.s };
  }

  function unpackWeights(bundle) {
    const core = {};
    for (const [k, v] of Object.entries(bundle.core)) core[k] = decodeQ16(v);
    const pred = {};
    for (const [k, v] of Object.entries(bundle.pred)) pred[k] = decodeQ16(v);
    return {
      arch: bundle.arch,
      label: bundle.label || 'Omi (trained)',
      metadata: bundle.metadata || {},
      core,
      pred,
    };
  }

  // Deterministic Mulberry32 PRNG for reproducible from-0 random neural initialization
  function mulberry32(seed) {
    let a = (seed >>> 0) || 1;
    return function () {
      a |= 0;
      a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function randnWith(rng) {
    let u = 0, v = 0;
    while (u < 1e-7) u = rng();
    while (v < 1e-7) v = rng();
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
  }

  function makeLinearInit(outDim, inDim, gain, biasInit, rng) {
    const std = gain / Math.sqrt(inDim);
    const w = new Float32Array(outDim * inDim);
    for (let i = 0; i < w.length; i++) w[i] = randnWith(rng) * std;
    const b = new Float32Array(outDim);
    if (Array.isArray(biasInit)) {
      for (let i = 0; i < outDim; i++) b[i] = biasInit[i] || 0;
    } else if (typeof biasInit === 'number') {
      b.fill(biasInit);
    }
    return { w: { data: w, shape: [outDim, inDim] }, b: { data: b, shape: [outDim] } };
  }

  function createRandomWeights(seed = 101) {
    const rng = mulberry32(seed);
    const H = 64, obsDim = 32, msgDim = 4, toneDim = 2, ens = 3;
    const core = {};
    const g0 = makeLinearInit(H >> 1, H + 3, Math.SQRT2, 0, rng);
    const g2 = makeLinearInit(2, H >> 1, 0.2, 0, rng);
    core['gate_net.0.weight'] = g0.w; core['gate_net.0.bias'] = g0.b;
    core['gate_net.2.weight'] = g2.w; core['gate_net.2.bias'] = g2.b;

    const ip = makeLinearInit(H, obsDim + msgDim + 3, Math.SQRT2, 0, rng);
    core['input_proj.0.weight'] = ip.w; core['input_proj.0.bias'] = ip.b;

    const gih = makeLinearInit(3 * H, H, 1.0, 0, rng);
    const ghh = makeLinearInit(3 * H, H, 1.0, 0, rng);
    core['gru.weight_ih'] = gih.w; core['gru.bias_ih'] = gih.b;
    core['gru.weight_hh'] = ghh.w; core['gru.bias_hh'] = ghh.b;

    const lnw = new Float32Array(H); lnw.fill(1.0);
    const lnb = new Float32Array(H);
    core['h_norm.weight'] = { data: lnw, shape: [H] };
    core['h_norm.bias'] = { data: lnb, shape: [H] };

    const fh = makeLinearInit(2, H, 0.1, 0, rng);
    core['force_head.weight'] = fh.w; core['force_head.bias'] = fh.b;
    core['force_log_std'] = { data: new Float32Array([-0.60, -0.60]), shape: [2] };

    const sh = makeLinearInit(2, H, 0.05, [1.60, 0.0], rng);
    core['shape_head.weight'] = sh.w; core['shape_head.bias'] = sh.b;

    const eh = makeLinearInit(2, H, 0.05, [1.05, 0.0], rng);
    core['emit_head.weight'] = eh.w; core['emit_head.bias'] = eh.b;

    const th = makeLinearInit(toneDim, H, 0.12, 0, rng);
    core['tone_head.weight'] = th.w; core['tone_head.bias'] = th.b;
    core['tone_log_std'] = { data: new Float32Array([-0.50, -0.50]), shape: [2] };

    const vh = makeLinearInit(1, H, 1.0, 0, rng);
    core['value_head.weight'] = vh.w; core['value_head.bias'] = vh.b;

    const pred = {};
    const pIn = H + 2 + 1 + 1 + toneDim;
    for (let m = 0; m < ens; m++) {
      const l0 = makeLinearInit(H, pIn, Math.SQRT2, 0, rng);
      const l2 = makeLinearInit(H, H, 0.25, 0, rng);
      pred[`members.${m}.0.weight`] = l0.w; pred[`members.${m}.0.bias`] = l0.b;
      pred[`members.${m}.2.weight`] = l2.w; pred[`members.${m}.2.bias`] = l2.b;
    }
    return {
      arch: { obs_dim: obsDim, msg_dim: msgDim, tone_dim: toneDim, hidden_dim: H, ensemble_size: ens },
      label: 'Omi (from-0)',
      metadata: { mode: 'from-0' },
      core,
      pred,
    };
  }

  function linear(x, wTensor, bTensor) {
    const outDim = wTensor.shape[0];
    const inDim = wTensor.shape[1];
    const W = wTensor.data;
    const b = bTensor.data;
    const y = new Float32Array(outDim);
    for (let o = 0; o < outDim; o++) {
      let s = b[o];
      const off = o * inDim;
      for (let i = 0; i < inDim; i++) s += W[off + i] * x[i];
      y[o] = s;
    }
    return y;
  }

  function tanhInPlace(arr) {
    for (let i = 0; i < arr.length; i++) arr[i] = Math.tanh(arr[i]);
    return arr;
  }

  function softplus(x) {
    return x > 20 ? x : Math.log1p(Math.exp(x));
  }

  function sigmoid(x) {
    return 1.0 / (1.0 + Math.exp(-x));
  }

  function softmax2(l0, l1) {
    const m = l0 > l1 ? l0 : l1;
    const e0 = Math.exp(l0 - m);
    const e1 = Math.exp(l1 - m);
    const s = e0 + e1;
    return [e0 / s, e1 / s];
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function gruCell(x, h, W_ih, W_hh, b_ih, b_hh) {
    const H = h.length;
    const gi = linear(x, W_ih, b_ih);
    const gh = linear(h, W_hh, b_hh);
    const hNew = new Float32Array(H);
    for (let i = 0; i < H; i++) {
      const r = sigmoid(gi[i] + gh[i]);
      const z = sigmoid(gi[H + i] + gh[H + i]);
      const n = Math.tanh(gi[2 * H + i] + r * gh[2 * H + i]);
      hNew[i] = (1.0 - z) * n + z * h[i];
    }
    return hNew;
  }

  function layerNorm(x, wTensor, bTensor) {
    const H = x.length;
    let mean = 0.0;
    for (let i = 0; i < H; i++) mean += x[i];
    mean /= H;
    let v = 0.0;
    for (let i = 0; i < H; i++) {
      const d = x[i] - mean;
      v += d * d;
    }
    const invStd = 1.0 / Math.sqrt(v / H + 1e-5);
    const W = wTensor.data;
    const b = bTensor.data;
    const out = new Float32Array(H);
    for (let i = 0; i < H; i++) out[i] = (x[i] - mean) * invStd * W[i] + b[i];
    return out;
  }

  // Exact Marsaglia-Tsang Gamma sampler for Beta(alpha, beta)
  function sampleGamma(shape, rng) {
    if (shape < 1) {
      return sampleGamma(shape + 1, rng) * Math.pow(Math.max(1e-7, rng()), 1 / shape);
    }
    const d = shape - 1 / 3;
    const c = 1 / Math.sqrt(9 * d);
    for (;;) {
      let x, v;
      do {
        x = randnWith(rng);
        v = 1 + c * x;
      } while (v <= 0);
      v = v * v * v;
      const u = Math.max(1e-7, rng());
      if (u < 1 - 0.0331 * x * x * x * x) return d * v;
      if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
    }
  }

  function sampleBeta(a, b, rng) {
    const x = sampleGamma(a, rng);
    const y = sampleGamma(b, rng);
    return clamp(x / Math.max(1e-9, x + y), 1e-4, 1 - 1e-4);
  }

  function encodeLatent(weights, obs, msg, hPrev, energyNorm, stillNorm) {
    const c = weights.core;
    const H = weights.arch.hidden_dim;
    const msgNorm = Math.hypot(msg[0], msg[1], msg[2], msg[3]);
    const pingPresent = msgNorm > 1e-4 ? 1.0 : 0.0;

    const gateIn = new Float32Array(H + 3);
    gateIn.set(hPrev, 0);
    gateIn[H] = energyNorm;
    gateIn[H + 1] = stillNorm;
    gateIn[H + 2] = pingPresent;
    const gHid = tanhInPlace(linear(gateIn, c['gate_net.0.weight'], c['gate_net.0.bias']));
    const gRaw = linear(gHid, c['gate_net.2.weight'], c['gate_net.2.bias']);
    const alpha = 1.2 + softplus(gRaw[0]);
    const beta = 1.2 + softplus(gRaw[1]);
    const gMean = alpha / (alpha + beta);

    const coreInVec = new Float32Array(39);
    for (let i = 0; i < 32; i++) coreInVec[i] = obs[i];
    for (let i = 0; i < 4; i++) coreInVec[32 + i] = msg[i] * gMean;
    coreInVec[36] = energyNorm;
    coreInVec[37] = stillNorm;
    coreInVec[38] = pingPresent;

    const proj = tanhInPlace(linear(coreInVec, c['input_proj.0.weight'], c['input_proj.0.bias']));
    const hRaw = gruCell(
      proj, hPrev,
      c['gru.weight_ih'], c['gru.weight_hh'],
      c['gru.bias_ih'], c['gru.bias_hh']
    );
    const hNext = layerNorm(hRaw, c['h_norm.weight'], c['h_norm.bias']);
    return { hNext, alpha, beta, gMean, pingPresent };
  }

  function predictJepa(weights, h, force, shaped, emitted, tone) {
    const p = weights.pred;
    const H = weights.arch.hidden_dim;
    const E = weights.arch.ensemble_size || 3;
    const x = new Float32Array(H + 6);
    x.set(h, 0);
    x[H] = force[0];
    x[H + 1] = force[1];
    x[H + 2] = shaped ? 1.0 : 0.0;
    x[H + 3] = emitted ? 1.0 : 0.0;
    x[H + 4] = tone[0];
    x[H + 5] = tone[1];

    const preds = [];
    for (let m = 0; m < E; m++) {
      const hid = tanhInPlace(linear(x, p[`members.${m}.0.weight`], p[`members.${m}.0.bias`]));
      preds.push(linear(hid, p[`members.${m}.2.weight`], p[`members.${m}.2.bias`]));
    }
    const meanPred = new Float32Array(H);
    for (let i = 0; i < H; i++) {
      let s = 0;
      for (let m = 0; m < E; m++) s += preds[m][i];
      meanPred[i] = s / E;
    }
    let varSum = 0;
    for (let i = 0; i < H; i++) {
      const mu = meanPred[i];
      let vs = 0;
      for (let m = 0; m < E; m++) {
        const d = preds[m][i] - mu;
        vs += d * d;
      }
      varSum += vs / E;
    }
    return { meanPred, epistemic: varSum / H };
  }

  function computeCausalInfluence(weights, obs, msg, hPrev, energyNorm, stillNorm) {
    const c = weights.core;
    const msgNorm = Math.hypot(msg[0], msg[1], msg[2], msg[3]);
    const encH = encodeLatent(weights, obs, msg, hPrev, energyNorm, stillNorm);
    if (msgNorm <= 1e-4) {
      return { total_kl: 0, move_kl: 0, shape_kl: 0, emit_kl: 0, hHeard: encH.hNext, hSilent: encH.hNext };
    }
    const zeroMsg = new Float32Array(4);
    const encS = encodeLatent(weights, obs, zeroMsg, hPrev, energyNorm, stillNorm);

    const fhH = tanhInPlace(linear(encH.hNext, c['force_head.weight'], c['force_head.bias']));
    const fhS = tanhInPlace(linear(encS.hNext, c['force_head.weight'], c['force_head.bias']));
    const fls = c['force_log_std'].data;
    const s0 = Math.exp(clamp(fls[0], -2.2, -0.05));
    const s1 = Math.exp(clamp(fls[1], -2.2, -0.05));
    const moveKl = 0.5 * (Math.pow((fhH[0] - fhS[0]) / s0, 2) + Math.pow((fhH[1] - fhS[1]) / s1, 2));

    const shLogH = linear(encH.hNext, c['shape_head.weight'], c['shape_head.bias']);
    const shLogS = linear(encS.hNext, c['shape_head.weight'], c['shape_head.bias']);
    const shPH = softmax2(shLogH[0], shLogH[1]);
    const shPS = softmax2(shLogS[0], shLogS[1]);
    const shapeKl =
      clamp(shPH[0], 1e-6, 1) * (Math.log(clamp(shPH[0], 1e-6, 1)) - Math.log(clamp(shPS[0], 1e-6, 1))) +
      clamp(shPH[1], 1e-6, 1) * (Math.log(clamp(shPH[1], 1e-6, 1)) - Math.log(clamp(shPS[1], 1e-6, 1)));

    const emLogH = linear(encH.hNext, c['emit_head.weight'], c['emit_head.bias']);
    const emLogS = linear(encS.hNext, c['emit_head.weight'], c['emit_head.bias']);
    const emPH = softmax2(emLogH[0], emLogH[1]);
    const emPS = softmax2(emLogS[0], emLogS[1]);
    const emitKl =
      clamp(emPH[0], 1e-6, 1) * (Math.log(clamp(emPH[0], 1e-6, 1)) - Math.log(clamp(emPS[0], 1e-6, 1))) +
      clamp(emPH[1], 1e-6, 1) * (Math.log(clamp(emPH[1], 1e-6, 1)) - Math.log(clamp(emPS[1], 1e-6, 1)));

    return {
      total_kl: Math.max(0, moveKl + shapeKl + emitKl),
      move_kl: Math.max(0, moveKl),
      shape_kl: Math.max(0, shapeKl),
      emit_kl: Math.max(0, emitKl),
      hHeard: encH.hNext,
      hSilent: encS.hNext,
    };
  }

  class OmiNeuralMind {
    constructor(weights, rng) {
      this.weights = weights;
      this.rng = rng || Math.random;
      this.H = weights.arch.hidden_dim || 64;
      this.h = new Float32Array(this.H);
      this.prevMeanPred = null;
      this.lastSurprise = 0.0;
      this.lastCausalKl = 0.0;
      this.lastJepaDrop = 0.0;
      this.lastDecision = null;
      this.ticks = 0;
    }

    resetEpisode(carryMemory = false, decay = 0.85) {
      if (carryMemory) {
        for (let i = 0; i < this.H; i++) this.h[i] *= decay;
      } else {
        this.h.fill(0);
      }
      this.prevMeanPred = null;
    }

    step(obs, msg, energyNorm, silentTicks, deterministic = false) {
      const c = this.weights.core;
      const eNorm = clamp(energyNorm, 0, 1);
      const stillNorm = Math.min(1.0, (silentTicks || 0) / 10.0);
      const msgVec = msg || [0, 0, 0, 0];
      const msgNorm = Math.hypot(msgVec[0], msgVec[1], msgVec[2], msgVec[3]);
      const pingPresent = msgNorm > 1e-4 ? 1.0 : 0.0;
      const hIn = new Float32Array(this.h);

      // 1. Update JEPA latent surprise from previous tick's predicted sg(h_t)
      const targetEnc = encodeLatent(this.weights, obs, msgVec, hIn, eNorm, stillNorm);
      if (this.prevMeanPred) {
        let mse = 0;
        for (let i = 0; i < this.H; i++) {
          const d = this.prevMeanPred[i] - targetEnc.hNext[i];
          mse += d * d;
        }
        this.lastSurprise = mse / this.H;
      }

      // 2. Peer Trust Gate g_peer ~ Beta(alpha, beta)
      const gVal = deterministic ? targetEnc.gMean : sampleBeta(targetEnc.alpha, targetEnc.beta, this.rng);
      const coreInVec = new Float32Array(39);
      for (let i = 0; i < 32; i++) coreInVec[i] = obs[i];
      for (let i = 0; i < 4; i++) coreInVec[32 + i] = msgVec[i] * gVal;
      coreInVec[36] = eNorm;
      coreInVec[37] = stillNorm;
      coreInVec[38] = pingPresent;

      const proj = tanhInPlace(linear(coreInVec, c['input_proj.0.weight'], c['input_proj.0.bias']));
      const hRaw = gruCell(
        proj, hIn,
        c['gru.weight_ih'], c['gru.weight_hh'],
        c['gru.bias_ih'], c['gru.bias_hh']
      );
      const hNext = layerNorm(hRaw, c['h_norm.weight'], c['h_norm.bias']);
      this.h = hNext;
      this.ticks++;

      // 3. Action Heads: Move, Shape, Emit, Tone, Value
      const fMean = tanhInPlace(linear(hNext, c['force_head.weight'], c['force_head.bias']));
      const fls = c['force_log_std'].data;
      const fStd0 = Math.exp(clamp(fls[0], -2.2, -0.05));
      const fStd1 = Math.exp(clamp(fls[1], -2.2, -0.05));
      const fAct = deterministic
        ? [fMean[0], fMean[1]]
        : [
            clamp(fMean[0] + randnWith(this.rng) * fStd0, -1, 1),
            clamp(fMean[1] + randnWith(this.rng) * fStd1, -1, 1),
          ];

      const canShape = eNorm > 0.07;
      const sLog = linear(hNext, c['shape_head.weight'], c['shape_head.bias']);
      const sProbs = canShape ? softmax2(sLog[0], sLog[1]) : [1.0, 0.0];
      const shapeIdx = deterministic
        ? (sProbs[1] > sProbs[0] ? 1 : 0)
        : (this.rng() < sProbs[1] ? 1 : 0);
      const shaped = shapeIdx === 1 && canShape;

      const canEmit = eNorm > 0.03;
      const eLog = linear(hNext, c['emit_head.weight'], c['emit_head.bias']);
      const eProbs = canEmit ? softmax2(eLog[0], eLog[1]) : [1.0, 0.0];
      const emitIdx = deterministic
        ? (eProbs[1] > eProbs[0] ? 1 : 0)
        : (this.rng() < eProbs[1] ? 1 : 0);
      const emitted = emitIdx === 1 && canEmit;

      const tMean = tanhInPlace(linear(hNext, c['tone_head.weight'], c['tone_head.bias']));
      const tls = c['tone_log_std'].data;
      const tStd0 = Math.exp(clamp(tls[0], -2.0, -0.05));
      const tStd1 = Math.exp(clamp(tls[1], -2.0, -0.05));
      const tone = deterministic
        ? [tMean[0], tMean[1]]
        : [
            clamp(tMean[0] + randnWith(this.rng) * tStd0, -1, 1),
            clamp(tMean[1] + randnWith(this.rng) * tStd1, -1, 1),
          ];

      const value = linear(hNext, c['value_head.weight'], c['value_head.bias'])[0];

      // 4. Exact Counterfactual Causal Influence D_KL + JEPA uncertainty shift
      const ci = computeCausalInfluence(this.weights, obs, msgVec, hIn, eNorm, stillNorm);
      let jepaDrop = 0.0;
      const jepaNow = predictJepa(this.weights, hNext, fAct, shaped, emitted, tone);
      this.prevMeanPred = jepaNow.meanPred;
      if (pingPresent > 0.5) {
        const epH = predictJepa(this.weights, ci.hHeard, fAct, shaped, emitted, tone).epistemic;
        const epS = predictJepa(this.weights, ci.hSilent, fAct, shaped, emitted, tone).epistemic;
        jepaDrop = epS - epH;
      }
      this.lastCausalKl = ci.total_kl;
      this.lastJepaDrop = jepaDrop;

      const decision = {
        force_action: fAct,
        shaped,
        emitted,
        tone,
        gate_val: gVal,
        gate_mean: targetEnc.gMean,
        value,
        causal_kl: ci.total_kl,
        jepa_drop: jepaDrop,
        jepa_surprise: this.lastSurprise,
        jepa_epistemic: jepaNow.epistemic,
        h_next: Array.from(hNext),
        probabilities: {
          move: { mean: [Number(fMean[0].toFixed(3)), Number(fMean[1].toFixed(3))] },
          shape: { idle_prob: Number(sProbs[0].toFixed(4)), shape_prob: Number(sProbs[1].toFixed(4)), shaped },
          ping: { still_prob: Number(eProbs[0].toFixed(4)), emit_prob: Number(eProbs[1].toFixed(4)), emitted, tone },
          gate_peer: Number(targetEnc.gMean.toFixed(4)),
          causal_kl: Number(ci.total_kl.toFixed(4)),
          jepa_drop: Number(jepaDrop.toFixed(4)),
          value: Number(value.toFixed(4)),
        },
      };
      this.lastDecision = decision;
      return decision;
    }
  }

  const api = { unpackWeights, createRandomWeights, OmiNeuralMind, encodeLatent, predictJepa, computeCausalInfluence };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.OmiNeural = api;
})(typeof globalThis !== 'undefined' ? globalThis : window);
