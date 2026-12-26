/* 同传工作台 · 浏览器直采 AudioWorklet（★2026-12-21，方案_分频监听与原声压减）
 *
 * 页内视频音频分两路：本节点是 ASR 直采支路——挂在 MediaElementSource 之后、
 * 压减 GainNode 之前，全音量、恒不受「同传原声压减」影响（压减窗口内原声仍进
 * 字幕，用户可对照校验 ASR/翻译）。单声道混down后按 ~100ms 批量 postMessage
 * 给主线程，主线程经 /ws/capture_in 二进制帧（Float32LE）送服务端
 * LoopbackCapture.feed_external()，scan/concat 管线原样复用。
 *
 * 无构建步骤：index.html 经 audioWorklet.addModule("/static/tap-processor.js") 引用。
 */
class AsrTapProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    // sampleRate 是 worklet 全局（AudioContext 采样率，常见 48000）
    this._need = Math.max(1, Math.floor(sampleRate / 10)); // ~100ms 一批
    this._acc = [];
    this._accLen = 0;
  }

  process(inputs) {
    const inp = inputs[0];
    if (!inp || inp.length === 0 || !inp[0] || inp[0].length === 0) return true;
    const ch0 = inp[0];
    const n = ch0.length;
    // 混down单声道；输入缓冲会被音频线程复用，必须拷贝
    const mix = new Float32Array(n);
    if (inp.length > 1 && inp[1]) {
      const ch1 = inp[1];
      for (let i = 0; i < n; i++) mix[i] = (ch0[i] + ch1[i]) * 0.5;
    } else {
      mix.set(ch0);
    }
    this._acc.push(mix);
    this._accLen += n;
    if (this._accLen >= this._need) {
      const out = new Float32Array(this._accLen);
      let off = 0;
      for (const a of this._acc) { out.set(a, off); off += a.length; }
      this._acc = [];
      this._accLen = 0;
      this.port.postMessage(out, [out.buffer]); // transfer，主线程直接发 WS
    }
    return true;
  }
}

registerProcessor("asr-tap", AsrTapProcessor);
