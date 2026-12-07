/* AudioWorklet processors for the voice path (spec 12.1).
 *
 *  pcm-capture   mic -> 16 kHz mono PCM16 chunks, plus an end-of-speech event
 *                (energy-based, a client-side estimate used only for latency timing)
 *  pcm-playback  24 kHz PCM16 from the server -> output at the device rate;
 *                a 'flush' message drops everything queued at once (barge-in)
 */

const VOICE_RMS = 0.02;      // START VALUE: tune on the plant floor with real noise
const SILENCE_SECONDS = 0.6; // silence that counts as the end of an utterance
const MIN_SPEECH_SECONDS = 0.3;

class PcmCapture extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const target = (options.processorOptions && options.processorOptions.targetRate) || 16000;
    this.ratio = sampleRate / target; // `sampleRate` is provided by the AudioWorklet global scope
    this.pos = 0;
    this.speaking = false;
    this.speechStart = 0;
    this.lastVoice = 0;
  }

  process(inputs) {
    const input = inputs[0] && inputs[0][0];
    if (!input || input.length === 0) return true;

    let sum = 0;
    for (let i = 0; i < input.length; i++) sum += input[i] * input[i];
    const rms = Math.sqrt(sum / input.length);
    const now = currentTime;

    if (rms > VOICE_RMS) {
      if (!this.speaking) {
        this.speaking = true;
        this.speechStart = now;
      }
      this.lastVoice = now;
    } else if (this.speaking && now - this.lastVoice > SILENCE_SECONDS) {
      this.speaking = false;
      if (this.lastVoice - this.speechStart > MIN_SPEECH_SECONDS) {
        this.port.postMessage({ type: "end_of_speech", at: now });
      }
    }

    const samples = [];
    let p = this.pos;
    while (p < input.length) {
      const i = Math.floor(p);
      const frac = p - i;
      const a = input[i];
      const b = i + 1 < input.length ? input[i + 1] : a;
      samples.push(a + (b - a) * frac);
      p += this.ratio;
    }
    this.pos = p - input.length;

    if (samples.length) {
      const out = new Int16Array(samples.length);
      for (let i = 0; i < samples.length; i++) {
        const c = Math.max(-1, Math.min(1, samples[i]));
        out[i] = c < 0 ? c * 0x8000 : c * 0x7fff;
      }
      this.port.postMessage({ type: "pcm", buffer: out.buffer }, [out.buffer]);
    }
    return true;
  }
}

class PcmPlayback extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const source = (options.processorOptions && options.processorOptions.sourceRate) || 24000;
    this.ratio = source / sampleRate;
    this.queue = [];
    this.pos = 0;
    this.port.onmessage = (event) => {
      const msg = event.data;
      if (msg.type === "flush") {
        this.queue = [];
        this.pos = 0;
      } else if (msg.type === "chunk") {
        const pcm = new Int16Array(msg.buffer);
        const floats = new Float32Array(pcm.length);
        for (let i = 0; i < pcm.length; i++) floats[i] = pcm[i] / 32768;
        this.queue.push(floats);
        if (this.queue.length > 200) this.queue.shift(); // bound latency under overload
      }
    };
  }

  process(inputs, outputs) {
    const out = outputs[0][0];
    for (let i = 0; i < out.length; i++) {
      const chunk = this.queue[0];
      if (!chunk) {
        out[i] = 0;
        continue;
      }
      const idx = Math.floor(this.pos);
      const frac = this.pos - idx;
      const a = chunk[idx];
      const b = idx + 1 < chunk.length ? chunk[idx + 1] : a;
      out[i] = a + (b - a) * frac;
      this.pos += this.ratio;
      if (this.pos >= chunk.length) {
        this.pos -= chunk.length;
        this.queue.shift();
      }
    }
    return true;
  }
}

registerProcessor("pcm-capture", PcmCapture);
registerProcessor("pcm-playback", PcmPlayback);
