// Operator screen. All server text is written with textContent. Nothing is parsed as HTML.

const $ = (id) => document.getElementById(id);
const el = {
  status: $("status"), statusText: $("status-text"), site: $("site"),
  transcript: $("transcript"), empty: $("empty"), snippets: $("snippets"),
  actionEmpty: $("action-empty"), actionCard: $("action-card"), readBack: $("read-back"),
  rail: $("rail"), actionMeta: $("action-meta"), cancelBtn: $("cancel-draft"),
  handoff: $("handoff"), handoffBody: $("handoff-body"),
  auditRows: $("audit-rows"), auditEmpty: $("audit-empty"),
  mic: $("mic"), micHint: $("mic-hint"), language: $("language"),
  userName: $("user-name"), userId: $("user-id"),
  textForm: $("text-form"), textInput: $("text-input"),
  ttfabFiller: $("ttfab-filler"), ttfabAnswer: $("ttfab-answer"), toolMs: $("tool-ms"),
  notices: $("notice-region"), conversation: $("conversation"),
};

const LANGUAGE_LABEL = { en: "English", hi: "Hindi", ta: "Tamil", hinglish: "Hinglish", tanglish: "Tanglish" };
const SOURCE_LABEL = { manual: "Manual or SOP", ticket: "Past ticket", wiki: "Wiki", chat: "Chat (informal)" };
const RAIL_INDEX = { draft: 0, readback: 1, yes: 2, written: 4 };
const DRAFT_ENDED = new Set(["negation", "cancelled_by_user", "expired", "draft_cancelled"]);
const REASON_TEXT = {
  no_affirmative: "No clear yes was heard. Say yes or no.",
  too_long: "That was too long to count as a yes. Say a short yes or no.",
  negation: "Not confirmed. The draft was discarded. Ask for a new draft.",
  low_confidence: "Speech was unclear. Please repeat.",
  empty_transcript: "Nothing was heard for the yes.",
  readback_not_delivered: "Wait for the read-back to finish, then say yes.",
  expired: "The draft expired. Ask for a new draft.",
  cancelled_by_user: "Draft cancelled.",
  bad_token: "Confirmation did not match. Nothing was written.",
  session_mismatch: "That draft belongs to another call.",
  unknown_payload: "No matching draft.",
  draft_cancelled: "That draft is no longer active.",
};
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const state = {
  ws: null, retries: 0, mode: "connecting", listening: false, capture: null,
  playbackReady: null, openLines: { user: null, agent: null }, lastAgentLine: null,
  draft: null, countdown: null, eosAt: null, fillerPending: false,
  toolAt: null, answerPending: false,
};

// ---------- helpers ----------
const now = () => new Date().toLocaleTimeString("en-IN", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
const ms = (v) => `${Math.round(v)} ms`;

function setStatus(stateKey, text) {
  el.status.dataset.state = stateKey;
  el.statusText.textContent = text;
}

function notice(message, level = "info") {
  const n = document.createElement("div");
  n.className = "notice";
  n.dataset.level = level;
  n.textContent = message;
  el.notices.append(n);
  setTimeout(() => n.remove(), 6000);
}

function send(payload) {
  if (state.ws && state.ws.readyState === WebSocket.OPEN) state.ws.send(JSON.stringify(payload));
}

function addAudit(step, record, outcome, kind, detail = "") {
  el.auditEmpty.hidden = true;
  const row = document.createElement("tr");
  const cells = [now(), step, record || "\u2014"];
  cells.forEach((text, i) => {
    const td = document.createElement("td");
    td.textContent = text;
    if (i > 0) td.className = i === 2 ? "mono" : "";
    row.append(td);
  });
  const outTd = document.createElement("td");
  const span = document.createElement("span");
  span.className = "outcome";
  span.dataset.kind = kind;
  span.textContent = outcome;
  outTd.append(span);
  const detTd = document.createElement("td");
  detTd.textContent = detail;
  row.append(outTd, detTd);
  el.auditRows.append(row);
}

// ---------- connection ----------
function connect() {
  setStatus("connecting", "Connecting");
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${scheme}://${location.host}/ws/session`);
  ws.binaryType = "arraybuffer";
  state.ws = ws;
  ws.onopen = () => { state.retries = 0; };
  ws.onmessage = (event) => {
    if (typeof event.data === "string") {
      try { onEvent(JSON.parse(event.data)); } catch (err) { console.error("bad event", err); }
    } else {
      onAudio(event.data);
    }
  };
  ws.onclose = () => {
    stopListening();
    const wait = Math.min(15000, 1000 * 2 ** state.retries);
    state.retries += 1;
    setStatus("reconnecting", `Reconnecting in ${Math.round(wait / 1000)} s`);
    setTimeout(connect, wait);
  };
}

// ---------- server events ----------
function onEvent(ev) {
  switch (ev.type) {
    case "ready": return onReady(ev);
    case "status": return onStatus(ev);
    case "error": return notice(ev.message, "error");
    case "notice": return notice(ev.message, ev.level === "warning" ? "warning" : "info");
    case "transcript": return addText(ev.role, ev.text, ev.final);
    case "interrupted": return onInterrupted();
    case "turn_complete": return onTurnComplete();
    case "citation_check": return onCitationCheck(ev);
    case "snippets": return renderSnippets(ev);
    case "draft": return onDraft(ev);
    case "undo_prompt": return showDraft({ kind: "undo", payloadId: ev.payload_id, readBack: ev.read_back, expires: 90 });
    case "action": return onAction(ev);
    case "handoff": return onHandoff(ev);
    case "tool_timing":
      el.toolMs.textContent = ms(ev.ms);
      state.toolAt = performance.now();
      state.answerPending = true;
      return;
    default: return;
  }
}

function onReady(ev) {
  state.mode = ev.mode;
  el.site.textContent = `${ev.site_id} \u00b7 ${ev.machines.length} machines`;
  el.userName.textContent = ev.user.name;
  el.userId.textContent = ev.user.user_id;
  el.language.replaceChildren(...ev.languages.map((code) => {
    const opt = document.createElement("option");
    opt.value = code;
    opt.textContent = LANGUAGE_LABEL[code] || code;
    opt.selected = code === ev.language;
    return opt;
  }));
  el.textForm.hidden = !ev.allow_text_input;
  el.mic.disabled = ev.mode !== "live";
  if (ev.mode === "live") {
    setStatus("live", "Connected");
    el.micHint.textContent = "Tap to start listening. Tap again to stop.";
  } else if (ev.mode === "text") {
    setStatus("offline", "Text \u00b7 Groq");
    el.micHint.textContent = "Voice needs GEMINI_API_KEY on the server. Type your question instead.";
  } else {
    setStatus("offline", "Text only");
    el.micHint.textContent = "Voice needs a model key on the server. Type your question instead.";
  }
}

function onStatus(ev) {
  if (ev.state === "live") setStatus(state.listening ? "listening" : "live", state.listening ? "Listening" : "Connected");
  else if (ev.state === "reconnecting") setStatus("reconnecting", ev.message);
  else if (ev.state === "offline") { state.mode = "offline"; stopListening(); el.mic.disabled = true; el.textForm.hidden = false; setStatus("offline", "Text only"); el.micHint.textContent = ev.message; }
  else if (ev.state === "language") notice(ev.message);
}

// ---------- conversation ledger ----------
function createLine(role) {
  el.empty.hidden = true;
  const li = document.createElement("li");
  li.className = "line";
  li.dataset.role = role;
  li.dataset.open = "true";
  const meta = document.createElement("div");
  meta.className = "line-meta";
  const who = document.createElement("span");
  who.className = "who-tag";
  who.textContent = role === "user" ? "You" : "Assistant";
  const time = document.createElement("time");
  time.textContent = now();
  meta.append(who, time);
  const text = document.createElement("div");
  text.className = "line-text";
  li.append(meta, text);
  el.transcript.append(li);
  li.scrollIntoView({ block: "nearest", behavior: reduceMotion ? "auto" : "smooth" });
  if (role === "agent") state.lastAgentLine = li;
  return li;
}

function addText(role, text, final) {
  let line = state.openLines[role];
  if (!line) {
    line = createLine(role);
    state.openLines[role] = line;
  }
  line.querySelector(".line-text").textContent += text;
  if (final) closeLine(role);
}

function closeLine(role) {
  const line = state.openLines[role];
  if (line) line.dataset.open = "false";
  state.openLines[role] = null;
}

function addSystemLine(text) {
  el.empty.hidden = true;
  const li = document.createElement("li");
  li.className = "line";
  li.dataset.role = "system";
  const body = document.createElement("div");
  body.className = "line-system";
  body.textContent = text;
  li.append(body);
  el.transcript.append(li);
}

function onInterrupted() {
  closeLine("user");
  closeLine("agent");
  flushPlayback();
  addSystemLine("Stopped to listen.");
}

function onTurnComplete() {
  closeLine("user");
  closeLine("agent");
  if (state.listening) setStatus("listening", "Listening");
  if (state.draft && state.draft.status === "drafted") setRail("yes");
}

function onCitationCheck(ev) {
  if (ev.ok || !state.lastAgentLine) return;
  const flag = document.createElement("span");
  flag.className = "line-flag";
  flag.textContent = `Unverified reference: ${ev.missing.join(", ")}`;
  state.lastAgentLine.querySelector(".line-text").append(document.createElement("br"), flag);
}

// ---------- evidence ----------
function renderSnippets(ev) {
  el.snippets.replaceChildren();
  if (ev.status === "none" || !ev.chunks.length) {
    const p = document.createElement("p");
    p.className = "muted small";
    p.textContent = "No source found. The assistant will not guess.";
    el.snippets.append(p);
    return;
  }
  if (ev.status === "weak") {
    const note = document.createElement("p");
    note.className = "snippet-note";
    note.textContent = "Partial match. Showing the closest sources.";
    el.snippets.append(note);
  }
  ev.chunks.forEach((c) => {
    const card = document.createElement("article");
    card.className = "snippet";
    card.dataset.source = c.source_type;

    const head = document.createElement("div");
    head.className = "snippet-head";
    const id = document.createElement("span");
    id.className = "snippet-id";
    id.textContent = c.chunk_id;
    const kind = document.createElement("span");
    kind.textContent = SOURCE_LABEL[c.source_type] || c.source_type;
    const lang = document.createElement("span");
    lang.textContent = LANGUAGE_LABEL[c.language] || c.language;
    const date = document.createElement("span");
    date.textContent = c.date;
    head.append(id, kind, lang, date);

    const title = document.createElement("p");
    title.className = "snippet-title";
    title.textContent = c.title;

    const text = document.createElement("p");
    text.className = "snippet-text";
    text.lang = c.language === "hi" ? "hi" : c.language === "ta" ? "ta" : "en";
    text.textContent = c.text;

    const foot = document.createElement("p");
    foot.className = "snippet-tag";
    foot.textContent = `match ${c.score.toFixed(2)}`;
    card.append(head, title, text, foot);
    if (c.safety_critical) {
      const tag = document.createElement("p");
      tag.className = "snippet-tag safety";
      tag.textContent = "Safety-critical step: a supervisor decides.";
      card.append(tag);
    }
    el.snippets.append(card);
  });
}

// ---------- action rail ----------
function setRail(stage) {
  const current = RAIL_INDEX[stage];
  [...el.rail.children].forEach((item, index) => {
    item.dataset.state = index < current ? "done" : index === current ? "current" : "todo";
  });
}

function setCardStatus(status) {
  el.actionCard.dataset.status = status;
  const terminal = ["executed", "undone", "cancelled", "failed", "unknown", "refused"].includes(status);
  el.cancelBtn.hidden = terminal;
}

function showDraft({ kind, payloadId, readBack, expires }) {
  stopCountdown();
  state.draft = { kind, payloadId, status: "drafted", deadline: Date.now() + expires * 1000 };
  el.actionEmpty.hidden = true;
  el.actionCard.hidden = false;
  el.readBack.textContent = readBack;
  el.cancelBtn.disabled = false;
  setCardStatus("drafted");
  setRail("readback");
  startCountdown();
}

function startCountdown() {
  const tick = () => {
    if (!state.draft || state.draft.status !== "drafted") return;
    const left = Math.max(0, Math.round((state.draft.deadline - Date.now()) / 1000));
    el.actionMeta.textContent = left > 0
      ? `Waiting for a yes. Expires in ${left} s.`
      : "Expired. Ask for a new draft.";
    if (left <= 0) state.draft.status = "expired";
  };
  tick();
  state.countdown = setInterval(tick, 1000);
}

function stopCountdown() {
  if (state.countdown) clearInterval(state.countdown);
  state.countdown = null;
}

function onDraft(ev) {
  showDraft({ kind: "draft", payloadId: ev.payload_id, readBack: ev.read_back, expires: ev.expires_in_seconds });
  el.cancelBtn.dataset.payload = ev.payload_id;
  const dup = ev.card && ev.card.duplicate;
  addAudit("Drafted", ev.card && ev.card.machine_id, "Waiting for yes", "info",
           dup ? `Possible duplicate ${dup.record_id}` : "");
}

function onAction(ev) {
  const reason = ev.reason;
  const draft = state.draft;
  const kind = draft && draft.kind === "undo" ? "Undo" : "Write";
  switch (ev.status) {
    case "executed":
      if (draft) draft.status = "done";
      stopCountdown();
      setRail("written");
      setCardStatus("executed");
      el.actionMeta.textContent = ev.message;
      addAudit(kind === "Undo" ? "Undo" : "Written", ev.record_id, "Executed", "ok", "");
      break;
    case "undone":
      if (draft) draft.status = "done";
      stopCountdown();
      setCardStatus("undone");
      el.actionMeta.textContent = ev.message;
      addAudit("Undo", ev.record_id, "Undone", "info", "Soft cancel, kept for audit");
      break;
    case "refused":
      if (DRAFT_ENDED.has(reason)) {
        if (draft) draft.status = "ended";
        stopCountdown();
        setCardStatus("cancelled");
      } else {
        setCardStatus("refused");
      }
      el.actionMeta.textContent = REASON_TEXT[reason] || ev.message || "Not confirmed.";
      addAudit(kind, null, "Refused", "warn", reason || "");
      break;
    case "unknown":
      stopCountdown();
      setCardStatus("unknown");
      el.actionMeta.textContent = "Not confirmed yet. Nothing is marked as written. Checking.";
      addAudit(kind, null, "Unconfirmed", "bad", "Backend did not confirm");
      break;
    case "failed":
      stopCountdown();
      setCardStatus("failed");
      el.actionMeta.textContent = ev.message || "The write failed. Nothing was logged.";
      addAudit(kind, null, "Failed", "bad", "Backend rejected");
      break;
    case "in_progress":
      el.actionMeta.textContent = "Still processing.";
      break;
    case "expired":
      if (draft) draft.status = "ended";
      stopCountdown();
      setCardStatus("cancelled");
      el.actionMeta.textContent = REASON_TEXT.expired;
      addAudit(kind, null, "Expired", "info", "Draft older than the time limit");
      break;
    case "cancelled":
      if (draft) draft.status = "ended";
      stopCountdown();
      setCardStatus("cancelled");
      el.actionMeta.textContent = ev.message || "Draft cancelled.";
      addAudit(kind, null, "Cancelled", "info", ev.reason || "");
      break;
    default:
      break;
  }
}

function onHandoff(ev) {
  el.handoff.hidden = false;
  el.handoffBody.replaceChildren();
  const reason = document.createElement("p");
  reason.textContent = ev.reason;
  const meta = document.createElement("p");
  meta.className = "small mono";
  meta.textContent = `${ev.handoff_id} \u00b7 ${ev.urgency}${ev.machine_id ? ` \u00b7 ${ev.machine_id}` : ""}`;
  const msg = document.createElement("p");
  msg.className = "small";
  msg.textContent = ev.message;
  el.handoffBody.append(reason, meta, msg);
  addAudit("Handoff", ev.handoff_id, ev.status === "notified" ? "Supervisor notified" : "Recorded",
           ev.status === "notified" ? "info" : "warn", ev.urgency);
}

// ---------- audio: playback ----------
async function initPlayback() {
  let ctx;
  try {
    ctx = new AudioContext({ sampleRate: 24000 });
  } catch (err) {
    ctx = new AudioContext();
  }
  await ctx.audioWorklet.addModule("/static/audio-worklets.js");
  const node = new AudioWorkletNode(ctx, "pcm-playback", {
    processorOptions: { sourceRate: 24000 }, outputChannelCount: [1],
  });
  node.connect(ctx.destination);
  if (ctx.state === "suspended") await ctx.resume().catch(() => {});
  return { ctx, node };
}

function onAudio(buffer) {
  const at = performance.now();
  if (state.fillerPending && state.eosAt) {
    const filler = at - state.eosAt;
    el.ttfabFiller.textContent = ms(filler);
    send({ type: "metric", kind: "filler", ms: filler });
    state.fillerPending = false;
  }
  if (state.answerPending && state.toolAt) {
    const answer = at - state.toolAt;
    el.ttfabAnswer.textContent = ms(answer);
    send({ type: "metric", kind: "answer", ms: answer });
    state.answerPending = false;
  }
  if (!state.playbackReady) state.playbackReady = initPlayback();
  state.playbackReady.then((p) => p.node.port.postMessage({ type: "chunk", buffer }, [buffer]));
}

function flushPlayback() {
  if (state.playbackReady) state.playbackReady.then((p) => p.node.port.postMessage({ type: "flush" }));
}

// ---------- audio: capture ----------
async function startListening() {
  if (state.listening || state.mode !== "live") return;
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    notice("The microphone needs HTTPS or localhost in this browser.", "error");
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    const ctx = new AudioContext();
    await ctx.audioWorklet.addModule("/static/audio-worklets.js");
    const source = ctx.createMediaStreamSource(stream);
    const node = new AudioWorkletNode(ctx, "pcm-capture", { processorOptions: { targetRate: 16000 } });
    const mute = ctx.createGain();
    mute.gain.value = 0; // keeps the graph pulling without playing the mic back
    node.port.onmessage = (event) => {
      if (event.data.type === "pcm") {
        if (state.ws && state.ws.readyState === WebSocket.OPEN) state.ws.send(event.data.buffer);
      } else if (event.data.type === "end_of_speech") {
        state.eosAt = performance.now();
        state.fillerPending = true;
        state.answerPending = false;
      }
    };
    source.connect(node);
    node.connect(mute).connect(ctx.destination);
    state.capture = { stream, ctx, source, node, mute };
    state.listening = true;
    el.mic.setAttribute("aria-pressed", "true");
    el.mic.setAttribute("aria-label", "Stop listening");
    el.micHint.textContent = "Listening. Tap to stop.";
    setStatus("listening", "Listening");
  } catch (err) {
    notice(`Microphone unavailable (${err.name || "error"}). Check the browser permission.`, "error");
  }
}

function stopListening() {
  if (!state.capture) {
    state.listening = false;
    return;
  }
  const c = state.capture;
  c.stream.getTracks().forEach((track) => track.stop());
  c.node.disconnect();
  c.source.disconnect();
  c.mute.disconnect();
  c.ctx.close();
  state.capture = null;
  state.listening = false;
  el.mic.setAttribute("aria-pressed", "false");
  el.mic.setAttribute("aria-label", "Start listening");
  el.micHint.textContent = "Tap to start listening. Tap again to stop.";
  if (state.mode === "live" && state.ws && state.ws.readyState === WebSocket.OPEN) setStatus("live", "Connected");
}

// ---------- wiring ----------
el.mic.addEventListener("click", () => (state.listening ? stopListening() : startListening()));
el.language.addEventListener("change", () => send({ type: "set_language", language: el.language.value }));
el.textForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = el.textInput.value.trim();
  if (!text) return;
  send({ type: "text", text });
  el.textInput.value = "";
});
el.cancelBtn.addEventListener("click", () => {
  const payloadId = el.cancelBtn.dataset.payload || (state.draft && state.draft.payloadId);
  if (!payloadId) return;
  send({ type: "cancel_draft", payload_id: payloadId });
  el.cancelBtn.disabled = true;
});
window.addEventListener("beforeunload", () => stopListening());

connect();
