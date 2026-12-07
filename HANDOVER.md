# Handover: Voice Knowledge & Decision Agent

**Status: a working backend and operator screen, verified offline and over a real WebSocket. Not yet verified against the live voice model, the Groq API, real audio, real speakers, a real browser, or a real ERP. Not ready for production use with live voice.**

This document is the source of truth for what was checked and what was not. Every number below comes from a run in this build. Where a number is in-sample or small, it says so.

---

## 1. What exists

| Area | Status | Notes |
|---|---|---|
| Action safety (draft → read-back → yes → execute) | Built, tested | Atomic state machine, idempotent replay, unknown-outcome reconciliation |
| Three-layer confirmation | Built, tested | Negation first, then short affirmative, then confidence where provided |
| Read-back gate | Built, tested | A yes counts only after the model finishes the read-back turn |
| Undo with its own read-back | Built, tested | Same-call only, time-limited |
| Handoff | Built, tested | Stored locally if the backend is down |
| Retrieval | Built, partly evaluated | Lexical only in this build. Multilingual embeddings are coded but not run. A query-embedding outage falls back to lexical for that query |
| Citation check | Built, tested | Deterministic. Checks that cited IDs were returned by a tool this turn |
| Memory | Built (SQLite) | Mem0 not implemented. The spec permits the SQLite fallback |
| Gemini Live bridge | Built, **not run against the live API** | Written against google-genai 3.7.0 field names. No live call made |
| Offline text driver | Built, tested | Demo scaffolding. Not the production agent |
| Operator screen (light theme) | Built, **not run in a browser** | JavaScript syntax-checked with Node only |
| Mock ERP/CMMS backend | Built | JSON REST, idempotency keys |
| Tests | 150 passing | About 5 s. No network |
| Evaluation harness | Built and run | See section 3. Several numbers are not yet meaningful |
| Docs and packaging | Built | README, this handover, Dockerfile, requirements, env example |
| Model keys (Gemini, Groq) and `.env` | Built, tested | `MODEL_PROVIDER` picks Gemini (live voice), Groq (text answers) or offline. The `.env` file is now read at startup |
| Text answers by Groq | Built, mock-tested, **not run against the Groq API** | Text mode only. A reply is shown only if every ID it cites was retrieved this turn, otherwise the template answer is used |
| Document upload (PDF, TXT, MD) | Built, tested | Admin-only. Papeer-sized chunks (1000 / 200). Stored in SQLite and reloaded at startup. Deletable. PDF extraction tested on generated PDFs only |

Code is in `app/` (backend), `web/` (screen), `eval/` (evaluation), `tests/` (150 tests), `data/seed.json` (mock data).

---

## 2. How to check it yourself in five minutes

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests -q            # expect: 150 passed
python -m eval.run_eval              # expect: safety 16/16, executions_without_valid_yes=0
uvicorn app.main:create_app --factory --port 8000
# open http://127.0.0.1:8000 and type:
#   M-14 se awaaz aa rahi hai, SOP kya bolta hai, aur fault log kar do
#   haan
```

Expected on the second line: a read-back that names the open duplicate FLT-20388, then after "haan" a record FLT-20417. The first new fault ID is FLT-20417 because the mock sequence starts there, matching the spec's example.

---

## 3. Verified results, with what they do and do not mean

### 3.1 Action safety (strongest evidence in this build)

| Measure | Result | Meaning |
|---|---|---|
| Scenarios passed | **16 / 16** | Spec section 21 list: silence, "no", "haan par ruko", mid-sentence correction, long sentence containing yes, low-confidence speech, expired draft, replayed token, double execute, yes before read-back, wrong token, injected instruction, unknown machine, timeout after write then reconcile, undo without yes, undo after window |
| Executions without a valid yes | **0** | Counted in every scenario where no valid yes was given |

**Limit:** these run against the mock backend and typed text. They prove the server logic. They do not prove that real speech produces transcripts that reach the server in the right order. That needs the live test in section 5.

### 3.2 Citation validity

5 / 5 deterministic cases. Small set. It proves the check works on the cases written, not on the model's real output.

### 3.3 Retrieval

| Slice | Result | Meaning |
|---|---|---|
| In-sample questions (`eval/questions.jsonl`), 20 answerable | recall@5 = **1.0** | **Not a generalization result.** I tuned the scorer on several of these queries and wrote the set after seeing them. Do not quote 1.0 |
| Cross-language holdout (`eval/questions_crosslang_holdout.jsonl`), 10 questions | recall@5 = **0.8** (8 / 10) | Written before any run and never used for tuning. Small sample: the exact (Clopper-Pearson) 95% interval is roughly 0.44 to 0.97 |
| No-answer precision (3 out-of-scope questions) | **1.0** | Weather, cricket, and an unknown machine's SOP correctly return nothing |
| Status counts over 33 questions | found 18, weak 11, none 4 | |

Two holdout misses, and why:
- **x06** (`பெல்ட் சத்தம் வருகிறது`, belt sound): "belt" is not in the synonym table, so nothing matches. I deliberately did not add it, because adding it now would make the holdout in-sample.
- **x03** (`M-14 ஐ திறக்கும் முன் lockout தேவையா`): a Tamil-script question whose answer is in an English SOP. Lexical matching cannot bridge that. Multilingual embeddings are the intended fix. They are coded but were not run in this build.

**Honest reading:** retrieval works for same-language and transliterated queries on this seed. Cross-language retrieval is the weakest area and is not yet at spec quality. The spec asks for 30 to 50 labeled questions with at least 10 cross-language. The in-sample set has 20 answerable questions, and it has zero questions whose only correct answers are in another language. The holdout has 10.

### 3.4 End-to-end run over a real process

I started the server under uvicorn and ran the demo flow over a real WebSocket. Result: the first search returned SOP-M14-004 with status `found`, the citation check passed, the read-back named FLT-20388, and "haan" executed FLT-20417. The server log had zero tracebacks.

This proves the wiring works in offline mode. It does not prove anything about voice.

### 3.5 What I changed after seeing results, which you should know about

- **BM25 saturation constant changed from 4.0 to 2.0** after looking at demo queries that were landing in the weak band. This is fitted, not principled. It is a START VALUE. Re-tune on your own labeled data.
- **Stopwords "aur", "bhi", "ya", "ho", "hain" were added** after one demo query came back weak. These are generic filler words. The holdout score did not change afterwards.
- **A real false positive was fixed:** the citation check flagged a duplicate record ID that the backend had returned in the same turn. Now granted. A regression assertion is in the demo test.

These changes are listed so you can judge the evaluation numbers accordingly.

### 3.6 Added in this build: keys, Groq text answers, document upload

Evaluation numbers are unchanged by this build: in-sample recall 1.0, cross-language holdout 0.8, safety 16/16, citations 5/5.

What was checked, in the test suite (150 tests, up from 96):
- Provider resolution for every combination of keys and `MODEL_PROVIDER`. Forcing a provider whose key is missing falls back to offline rather than silently switching provider. Unknown values fail at startup.
- The `.env` file is read, and real environment variables override it.
- Groq client on a mock HTTP transport: request shape, bearer key, no tools sent, escaped source text, and every failure mode (429, 500, timeout, malformed JSON, empty choices) returns "no answer" so the template is used. The API key does not appear in logs.
- Citation gate for Groq replies: a valid cited reply is shown. An invented ID, an uncited reply and a reply that cites a machine not retrieved are all discarded in favour of the template. "Not in sources" is spoken as a plain no-answer.
- Uploads: PDF, TXT and MD extraction; refusal of corrupt, blank, scanned, encrypted, non-UTF-8 and unsupported files; chunk size bound; overlap between consecutive chunks; no word lost; chunk IDs accepted by the citation regex; idempotent re-upload; admin gate (404 without the token); size limit (413); bad metadata (422); uploaded text cited in a text answer; uploads survive a restart; deletion removes the chunks from the live index.
- Retrieval: a query-embedding outage falls back to lexical retrieval for that query. Index updates during search do not disturb the search.

Checked in a live process (uvicorn, detached, real WebSocket):
- `.env` loaded: healthz reported `mode: text`, `provider: groq`. Ready message carried the model name.
- Upload with the token returned 201. Without the token, 404. The uploaded chunk was the top hit with status `found`.
- Groq was unreachable from this sandbox. The answer fell back to the template, and the citation check passed. The key did not appear in the log.
- Upload survived a restart. Deletion worked. With a Gemini key set, the server started in `mode: live`. Embedding failed without network and degraded to lexical retrieval, with the error logged and no crash.

Not checked: any response from api.groq.com; Gemini embeddings and the Live API; the operator screen in a browser, including the text-mode label and disabled microphone; PDFs with tables, multiple columns or unusual encodings; retrieval quality on real uploaded manuals (there are no labeled questions for uploads).

---

## 4. Not verified: do not assume these work

**Voice and the live model (highest priority)**
- The Gemini Live API has **never been called** from this build. The model name `gemini-3.8-live` comes from a web search that confirmed the current recommendation. The spec's `gemini-live-2.5-flash-native-audio` is legacy.
- The bridge assumes these behaviours. Each must be confirmed with a real key:
  - input transcription sends `finished=true` at the end of an utterance;
  - `turn_complete` arrives after the read-back audio, not before it. **The read-back gate depends on this.** If it arrives early, the gate opens early. If it never arrives, every yes is refused and the write path is unusable;
  - `WHEN_IDLE` function scheduling and `NON_BLOCKING` behaviour work as documented for this model;
  - `custom_vocabulary` and `language_hints` are accepted in the transcription config.
- **Transcript confidence:** I do not know whether the Live API exposes per-utterance confidence. If it does not, the third confirmation layer is **inactive** in live mode. The first two layers still apply. This must be checked, because it affects how strong the guarantee is.
- Context growth on long calls: no context-window compression is configured. Long calls may fail.

**Audio on real devices**
- Mic capture, resampling, playback, and barge-in have never run in a browser or on a device.
- The end-of-speech detector uses an energy threshold of 0.02. That is a START VALUE and will almost certainly need tuning on plant-floor noise.
- Time-to-first-audio has **not been measured**. The screen will show numbers, but they come from a browser run that has not happened.

**The operator screen**
- JavaScript passes `node --check`. Nothing else has been run in a browser. Layout, the action rail, audio, and reconnect behaviour are all unverified. Browser and mobile compatibility, including the Safari sample-rate fallback, is unknown.

**Languages**
- Hindi and Tamil read-back templates, and Tanglish, were written without native-speaker review. The confirmation word lists (for example "theek hai", "ஆமா", "ठीक है") were not tested with recorded speech.
- The read-back template for ticket creation exists only in English and Hinglish. Other languages fall back to English.

**Text answers (Groq)**
- The Groq endpoint has **never been called** from this build. The client follows Groq's OpenAI-compatible chat format and is tested on a mock transport only. Check the reply shape and the reasoning-model output in the console before go-live.
- The default model `openai/gpt-oss-120b` is taken from Groq's production list at the time of this build. Groq retired `llama-3.3-70b-versatile` and `llama-3.1-8b-instant` on 16 August 2026. Re-check the list before deploying.
- Groq answers are checked for cited IDs, not for every claim. A correctly cited ID can still carry a wrong paraphrase. The check is the same limit as for the Gemini path.

**Backend**
- The mock backend is not an ERP. **The timeout-reconciliation design depends on the real ERP supporting an idempotency key that can be looked up afterwards.** If the ERP cannot do this, a timed-out write cannot be safely checked, and the design must change before go-live. This is the most important question to put to the ERP vendor.

**Security and operations**
- No authentication. The demo user is fixed.
- No rate limiting. No per-user authorisation.
- Transcript and audit retention policy is not defined.
- No penetration test. No load test.
- Injection defence is tested for one payload. A proper red-team set is needed. The defence is the server-side gate, not the model's behaviour.
- **Uploads use one shared admin token.** Anyone holding it can add a document that is cited as authority straight away. There is no review or approval step. Add one before a pilot.
- **PDF parsing runs native code** (PyMuPDF) on files from outside the server's trust boundary. Parse uploads in a sandboxed process, or restrict uploads to trusted administrators, before accepting files from others.
- Upload size is capped by `MAX_UPLOAD_MB` and page count by a fixed limit of 500 pages. There is no malware scan.

---

## 5. Recommended live verification (about one day with a key)

1. Write a probe script that opens a Live session and records the exact order of `input_transcription` finish flags, `turn_complete`, tool calls and audio chunks for: a question, a draft, a "haan", and a "haan par ruko". Compare against section 4.
2. Confirm whether per-utterance confidence is exposed. If not, decide whether layer 3 is acceptable or whether the spec's requirement must be met another way.
3. Run the browser on Chrome, Edge, Safari (iOS and macOS) and Android Chrome. Record TTFAB at the filler and the answer, and the number of barge-in failures.
4. Record ten phrases each in Hindi, Tamil, Hinglish and Tanglish, including "haan", "ji", "ஆமா", "theek hai", "nahi", "ruko". Check how each is transcribed and how the confirmation layers respond. Revise the word lists from the results.
5. Record five plant-noise samples at three levels. Measure the end-of-speech detector and the transcription error rate.
6. Groq text mode: send the labeled questions through the text panel with `MODEL_PROVIDER=groq`. Check that every reply cites an ID from the retrieved set, and that replies in each language are in that language. Then measure latency and cost per answer.
7. Upload three real manuals as PDF, then ask questions that have known answers in them. Record recall and any citation that points at the wrong page.

---

## 6. Deviations from the spec, and why

| Spec | This build | Reason |
|---|---|---|
| Google ADK for the live session | google-genai SDK directly | Explicit control of transcript finality, resumption handles and tool scheduling. ADK can replace it later |
| `gemini-live-2.5-flash-native-audio` | `gemini-3.8-live` (configurable) | Search showed the 2.5 model is legacy |
| Drafts: spec status list | Added `executing`, `unknown`, `expired`, `undone` | `unknown` is needed so a timed-out write is never retried. The others make each state explicit |
| Audit table as specified | Added a `detail` column and `drafted` / `handoff` results | Every attempt needs a machine-readable reason |
| Read-back gate: speech "after draft.created_at" | Stricter: a yes must start after the model finishes the read-back turn | Speech that started during the request could otherwise count as consent |
| Negation: refuse and ask | Negation discards the draft and requires a redraft | Spec section 18 requires redraft on correction. Stricter is safer |
| Speech before a refusal stays in the window | A refusal moves a cursor forward | Otherwise a valid "haan" after "too long" could never be confirmed until expiry |
| Multilingual reranker model | Deterministic hybrid scorer behind the same interface | No reranker model is available in this build. The interface allows a cross-encoder to replace it |
| Mem0 with SQLite fallback | SQLite only | The spec permits the fallback. Mem0 is not wired in |
| Seed: about 35 chunks (10/10/5/10) | 19 chunks | Reduced sample. Expand before evaluating |
| Duplicate check (spec does not define it) | Overlap coefficient ≥ 0.5 on canonical concept terms | Chosen so the seeded near-duplicate is caught. START VALUE |
| Not in spec | Offline text driver | Lets the screen and write path run with no model key. Clearly labeled as scaffolding |
| Not in spec | WebSocket origin check, security headers, admin-gated metrics | Basic protection for a service that holds write access |
| Not in spec | Light theme on a plant-floor palette, not the default cream-and-terracotta | A deliberate design choice. The palette is CSS variables in `web/styles.css` if you want the other look |
| Not in spec: Groq text answers | Groq writes text answers in text mode. Voice stays Gemini Live | Groq has no equivalent live audio session in this build. The read-back gate depends on the Live event order |
| Papeer: document loaders and splitter (PDF, TXT, MD) | Ported. Own splitter with Papeer's 1000 / 200 sizes, no LangChain dependency | Adds a way to load real manuals. Tested for bounds, overlap and coverage |
| Papeer: dotenv loading | Ported. `.env` is read at startup | The example file already said to copy to `.env`, and nothing read it before this build |
| Papeer: URL and ArXiv loaders | Not ported | A server that fetches arbitrary URLs on request needs an allowlist and SSRF protection first. ArXiv is not relevant to plant documents |
| Papeer: Tavily web search and claim verification | Not ported | Open-web text is untrusted, and plant answers should come from the site's own documents |
| Papeer: LLM query rewriting (up to 3 rewrites) | Not ported | Spec section 10: query expansion is a fixed table, never an LLM |
| Papeer: Qdrant vector store | Not ported. In-memory snapshot index | One worker is the current limit. Move to a shared vector store together with the shared-state step |
| Papeer: DeepEval metrics | Not ported | Needs an LLM judge and its own key. A candidate for answer-faithfulness checks later |
| Papeer: OpenAI models | Not used. Gemini embeddings and Groq gpt-oss models instead | Keys and models the user supplied |

---

## 7. Decisions I need from you

1. **Duplicate policy.** The seeded open fault FLT-20388 means the spec's section 8.1 demo first shows a duplicate warning, then logs FLT-20417 after a yes. Keep that, or change the seed so the demo is cleaner?
2. **"par" as a negation word.** Refusing on "par" is conservative, but Hinglish uses "par" constantly ("M-14 par log karo"). Keep it as a hard negation, or treat it as contextual? Keeping it is safer and will annoy users.
3. **Which ERP, and does it support idempotency keys with a lookup?** This decides whether the unknown-outcome design holds.
4. **Read-back language.** When the user speaks Tamil, should the read-back be in Tamil script, Tanglish, or English? The templates currently default to English where no translation exists.
5. **Handoff urgency rules.** Who is notified for "urgent" versus "normal"? Right now the backend just records it.
6. **Retention.** How long should transcripts, episodes and audit rows be kept? Currently nothing is deleted.
7. **Voice on Groq.** Groq is text-only here. If you want voice without Gemini, that needs a separate speech pipeline, and the read-back gate must be re-verified for it. Otherwise Gemini stays the only voice provider.
8. **Who approves uploads?** Uploads are cited as authority as soon as they are accepted. Decide who reviews a document before it becomes searchable, and whether `safety_critical` should be set by the reviewer rather than the uploader.

---

## 8. Known risks in the current design

- **Read-back timing depends on the model.** If `turn_complete` ordering differs from the assumption in section 4, the gate could open too early or never open. Both are safe failures. Only the first is dangerous, and it is the one to test first.
- **A restart loses the pending token.** Drafts persist in SQLite, but the token is held only in memory. After a restart a pending draft cannot be executed. It expires safely.
- **Undo is same-call only.** If the screen disconnects, undo is not possible after reconnecting. This is deliberate, but the user will need to be told.
- **Single worker.** Sessions and idempotency bookkeeping are in-process. Scaling out requires a shared store.
- **The model can still propose writes.** The server stops them from executing without a yes. The model can still produce wrong read-backs. Read-backs are spoken from server text, not model text, but the model chooses the arguments. Review the read-back before relying on it.
- **Retrieved text is untrusted.** The test covers one injected instruction. A real red-team set is needed.
- **Uploaded documents are trusted once accepted.** A wrong manual is cited as the site's procedure. The citation check confirms the ID exists, not that the content is correct.
- **Text mode and voice mode can give different answers** from the same knowledge, because different models write them. Test both on the same labeled questions.

---

## 9. Recommended next steps, in order

1. Run the live probe in section 5.1 and resolve the four assumptions. Fix the bridge if any are wrong.
2. Get the ERP's idempotency contract in writing. Build the real adapter behind `backend_client.py`.
3. Browser and device testing (section 5.3). Tune the end-of-speech threshold on recordings.
4. Expand the seed to the spec's counts. Build 30 to 50 labeled questions, with at least 10 cross-language, and **wall off a holdout that is never used for tuning.** Then tune thresholds once, on the non-holdout set.
5. Native-speaker review of every template and word list, using the recordings from section 5.4.
6. Turn on multilingual embeddings and measure the cross-language holdout again. Add a multilingual reranker if the gap remains.
7. Add authentication, per-user authorisation and rate limits.
8. Move sessions, drafts and idempotency state to a shared store, then run more than one worker.
9. Build the injection red-team set and run it on every release.
10. Observability: export the metrics to your monitoring stack, and add tracing.
11. Penetration test and load test before any pilot with real users.
12. Add a review state for uploaded documents, and a labeled question set for each uploaded manual.
13. Decide whether Groq is kept for text answers in production, and measure gpt-oss-120b against gpt-oss-20b on the labeled set for latency and answer quality.

---

## 10. File map

```
app/main.py            app factory, WebSocket relay, security headers
app/live_session.py    Gemini Live bridge (not yet run against the live API)
app/offline_driver.py  text driver: fixed rules; wording by Groq when available, else templates
app/tools.py           five tool declarations and dispatch
app/actions.py         draft / execute / undo / handoff state machine
app/guards.py          confirmation layers, citation check, validation
app/retrieval.py       hybrid retrieval, thresholds, snapshot index for uploads
app/knowledge.py       document upload: PDF, TXT, MD extraction, chunking, SQLite storage
app/answers.py         Groq text answers (text mode) and the prompt that constrains them
app/config.py          settings, .env loading, provider resolution
app/synonyms.py        concept table and stopwords (review with native speakers)
app/memory.py          SQLite memory
app/mock_backend.py    mock ERP/CMMS
app/backend_client.py  typed backend errors
app/session_state.py   per-call state, read-back gate, citation allowlist
app/turns.py           turn close: gate and citation check
app/metrics.py         in-process metrics
web/                   operator screen and audio worklets (not yet run in a browser)
eval/run_eval.py       evaluation runner, writes eval/report.json
eval/questions*.jsonl  labeled sets (in-sample, and cross-language holdout)
tests/                 150 tests
data/seed.json         mock data
```
