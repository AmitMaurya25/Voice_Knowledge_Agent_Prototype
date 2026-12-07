> Hardened build: see [HARDENING.md](HARDENING.md) for current deployment instructions and limitations.

# Voice Knowledge & Decision Agent

A voice assistant for plant supervisors and technicians. It answers questions from manuals, SOPs, past tickets, wiki pages and chat messages, in English, Hindi, Tamil, Hinglish and Tanglish. It can log a fault or raise a ticket, but only after the user hears a read-back and gives a clear spoken yes.

**Read `HANDOVER.md` before deploying.** It states what is verified, what is not, and what needs a decision.

## Choose a model key

Put keys in a `.env` file in the project root (copy `config.env.example`). The server reads it at startup. Real environment variables override it. Keys stay on the server. The browser never receives them.

| Setup | Set | What runs |
|---|---|---|
| Live voice and text | `GEMINI_API_KEY` | Gemini Live for voice and answers. Gemini embeddings for retrieval. |
| Text answers by Groq | `GROQ_API_KEY` | A Groq model (`openai/gpt-oss-120b` by default) writes text answers. **Voice is off.** Retrieval is lexical only, because Groq has no embedding model here. |
| Both keys | both | `MODEL_PROVIDER=auto` (default) uses Gemini for voice. `MODEL_PROVIDER=groq` uses Groq for text answers and keeps Gemini embeddings for retrieval. |
| No key | nothing | Offline text driver with template answers. |

Groq answers are checked before they are shown. A reply is used only if every ID it cites was returned by retrieval for that question, and it cites at least one. Otherwise the template answer is shown. If Groq is unreachable, the template answer is shown.

## Quick start (no model key needed)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. With no key the server runs the **offline text driver**. Voice is off. Type the questions in the panel instead, for example:

- `M-14 se awaaz aa rahi hai, SOP kya bolta hai, aur fault log kar do`, then `haan`
- `Kya M-14 ko restart karna safe hai`
- `M-14 par log karo nahi, cancel karo`

The offline driver uses fixed rules and templates. It exists so the screen and the write path can be exercised without a model. It is not the production agent.

## Adding documents

Uploads need `ADMIN_TOKEN` set in `.env`. Without it the upload routes return 404.

```bash
curl -H "X-Admin-Token: $ADMIN_TOKEN" \
  -F "file=@press-manual.pdf" -F "machine_id=HP-2" -F "source_type=manual" -F "language=en" \
  http://127.0.0.1:8000/api/knowledge/documents
```

- `file`: PDF, TXT or MD, up to `MAX_UPLOAD_MB` (default 10). A scanned PDF with no text layer is refused.
- `machine_id`: optional. Matching questions rank this document higher.
- `source_type`: `manual` (default) or `wiki`.
- `language`: `en`, `hi`, `ta`, `hinglish` or `tanglish`.
- `safety_critical=true`: only for a step that must trigger a supervisor handoff when read. It is not set automatically.

Other admin routes: `GET /api/knowledge/documents` lists uploads, and `DELETE /api/knowledge/documents/{doc_id}` removes one. Uploads are searchable as soon as the request returns and are reloaded after a restart. Seeded knowledge cannot be deleted through the API. **There is no review step yet.** An uploaded document is cited as authority from the moment it is accepted (see HANDOVER, section 8).

Documents are split into chunks of about 1000 characters with 200 characters of overlap, the same settings as the Papeer project this build borrowed from.

## Live voice mode

```bash
export GEMINI_API_KEY=...          # or set it in .env
export GEMINI_LIVE_MODEL=gemini-3.8-live
uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8000
```

Microphone access requires HTTPS or `localhost`. The browser captures 16 kHz PCM and plays 24 kHz PCM from the server. The live model has never been run from this build (see HANDOVER, section 4).

## How the write path stays safe

1. The model calls `draft_action`. Nothing is written. The server returns a read-back, a single-use token and a payload ID.
2. The assistant speaks the read-back. The server opens a gate only after the model finishes that turn.
3. The model calls `execute_action`. The server checks, in order: token, session, expiry, the gate, and three confirmation layers on the user's own words: negation first, then short reply with an affirmative, then speech confidence where the provider reports it.
4. Any hesitation or "no" discards the draft. A correction always needs a new draft and a new read-back.
5. Execution is an atomic `pending → executing → executed` transition. A replay returns the same record and writes nothing. A timeout moves the draft to `unknown`. It is never retried. The next call checks by idempotency key.
6. Every attempt, including refusals, is written to the audit table.

Groq answers are text only. The Groq model is never given the write tools. Writes in text mode are still decided by the fixed rules in the offline driver and by the same yes-gate.

## Repository layout

```
app/                 backend (FastAPI)
  main.py            app factory, WebSocket relay, uploads, admin routes, security headers
  config.py          settings, .env loading, provider resolution (Gemini, Groq or offline)
  live_session.py    Gemini Live bridge (VAD, transcription, tool scheduling, reconnect)
  offline_driver.py  text driver: fixed rules; answers worded by Groq when available
  answers.py         Groq answer writer and its prompt (text mode only)
  knowledge.py       document upload: PDF, TXT, MD extraction, chunking, SQLite storage
  tools.py           the five tool declarations and dispatch
  actions.py         draft, execute, undo, handoff, state machine
  guards.py          confirmation layers, citation check, validation, token hashing
  retrieval.py       BM25 + optional embeddings, fusion, thresholds, MMR, source mix
  synonyms.py        fixed concept table and stopwords
  memory.py          episodic, semantic and procedural memory (SQLite)
  mock_backend.py    mock ERP/CMMS JSON REST API
  backend_client.py  typed backend client (rejected / timeout / unknown)
web/                 operator screen (light theme) and audio worklets
data/seed.json       mock machines, faults, stock, knowledge chunks
eval/                labeled questions, evaluation runner, report
tests/               150 tests: providers, uploads, Groq answers, guards, retrieval, actions, API, live bridge
```

## Configuration

See `config.env.example` for every variable. The most important ones:

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Enables live voice, and Gemini embeddings whenever it is set. |
| `GROQ_API_KEY` | Enables text answers written by Groq. Voice stays off in this mode. |
| `MODEL_PROVIDER` | `auto` (default), `gemini` or `groq`. Forcing a provider without its key falls back to offline. |
| `GROQ_MODEL` | Default `openai/gpt-oss-120b`. `openai/gpt-oss-20b` is faster and smaller. |
| `GEMINI_LIVE_MODEL` | Default `gemini-3.8-live`. Verify against your account. |
| `MAX_UPLOAD_MB` | Largest accepted upload. Default 10. |
| `MOCK_BACKEND_URL` | Empty = in-process mock. Set to the real ERP/CMMS. |
| `ALLOWED_ORIGINS` | Browser origins allowed to open the WebSocket. |
| `ADMIN_TOKEN` | Enables metrics and the document upload, list and delete routes when set. |
| `ALLOW_TEXT_INPUT` | Typed input. Defaults to on whenever voice is off. Set `false` in production. |

Thresholds marked START VALUE in `config.env.example` must be tuned on your own labeled data.

## Tests and evaluation

```bash
python -m pytest tests -q                 # 150 tests, a few seconds, no network
python -m eval.run_eval                   # retrieval, action safety, citations
```

The tests call no provider. Groq is tested against a mock HTTP transport. The evaluation writes `eval/report.json` and exits with status 1 if any action-safety scenario fails or any write happens without a valid yes.

## Deployment notes

- Run **one worker**. Drafts, idempotency state and the WebSocket sessions are in-process. Scaling out needs a shared store first.
- Put the app behind a TLS-terminating proxy. Enable `--proxy-headers` only behind a proxy you control.
- The container runs as a non-root user. Mount `data/` as a volume so the SQLite database, including uploaded documents, survives restarts.
- Authentication is **not** implemented. The demo user is fixed in `data/seed.json`. The admin token is the only guard on uploads. Do not expose this to a network without adding identity and authorisation.

```bash
docker build -t voice-agent .
docker run -p 8000:8000 --env-file .env -v "$PWD/data:/srv/app/data" voice-agent
```
