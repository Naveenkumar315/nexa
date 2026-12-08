# Nexa

A voice assistant that runs on a Windows laptop. Say **"Hey Jarvis"**, speak a command, and
Nexa transcribes it, routes it to the right AI agent, and speaks the answer back.

Built on free tiers only: openWakeWord, Silero VAD, Whisper (Groq + local faster-whisper),
Llama 3.3 / Gemini, LangGraph, Edge TTS, FastAPI and SQLite.

> **Status:** in development. Wake word, command recording and local speech-to-text work.
> See [Roadmap](#roadmap).

<!-- TODO (Phase 8): demo video / GIF here -->

## How it works

```
mic ─► wake word ─► VAD endpointing ─► speech-to-text ─► Jarvis (router) ─► agent ─► text-to-speech
       openWakeWord   Silero VAD        Groq Whisper /     LangGraph           tools    Edge TTS /
       "hey jarvis"                     faster-whisper                                  Piper
```

<!-- TODO (Phase 8): full architecture diagram -->

## Agents

Each agent is its own module with a tool interface, so new agents can be added without
touching the router.

| Agent      | Role          | What it does                                                        | Status  |
|------------|---------------|---------------------------------------------------------------------|---------|
| **Jarvis** | Router        | Understands the command, picks one or more agents, answers briefly  | Phase 4 |
| **Hodor**  | Task runner   | Opens apps, sets reminders and timers; confirms destructive actions | Phase 4 |
| **Sam**    | Researcher    | Researches a topic, summarises it with sources                      | Phase 4 |
| **Arya**   | Job hunter    | Daily shortlist of Full Stack / Python / GenAI jobs                 | Phase 5 |
| **Varys**  | News          | Short daily brief of AI and tech news                               | Phase 5 |
| **Tyrion** | Writer        | Drafts LinkedIn posts; never posts without approval                 | Phase 5 |
| **Bran**   | Monitor       | Watches sites, prices and job alerts; sends notifications           | Phase 6 |

## Setup (Windows)

Requires Python 3.11+ and a microphone.

```powershell
git clone https://github.com/Naveenkumar315/nexa.git
cd nexa
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements/dev.txt

copy .env.example .env          # then fill in your API keys
python scripts/download_models.py
```

### API keys

All keys live in `.env`, which is git-ignored. Both have free tiers.

| Variable         | Used for                  | Get one                              |
|------------------|---------------------------|--------------------------------------|
| `GROQ_API_KEY`   | Whisper STT, Llama 3.3    | https://console.groq.com/keys        |
| `GEMINI_API_KEY` | Fallback LLM              | https://aistudio.google.com/apikey   |

## Usage

```powershell
python -m app.audio.devices       # list microphones; set INPUT_DEVICE_NAME in .env
python -m app.audio.microphone    # record 5 s to check levels
python -m app.audio.listener      # wake word -> record -> transcribe
python -m app.stt.transcriber     # re-transcribe the newest saved command
uvicorn app.main:app --port 8765  # API server (health check at /api/health)
```

Every command is saved to `data/recordings/` and its transcript appended to
`logs/transcripts.log`, so accuracy can be reviewed afterwards.

## Configuration

Every setting has a default in [`app/core/config.py`](app/core/config.py) and can be
overridden in `.env`. See [`.env.example`](.env.example) for the full list.

## Development

```powershell
pytest          # unit tests
ruff check .    # lint
```

## Project structure

```
app/
  api/      FastAPI routes
  audio/    microphone, wake word, VAD, endpointing, listener loop
  core/     settings and logging
  stt/      speech-to-text
scripts/    one-off tools (model download)
tests/      unit tests
```

## Roadmap

- [x] **Phase 1:** project structure, config, tooling
- [ ] **Phase 2:** wake word → record → STT *(local Whisper done; Groq Whisper next)*
- [ ] **Phase 3:** text-to-speech, then STT → LLM → TTS chat
- [ ] **Phase 4:** LangGraph router + Hodor and Sam
- [ ] **Phase 5:** Arya, Varys, Tyrion
- [ ] **Phase 6:** Bran with scheduling and notifications
- [ ] **Phase 7:** FastAPI + React dashboard
- [ ] **Phase 8:** architecture diagram, demo video

## License

<!-- TODO: choose a license (MIT is common for portfolio projects) -->
