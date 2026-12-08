# Nexa

A voice assistant that runs on a Windows laptop. Say **"Hey Jarvis"**, speak a command, and
Nexa transcribes it, routes it to the right AI agent, and speaks the answer back.

Built on free tiers only: openWakeWord, Silero VAD, Whisper (Groq + local faster-whisper),
gpt-oss-120b on Groq / Gemini, Edge TTS + Piper, LangGraph, FastAPI and SQLite.

> **Status:** in development. You can talk to Jarvis: wake word, speech-to-text, LLM answers
> with a live weather tool, spoken replies, follow-up questions and interruptions all work.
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

| Variable         | Used for                       | Get one                              |
|------------------|--------------------------------|--------------------------------------|
| `GROQ_API_KEY`   | Whisper STT, the LLM           | https://console.groq.com/keys        |
| `GEMINI_API_KEY` | Fallback LLM (optional)        | https://aistudio.google.com/apikey   |

The weather tool (Open-Meteo) and the Edge voices need no key.

## Usage

```powershell
python -m app.assistant              # talk to Jarvis: "Hey Jarvis" -> chime -> ask
python -m app.assistant --text       # type instead of speaking (Jarvis still talks)
python -m app.assistant --text --mute  # text only, no voice
```

Pieces on their own:

```powershell
python -m app.audio.devices          # list microphones; set INPUT_DEVICE_NAME in .env
python -m app.audio.microphone       # record 5 s to check levels
python -m app.audio.chime            # play the wake chime
python -m app.audio.listener         # wake word -> record -> transcribe (no answer)
python -m app.stt                    # re-transcribe the newest saved command
python -m app.llm "What is RAG?"     # one question to the brain, printed
python -m app.tts "Hello there"      # hear the voice (add --piper for the offline one)
python -m app.tools.weather Chennai 1  # the weather tool: city, days ahead
python scripts/compare_stt.py        # Groq vs local Whisper on every saved command
uvicorn app.main:app --port 8765     # API server (health check at /api/health)
```

Every command is saved to `data/recordings/` and its transcript appended to
`logs/transcripts.log`, so accuracy can be reviewed afterwards.

## Talking to Jarvis

```
"Hey Jarvis" -> chime -> "What's the weather in Chennai tomorrow?"
             -> Jarvis answers out loud -> chime -> "And the day after?"   (no wake word needed)
             -> 5 s of silence -> back to waiting for "Hey Jarvis"
```

- **Follow-up window.** After each answer Jarvis listens for `FOLLOW_UP_SECONDS` (5 s) without
  the wake word, so a conversation flows. It remembers the last few exchanges, so "and the day
  after?" works; the memory clears after 5 quiet minutes.
- **Interrupt.** Say "Hey Jarvis" while it is talking: it stops at once and listens.
- **Say the wake word twice?** "Hey Jarvis... Hey Jarvis" just re-arms the chime instead of
  giving up.
- **Honest about limits.** Until the agents arrive (Phase 4), Jarvis says it can't open apps or
  search the web rather than pretending it did.

How one turn runs, and why it feels quick:

```
mic loop (main thread)                       worker thread
  wake word, record, endpoint  ── audio ──►  STT (Groq Whisper, ~0.4 s)
  keeps listening for                         LLM (gpt-oss-120b on Groq, ~0.4-1 s; tools if needed)
  "Hey Jarvis" to interrupt                   TTS sentence 1 ─► play ─┐  sentence 2 is synthesized
                                              TTS sentence 2 ─► queue ┘  while sentence 1 plays
```

## LLM and tools

The brain is any OpenAI-compatible chat API, so Groq and Gemini share one client, one tool
format and one error policy.

| | Groq `openai/gpt-oss-120b` | Gemini `gemini-flash-latest` |
|---|---|---|
| Role | default | automatic fallback (if `GEMINI_API_KEY` is set) |
| Measured reply time | ~0.4 s; ~1 s with a tool call | not measured yet |

Groq retired Llama 3.3 70B on its free tier in August 2026; `openai/gpt-oss-120b` is its
recommended replacement and supports tool calling. When Groq retires a model, the error says
so and names the setting to change (`LLM_GROQ_MODEL`), and Groq is skipped for the session.

Tools are plain Python functions with a JSON schema (`app/tools/`), so Phase 4's LangGraph
agents can reuse them. Today there is one: **`get_weather`** (Open-Meteo, free, no key). A tool
that fails returns the error as text to the model, which tells you, instead of crashing the turn.

## Voice

| | Edge TTS `en-IN-NeerjaNeural` | Piper `en_US-lessac-medium` |
|---|---|---|
| Role | default (Indian-English voice) | offline fallback |
| Time per sentence (measured) | ~0.9-1.5 s | ~0.2 s |
| Needs internet | yes | no |

Replies are cleaned for speech (no markdown, URLs read as "the link", "31°C" as
"31 degrees Celsius") and spoken one sentence at a time. Output goes to the Windows default
speaker, or to `OUTPUT_DEVICE_NAME`.

## Speech-to-text

Accuracy on Indian-English speech is the priority, so Nexa uses Whisper **large-v3** on
Groq's free API, with **faster-whisper** on the CPU as an offline fallback.

| | Groq `whisper-large-v3` | Local `faster-whisper small` |
|---|---|---|
| Latency (measured, 3-5 s commands) | ~0.3 s | ~1.5-2 s |
| Works offline | no | yes |
| Cost | free tier | free |

How it stays reliable:
- **Fallback with cooldown.** If Groq times out, rate-limits or is down, local Whisper answers
  and Groq is skipped for a while, so an outage costs one slow command, not every command.
  A rejected API key disables Groq for the session.
- **Short retries only.** A 5xx or dropped connection is retried once after 0.5 s; a rate
  limit only if Groq's Retry-After is 2 s or less. Timeouts are not retried.
- **Never crashes the loop.** Every engine failure, even a garbled reply from a proxy,
  becomes a fallback, and the API key is scrubbed from every error message.
- **No invented words.** Whisper makes up phrases ("Thank you.") from noise. A recording
  only counts as a command after 0.25 s of speech (Silero VAD), and a transcript that just
  repeats the spelling prompt is dropped.
- **Spelling prompt.** Agent names and tech terms (Tyrion, LangGraph, Chennai) are passed
  to Whisper as a hint via `STT_PROMPT`.
- **Repeated wake word removed.** "Hey Jarvis, open Chrome" becomes "Open Chrome".

### Measuring accuracy

```powershell
python scripts/compare_stt.py --init   # creates data/eval/expected.csv
# type what you really said for each file, then:
python scripts/compare_stt.py          # word error rate (WER) per engine
```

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
  api/        FastAPI routes
  assistant/  the conversation: loop (state machine), one turn (responder), brain (LLM + tools)
  audio/      microphone, wake word, VAD, endpointing, player, chime, recordings
  core/       settings, logging, the shared HTTP client and fallback chain
  llm/        chat models: one OpenAI-compatible client for Groq and Gemini, fallback
  stt/        speech-to-text: Groq and local engines, fallback chain, cleanup, WER
  tools/      tools the LLM can call (weather)
  tts/        text-to-speech: Edge and Piper voices, fallback, text cleanup
scripts/    one-off tools (model download, STT comparison)
tests/      unit tests
```

## Roadmap

- [x] **Phase 1:** project structure, config, tooling
- [x] **Phase 2:** wake word → record → STT (Groq + local fallback)
- [x] **Phase 3:** text-to-speech, then STT → LLM → TTS chat, weather tool, follow-ups, barge-in
- [ ] **Phase 4:** LangGraph router + Hodor and Sam
- [ ] **Phase 5:** Arya, Varys, Tyrion
- [ ] **Phase 6:** Bran with scheduling and notifications
- [ ] **Phase 7:** FastAPI + React dashboard
- [ ] **Phase 8:** architecture diagram, demo video

## License

<!-- TODO: choose a license (MIT is common for portfolio projects) -->
