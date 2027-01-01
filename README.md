# Rudy

Rudy is a local, opt-in expression check-in companion. He watches one
person's facial expressions through their webcam, and when an expression
holds long enough he checks in — not with a generic "are you okay?", but
with an informed question based on what he remembers.

This README is the spec, from the design interview with Ijtsi (2027-01-01).
The original skeleton (FastAPI + YOLO classifier + LangGraph + Postgres +
Docker) is the base (vision has since moved to the ONNX ensemble below); everything below is the agreed POC shape.

## Spec

- **One person.** Rudy tracks Ijtsi's own expressions. No multi-face
  identity tracking in the POC.
- **Local first, everything local for the POC.** Webcam, vision, database,
  memory files, and the web page all run on her machine. No Docker for the
  beginning. The single cloud call is the OpenAI API when Rudy responds.
- **Vision pipeline.** Face-first ONNX ensemble (below): YuNet finds and
  landmark-aligns the face, then two classifiers trained on real color
  faces (AffectNet + RAF-DB) vote, returning the full 7-class
  probability vector. The browser captures a 512px-wide frame every
  ~400ms (busy-guarded, so cadence adapts to inference speed) and the
  overlay/pet follow an EMA of that vector immediately — no label
  hysteresis lag. The whole frame is never classified, and no face
  means no guess. Every read appends to a rolling 120s multiclass
  timeline (in memory, numbers only; `GET /api/timeline` exports CSV).
- **Triggers.** Several basic expressions can trigger a check-in
  (default: anger, sad, fear, disgust, surprise, happy — plus label
  variants), configurable via `TRIGGER_EXPRESSIONS`. Triggering is
  probability-mass scoring over an EMA of the full vector: EMA at/above
  `EXPRESSION_THRESHOLD` (default 0.5) accumulating `TRIGGER_SCORE`
  (default 0.85 probability-seconds) over at least
  `TRIGGER_MIN_SECONDS` (default 1.2) — a strong expression asks in
  ~1.2s, a borderline one in ~2s, one flickery frame never does.
  A trigger is a candidate, not a command: it freezes a moment
  snapshot (probabilities + timeline metrics, no photo stored), the
  camera keeps recording while the agent thinks in the background,
  and Rudy consults `get_expression_timeline` (durations, streak,
  transitions, volatility, CSV) plus conversation context to decide
  respond vs `stay_quiet`. One check-in per mood episode, no double text: once Rudy
  has asked about a mood (or decided to stay quiet), that same mood
  continuing never triggers again, however long it lasts. He asks
  again only when the expression changes to a different sustained
  mood. Sustained neutral / no-face / below-threshold reads
  (`TRIGGER_EPISODE_RESET_SECONDS`, default 30) or a long camera gap
  end the episode, so the same mood later is fresh. Aliases are one
  mood (anger=angry, happy=happiness). Episode state is in-memory, so
  restarting the app resets it. A manual "Check expression now"
  snapshot is immediate for a new/changed mood and also respects the
  no-double-text rule. (`TRIGGER_COOLDOWN_SECONDS` is still accepted
  but no longer gates check-ins; the episode rule replaces it.)
- **The agent.** Rudy is a LangGraph agent with persistent memory via
  checkpoints and a database, following the deep-agent pattern (agent-owned
  memory + skills as files) in plain LangGraph — the `deepagents` harness
  itself was evaluated and not adopted: it brings a general filesystem /
  shell / subagent tool suite that is heavier and broader than a local
  companion needs, and harder to mock in tests. On a trigger Rudy — a
  little robot learning human emotions — checks his memory and asks
  one curious learning question using your username ("Why is ixi
  happy? What is ixi doing?"), then remembers your answer as a
  lesson. Your username and user id are passed in his context every
  turn. Memory consists of:
  - chat history and the mood track (`mood_events`) in the database,
  - Rudy's own workspace files, which he manages himself through tools
    (there is no memories/skills section in the UI — you just talk):
    - `memory/user-<id>/MEMORY.md` — long-term memory, loaded each turn,
    - `memory/user-<id>/skills/<slug>/SKILL.md` — learned procedures for
      how to help; only the name+description index loads each turn, and
      Rudy reads the full skill on demand (progressive disclosure).
  - Legacy database `memories`/`skills` rows and the old single
    `memory/user-<id>.md` file migrate into the workspace on first run
    (moved, not copied). The files are plain markdown: inspect or edit
    them by hand any time.
- **Seeded user + mood guidance.** On startup Rudy seeds the local POC
  user `ixi`/`123` if absent (override `SEED_USERNAME`/`SEED_PASSWORD`,
  disable with `SEED_USER=false`; local only — change/remove before any
  non-local use) and, into an empty workspace only, a starter
  `MEMORY.md` plus a `Responding to moods` skill: how to respond to
  each detected expression (angry, sad, fear, disgust, surprise, happy,
  neutral — one curious learning question per mood using your
  username, not a therapist/alarm, uncertainty, when to stay quiet). Seeding never
  overwrites existing files. The guidance is a tool for Rudy, not the
  user: his system prompt tells him to call `get_mood_guidance` himself
  before responding to a mood check-in.
- **Agent tools.** While chatting Rudy can run the expression classifier
  on the current camera frame (`check_expression`), save facts
  (`remember`), search his files (`recall`), remove memories (`forget`),
  save a recurring way you like things done (`learn_skill`), and read a
  skill's full instructions (`read_skill`). Small in-chat notices
  ("Remembered: …", "Learned a skill: …") show what he filed. On a
  trigger he may skip the check-in (`stay_quiet`) when the timing is bad.
- **Persona.** Rudy is a warm, playful little robot learning emotions
  from his human. He openly knows he
  watches expressions. He is not a therapist and not an alarm. Expression
  predictions are uncertain and are not a diagnosis; he never claims to
  know what the user feels.
- **Chat surface.** A local React page (Vite, in `frontend/`): live camera
  view with expression label + confidence, and chat with Rudy side by side.
  A no-build fallback page (`app/static/index.html`) with the same behavior
  is served if the React build is absent.
- **Privacy: numbers only.** Frames are analyzed locally and discarded.
  No face images are ever saved to disk or sent to OpenAI. Stored data is
  expression labels, confidences, timestamps, chat, and memory notes.
  Chat history, saved context, mood summaries, and the triggering
  expression are sent to OpenAI when Rudy responds. While the camera is
  live, each chat message also carries one frame to the local backend; it
  stays in memory for that request, is classified only if Rudy decides to
  look, and only the resulting label goes to OpenAI.
- **Camera sources.** v1 is the browser webcam (`getUserMedia`). The
  camera source is a swappable module (`app/camera.py`): a future
  server-side source (RTSP camera, or the Z-IOT camera via a local
  receiver — stock Z-IOT firmware does not expose RTSP) can feed the same
  detector + trigger pipeline without changing the rest of the app.

## Run locally (POC, no Docker)

Requirements: Python 3.12+, Node 18+ (only to build the React page),
and an OpenAI API key. Expression model weights download automatically
at startup (below) — no manual model hunting.

```bash
cp .env.example .env        # set OPENAI_API_KEY; SQLite is the default DB
python3 -m venv .venv
.venv/bin/pip install .     # or: uv sync, if you use uv
cd frontend && npm install && npm run build && cd ..
.venv/bin/uvicorn app.main:app --env-file .env --host 127.0.0.1 --port 8000
```

Open <http://localhost:8000> and sign in as the seeded local user
**`ixi` / `123`** (created automatically on first startup if absent;
passwords need only 3+ characters for now), or register another
account. Then start watching. Camera access
requires localhost or HTTPS. Data lives in `rudy.db` (SQLite, including
LangGraph checkpoints) and `memory/` (Rudy's agent workspace:
`user-<id>/MEMORY.md` plus `user-<id>/skills/*/SKILL.md`); both are
git-ignored. Delete them to start fresh.

Frontend development instead of building: `cd frontend && npm run dev`
(Vite proxies `/api` to the backend on port 8000).

## Expression recognition

**Root cause of the old "everything is happy" bug:** the first model was
a YOLO11s classifier trained on FER2013 — tight, grayscale 48px face
crops — fed the whole downscaled color webcam frame. The face was small,
background and clothing dominated, and the input distribution matched
nothing in training, so sad, angry and happy all read as "happy". No
credible downloadable YOLO-cls weights trained on real color faces
(AffectNet/RAF-DB) exist, so Rudy went directly to the higher path
instead of incrementally patching FER2013:

1. **YuNet** face detector (OpenCV Zoo, MIT, 0.2 MB) finds the largest
   face + 5 landmarks. No face → `no_face`, confidence 0, nothing
   recorded, no check-in. The whole frame is never classified.
2. **HSEmotion EfficientNet-B2** (`enet_b2_7`, 30.8 MB; Apache-2.0 code,
   trained on AffectNet — AffectNet's own terms apply to its data):
   260x260 color crop with margin. This model family reports ~65%
   AffectNet-7 accuracy (AffectNet is hard; 100% would be a red flag).
3. **OpenCV Zoo MobileFaceNet** (Apache-2.0, 4.8 MB; Progressive Teacher,
   trained on RAF-DB, 88.27% reported RAF-DB accuracy): 112x112
   landmark-aligned crop.
4. Probabilities are averaged (`ENET_WEIGHT`, default 0.5), each model
   also sees a horizontal flip, and the API/UI expose the **top-3**
   (`sad 42% · angry 31% · neutral 15%` under the label) so recognition
   can be debugged live instead of guessed at.

Classes: angry, disgust, fear, happy, neutral, sad, surprise. Models run
as ONNX through OpenCV DNN on CPU — no torch/ultralytics anymore.

**Startup downloads them for you** (~36 MB total, pinned URLs + SHA256
verified, saved git-ignored under `models/`; see
`app/model_download.py`). The download runs as an initial step when the
app starts, with progress in the logs; it is idempotent, and a corrupt
file is quarantined aside and re-downloaded. If you are offline the app
still starts — chat works, expression analysis retries on first use and
returns a clear 503 until weights exist; predictions are never faked.
Explicit fetch: `python scripts/download_model.py`. Opt out with
`AUTO_DOWNLOAD_MODEL=false` (then place the three files in `MODELS_DIR`
yourself). Model status: `GET /api/health`.

**Getting good reads:** face centered and reasonably large in frame,
even frontal light (backlight kills expression detail), look at the
camera. The top-3 line is the calibration tool: if sad shows as
`neutral 45% · sad 40%`, lower `EXPRESSION_THRESHOLD` (default 0.5) or
raise `ENET_WEIGHT`; if the face flickers in/out, lower
`FACE_SCORE_THRESHOLD` (default 0.6). Predictions describe how an
expression looks, not how Ijtsi feels — fear/disgust remain the hardest
classes in every published model.

## Configuration

See `.env.example`. Key variables: `OPENAI_API_KEY`, `OPENAI_MODEL`,
`DATABASE_URL` (SQLite default; `postgresql://...` also supported),
`MODELS_DIR`, `AUTO_DOWNLOAD_MODEL`, `FACE_SCORE_THRESHOLD`,
`FACE_CROP_MARGIN`, `ENET_WEIGHT`, `TRIGGER_EXPRESSIONS`, `EXPRESSION_THRESHOLD`,
`TRIGGER_MIN_SECONDS`, `TRIGGER_SCORE`, `TRIGGER_EPISODE_RESET_SECONDS`,
`TIMELINE_WINDOW_SECONDS`, `DETECTOR_TTA`, `ENET_INPUT_SIZE`, `MEMORY_DIR`,
`COOKIE_SECURE`, `SEED_USERNAME`, `SEED_PASSWORD`, `SEED_USER`.

## Optional: Docker Compose + Postgres

The original Compose setup remains for later: it runs the app with
PostgreSQL (checkpoints via `PostgresSaver`). Set `OPENAI_API_KEY` and a
strong, URL-safe `POSTGRES_PASSWORD` in `.env`, then
`docker compose up --build` (models auto-download into `./models`;
Rudy's memory persists in `./memory`). Note the React frontend is not built
into the image yet; the fallback page is served. This path is not the POC
default and is less tested than the local SQLite path.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests
```

Tests mock the classifier and OpenAI; they cover trigger hold/mood-episode no-double-text/
several expressions/threshold, mood-event writes and summary, agent-owned
memory/skill files and tools, legacy DB/file migration, SQLite
initialization, and the API endpoints. No database
server, API key, camera, or model weights are required.

## Security notes

Local POC only. Before any public deployment: HTTPS, `COOKIE_SECURE=true`,
rate limiting, stronger authentication/operational controls, and
protection of database credentials and memory files. Never commit `.env`,
model weights, `rudy.db`, or `memory/`.
