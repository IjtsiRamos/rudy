# Rudy

Rudy is a local, opt-in expression check-in companion. He watches one
person's facial expressions through their webcam, and when an expression
holds long enough he checks in — not with a generic "are you okay?", but
with an informed question based on what he remembers.

This README is the spec, from the design interview with Ijtsi (2027-01-01).
The original skeleton (FastAPI + YOLO classifier + LangGraph + Postgres +
Docker) is the base; everything below is the agreed POC shape.

## Spec

- **One person.** Rudy tracks Ijtsi's own expressions. No multi-face
  identity tracking in the POC.
- **Local first, everything local for the POC.** Webcam, vision, database,
  memory files, and the web page all run on her machine. No Docker for the
  beginning. The single cloud call is the OpenAI API when Rudy responds.
- **Vision pipeline.** YOLO expression classification on webcam frames.
  The browser captures a downscaled frame about once a second (frame
  skipping keeps CPU-only machines sane) and posts it to the local backend.
  CPU-only is the design target: small model, modest frame rate, smoothing
  via the hold rule below.
- **Triggers.** Several basic expressions can trigger a check-in
  (default: anger, sad, fear, disgust, surprise, happy — plus label
  variants), configurable via `TRIGGER_EXPRESSIONS`. An expression must
  hold at or above `EXPRESSION_THRESHOLD` (default 0.6) for
  `TRIGGER_HOLD_SECONDS` (default 5) so one flickery frame never
  interrupts. After a check-in, `TRIGGER_COOLDOWN_SECONDS` (default 300)
  must pass before Rudy may interrupt again. A manual "Check expression
  now" snapshot is also available and respects the cooldown.
- **The agent.** Rudy is a LangGraph agent with persistent memory via
  checkpoints and a database, following the deep-agent pattern (agent-owned
  memory + skills as files) in plain LangGraph — the `deepagents` harness
  itself was evaluated and not adopted: it brings a general filesystem /
  shell / subagent tool suite that is heavier and broader than a local
  companion needs, and harder to mock in tests. On a trigger Rudy checks
  his memory and asks an informed question. Memory consists of:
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
  neutral — acknowledge first, one informed question, not a
  therapist/alarm, uncertainty, when to stay quiet). Seeding never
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
- **Persona.** Rudy is warm, playful, and observant. He openly knows he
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
on first use (below) — no manual model hunting.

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

## Expression model weights

Rudy needs **YOLO classification** weights trained for facial expressions
at `models/expression.pt` (or set `YOLO_MODEL_PATH`). A general
object-detection model will not work, and the classifier receives the
whole (downscaled) camera frame, so framing should match training.

**First run downloads them for you.** If the weights file is missing, the
first expression analysis fetches the pinned default model (below),
verifies its SHA256, and saves it to `models/expression.pt` (git-ignored,
~11 MB). To fetch explicitly during setup instead:
`python scripts/download_model.py`. To opt out (offline, or you supply
your own weights): `AUTO_DOWNLOAD_MODEL=false`. Without weights the app
still runs: chat works, and expression analysis returns a clear 503.
Predictions are never faked.

Default model: `weights/modelA_yolo11s_96.pt` from
[reskyayu/fer2013-yolo11s-ensemble](https://huggingface.co/reskyayu/fer2013-yolo11s-ensemble)
on Hugging Face — a YOLO11s classification checkpoint trained on FER2013
at 96px (one half of a two-model ensemble reporting 70.41% top-1 on the
FER2013 test set; expect somewhat less from this single checkpoint).
Classes: angry, disgust, fear, happy, neutral, sad, surprise — matching
`TRIGGER_EXPRESSIONS` defaults. The publisher states no explicit license
for the weights, and Ultralytics YOLO is AGPL-3.0, so treat this default
as personal-POC only.

Safety note: `.pt` weights are pickle-based and loading them can execute
code. That is why the download is pinned to an exact URL + SHA256 in
`app/model_download.py` and verified before use, and why you should only
ever point `YOLO_MODEL_PATH`/`YOLO_MODEL_URL` at sources you trust.

Replacing the model later:

1. **Train your own** (recommended for label control): fine-tune a small
   YOLO classification model (e.g. `yolo11n-cls`) with Ultralytics on a
   facial-expression dataset such as FER2013 or AffectNet, with class
   names matching `TRIGGER_EXPRESSIONS`. CPU inference with a nano/small
   model at ~1 fps is comfortable. Point `YOLO_MODEL_PATH` at it and set
   `AUTO_DOWNLOAD_MODEL=false` (or `YOLO_MODEL_SHA256` to its hash).
2. **Use another published community model**, checking license and label
   names first; set `YOLO_MODEL_URL` + `YOLO_MODEL_SHA256` to pin it.
3. **Fallback classifier architecture** (future work, not in POC): YOLO
   face detection + a separate emotion classifier (e.g. HSEmotion/FER)
   on the cropped face. This usually beats whole-frame classification
   when the face is small in frame.

Ultralytics is distributed under AGPL-3.0 or a commercial license; review
its licensing before deployment.

## Configuration

See `.env.example`. Key variables: `OPENAI_API_KEY`, `OPENAI_MODEL`,
`DATABASE_URL` (SQLite default; `postgresql://...` also supported),
`YOLO_MODEL_PATH`, `TRIGGER_EXPRESSIONS`, `EXPRESSION_THRESHOLD`,
`TRIGGER_HOLD_SECONDS`, `TRIGGER_COOLDOWN_SECONDS`, `MEMORY_DIR`,
`COOKIE_SECURE`, `SEED_USERNAME`, `SEED_PASSWORD`, `SEED_USER`.

## Optional: Docker Compose + Postgres

The original Compose setup remains for later: it runs the app with
PostgreSQL (checkpoints via `PostgresSaver`). Set `OPENAI_API_KEY` and a
strong, URL-safe `POSTGRES_PASSWORD` in `.env`, put weights in `models/`,
then `docker compose up --build`. Note the React frontend is not built
into the image yet; the fallback page is served. This path is not the POC
default and is less tested than the local SQLite path.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests
```

Tests mock the classifier and OpenAI; they cover trigger hold/cooldown/
several expressions/threshold, mood-event writes and summary, agent-owned
memory/skill files and tools, legacy DB/file migration, SQLite
initialization, and the API endpoints. No database
server, API key, camera, or model weights are required.

## Security notes

Local POC only. Before any public deployment: HTTPS, `COOKIE_SECURE=true`,
rate limiting, stronger authentication/operational controls, and
protection of database credentials and memory files. Never commit `.env`,
model weights, `rudy.db`, or `memory/`.
