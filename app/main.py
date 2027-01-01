import base64
import hashlib
import hmac
import logging
import os
import re
import secrets
from datetime import datetime, timedelta, timezone
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app import agent, db, detector, memory_files, model_download
from app.trigger import TriggerTracker, threshold as trigger_threshold

logger = logging.getLogger(__name__)

# Per-user hold/cooldown state for continuous webcam analysis.
_trackers = {}
import threading
_trackers_lock = threading.Lock()


def tracker_for(user_id):
    with _trackers_lock:
        if user_id not in _trackers:
            _trackers[user_id] = TriggerTracker()
        return _trackers[user_id]


@asynccontextmanager
async def lifespan(app):
    # Validate (and clamp-log) the same threshold the tracker will use.
    trigger_threshold()
    db.initialize()
    seed_default_user()
    # Initial step: fetch expression models now, not on first frame, so
    # the first read is fast and setup problems surface in the logs.
    # Never blocks startup on failure: offline still gets a working chat.
    app.state.model_status = await run_in_threadpool(
        model_download.download_models_at_startup)
    yield


app = FastAPI(lifespan=lifespan)
MAX_IMAGE_BYTES = 5 * 1024 * 1024


class Credentials(BaseModel):
    username: str = Field(min_length=3, max_length=32, pattern=r"^[a-zA-Z0-9_]+$")
    # Local POC only: 3-character minimum for now. Raise this (and the
    # frontend hint) before Rudy is reachable by anyone else.
    password: str = Field(min_length=3, max_length=128)


class TextInput(BaseModel):
    content: str = Field(min_length=1, max_length=2000)


class ChatInput(TextInput):
    # Current camera frame (base64 JPEG), held in memory for this request only.
    frame: str | None = Field(default=None, max_length=MAX_IMAGE_BYTES * 4 // 3 + 4)




def password_hash(password, salt=None):
    salt = salt or secrets.token_hex(16)
    digest = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=16384, r=8, p=1)
    return f"{salt}:{digest.hex()}"


def seed_default_user():
    """Create the local POC user (default ixi / 123) if absent, and seed
    Rudy's mood-guidance memory/skill into their empty workspace.

    Idempotent and non-destructive: an existing user keeps their current
    password, and a non-empty memory workspace is never overwritten.
    Local only — override with SEED_USERNAME/SEED_PASSWORD, or disable
    with SEED_USER=false, and remove/change before any non-local use.
    Returns the user id, or None if seeding is disabled.
    """
    if os.getenv("SEED_USER", "true").strip().lower() in ("0", "false", "no", "off"):
        return None
    username = os.getenv("SEED_USERNAME", "ixi").strip()
    password = os.getenv("SEED_PASSWORD", "123")
    if not re.fullmatch(r"[a-zA-Z0-9_]{3,32}", username) or not 3 <= len(password) <= 128:
        logger.warning("SEED_USERNAME/SEED_PASSWORD invalid; skipping seed user")
        return None
    with db.connect() as conn:
        user = conn.execute(
            "INSERT INTO users (username, password_hash) VALUES (%s, %s) "
            "ON CONFLICT (username) DO NOTHING RETURNING id",
            (username, password_hash(password)),
        ).fetchone()
        if not user:
            user = conn.execute(
                "SELECT id FROM users WHERE username = %s", (username,)
            ).fetchone()
    memory_files.seed_mood_workspace(user["id"])
    return user["id"]


def authenticate(request: Request):
    token = request.cookies.get("session", "")
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    with db.connect() as conn:
        user = conn.execute(
            "SELECT user_id FROM sessions WHERE token_hash = %s AND expires_at > %s",
            (token_hash, datetime.now(timezone.utc).isoformat()),
        ).fetchone()
    if not user:
        raise HTTPException(401, "Please log in")
    return user["user_id"]


def create_session(response, user_id, conn):
    token = secrets.token_urlsafe(32)
    conn.execute(
        "INSERT INTO sessions (token_hash, user_id, expires_at) VALUES (%s, %s, %s)",
        (hashlib.sha256(token.encode()).hexdigest(), user_id,
         (datetime.now(timezone.utc) + timedelta(days=7)).isoformat()),
    )
    response.set_cookie(
        "session", token, httponly=True, samesite="strict",
        secure=os.getenv("COOKIE_SECURE", "false").lower() == "true", max_age=604800,
    )


FRONTEND_DIST = Path(__file__).parent.parent / "frontend" / "dist"


@app.get("/")
def index():
    built = FRONTEND_DIST / "index.html"
    if built.is_file():
        return FileResponse(built)
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/api/health")
def health(request: Request):
    status = getattr(request.app.state, "model_status", None)
    if status is None:
        missing = model_download.missing_models()
        status = {"ready": not missing, "missing": missing,
                  "auto_download": model_download.auto_download_enabled()}
    return {"ok": True, "models": status}


@app.get("/assets/{asset_path:path}")
def frontend_asset(asset_path: str):
    asset = (FRONTEND_DIST / "assets" / asset_path).resolve()
    if FRONTEND_DIST.resolve() in asset.parents and asset.is_file():
        return FileResponse(asset)
    raise HTTPException(404, "Not found")


@app.post("/api/register")
def register(body: Credentials, response: Response):
    with db.connect() as conn:
        user = conn.execute(
            "INSERT INTO users (username, password_hash) VALUES (%s, %s) "
            "ON CONFLICT (username) DO NOTHING RETURNING id",
            (body.username, password_hash(body.password)),
        ).fetchone()
        if not user:
            raise HTTPException(409, "Username already exists")
        create_session(response, user["id"], conn)
    return {"ok": True}


@app.post("/api/login")
def login(body: Credentials, response: Response):
    with db.connect() as conn:
        user = conn.execute(
            "SELECT id, password_hash FROM users WHERE username = %s", (body.username,)
        ).fetchone()
        stored = user["password_hash"] if user else password_hash("invalid-password")
        salt = stored.split(":", 1)[0]
        if not hmac.compare_digest(stored, password_hash(body.password, salt)) or not user:
            raise HTTPException(401, "Invalid username or password")
        create_session(response, user["id"], conn)
    return {"ok": True}


@app.post("/api/logout")
def logout(request: Request, response: Response, user_id=Depends(authenticate)):
    token_hash = hashlib.sha256(request.cookies.get("session", "").encode()).hexdigest()
    with db.connect() as conn:
        conn.execute("DELETE FROM sessions WHERE token_hash = %s AND user_id = %s", (token_hash, user_id))
    response.delete_cookie(
        "session", httponly=True, samesite="strict",
        secure=os.getenv("COOKIE_SECURE", "false").lower() == "true")
    return {"ok": True}


@app.get("/api/messages")
def messages(user_id=Depends(authenticate)):
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT role, content FROM messages WHERE user_id = %s ORDER BY id DESC LIMIT 100",
            (user_id,),
        ).fetchall()
    return list(reversed(rows))


@app.post("/api/chat")
def chat(body: ChatInput, user_id=Depends(authenticate)):
    prompt = body.content.strip()
    if not prompt:
        raise HTTPException(422, "Message cannot be empty")
    try:
        frame = base64.b64decode(body.frame, validate=True) if body.frame else None
        if frame is not None and len(frame) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "Camera frame is too large")
    except ValueError as exc:
        raise HTTPException(422, "Invalid camera frame") from exc
    actions = []
    try:
        with db.connect() as conn:
            reply = agent.run_agent(conn, user_id, prompt=prompt, frame=frame, actions=actions)
    except Exception as exc:
        status = getattr(exc, "status_code", None)
        logger.error(
            "Chat failed: error_type=%s upstream_status=%s",
            type(exc).__name__, status if type(status) is int else "unavailable",
        )
        raise HTTPException(503, "Chat service unavailable") from exc
    return {"response": reply, "actions": actions}


def process_image(data, user_id, manual=False):
    """Analyze one frame. Numbers only are stored; the image is discarded.

    Continuous mode (default): the per-user TriggerTracker requires the
    expression to hold ~5s and enforces a cooldown before Rudy checks in.
    Manual mode (?manual=true): the snapshot button; immediate check-in if
    the expression is a trigger above threshold and cooldown allows.
    """
    try:
        result = detector.detect_detailed(data)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:
        # e.g. model weights missing: chat still works, expression is clear.
        raise HTTPException(503, str(exc)) from exc
    if not result.face_found:
        # No face, no guess: never classify the whole frame, never record
        # a mood event or trigger a check-in from background/clothing.
        # Sustained no-face still counts toward resetting the handled
        # mood episode, so a later same mood can be a fresh episode.
        tracker = tracker_for(user_id)
        with _trackers_lock:
            tracker.observe_no_face()
        return {**result.as_dict(), "triggered": False, "response": ""}
    expression, confidence = result.expression, result.confidence
    tracker = tracker_for(user_id)
    with _trackers_lock:
        triggered = (tracker.manual(expression, confidence) if manual
                     else tracker.observe(expression, confidence))
    reply = ""
    notice = ""
    if triggered:
        try:
            with db.connect() as conn:
                reply = agent.run_agent(conn, user_id, expression=expression)
        except Exception:
            # A failed check-in (e.g. no OpenAI key) must not 503 the
            # expression read, consume the cooldown, or record a
            # check-in that never happened.
            logger.exception("Check-in agent failed; expression read kept")
            triggered = False
            notice = "Rudy noticed, but couldn't check in just now."
            with _trackers_lock:
                tracker.release_cooldown()
    try:
        with db.connect() as conn:
            db.record_mood_event(conn, user_id, expression, confidence, triggered)
    except Exception as exc:
        raise HTTPException(503, "Could not record expression") from exc
    return {**result.as_dict(), "triggered": triggered, "response": reply,
            "notice": notice}


@app.get("/api/mood")
def mood(user_id=Depends(authenticate)):
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT expression, confidence, triggered, created_at FROM mood_events "
            "WHERE user_id = %s ORDER BY id DESC LIMIT 200", (user_id,),
        ).fetchall()
    return [dict(row) for row in reversed(rows)]


@app.post("/api/expression")
async def expression(request: Request, manual: bool = False,
                     user_id=Depends(authenticate)):
    data = bytearray()
    async for chunk in request.stream():
        data.extend(chunk)
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "Image is too large")
    return await run_in_threadpool(process_image, bytes(data), user_id, manual)
