import hashlib
import hmac
import os
import re
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app import agent, db, detector


@asynccontextmanager
async def lifespan(app):
    threshold = float(os.getenv("EXPRESSION_THRESHOLD", "0.6"))
    if not 0 <= threshold <= 1:
        raise ValueError("EXPRESSION_THRESHOLD must be between 0 and 1")
    db.initialize()
    yield


app = FastAPI(lifespan=lifespan)
MAX_IMAGE_BYTES = 5 * 1024 * 1024


class Credentials(BaseModel):
    username: str = Field(min_length=3, max_length=32, pattern=r"^[a-zA-Z0-9_]+$")
    password: str = Field(min_length=12, max_length=128)


class TextInput(BaseModel):
    content: str = Field(min_length=1, max_length=2000)


def password_hash(password, salt=None):
    salt = salt or secrets.token_hex(16)
    digest = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=16384, r=8, p=1)
    return f"{salt}:{digest.hex()}"


def authenticate(request: Request):
    token = request.cookies.get("session", "")
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    with db.connect() as conn:
        user = conn.execute(
            "SELECT user_id FROM sessions WHERE token_hash = %s AND expires_at > now()",
            (token_hash,),
        ).fetchone()
    if not user:
        raise HTTPException(401, "Please log in")
    return user["user_id"]


def create_session(response, user_id, conn):
    token = secrets.token_urlsafe(32)
    conn.execute(
        "INSERT INTO sessions (token_hash, user_id, expires_at) VALUES (%s, %s, now() + interval '7 days')",
        (hashlib.sha256(token.encode()).hexdigest(), user_id),
    )
    response.set_cookie(
        "session", token, httponly=True, samesite="strict",
        secure=os.getenv("COOKIE_SECURE", "false").lower() == "true", max_age=604800,
    )


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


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
    response.delete_cookie("session")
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
def chat(body: TextInput, user_id=Depends(authenticate)):
    prompt = body.content.strip()
    if not prompt:
        raise HTTPException(422, "Message cannot be empty")
    try:
        with db.connect() as conn:
            reply = agent.run_agent(conn, user_id, prompt=prompt)
    except Exception as exc:
        raise HTTPException(503, "Chat service unavailable") from exc
    return {"response": reply}


@app.post("/api/context/{kind}")
def add_context(kind: str, body: TextInput, user_id=Depends(authenticate)):
    if kind not in {"memories", "skills"}:
        raise HTTPException(404, "Not found")
    content = body.content.strip()
    if not content:
        raise HTTPException(422, "Content cannot be empty")
    with db.connect() as conn:
        if kind == "memories":
            conn.execute("INSERT INTO memories (user_id, content) VALUES (%s, %s)", (user_id, content))
        else:
            conn.execute("INSERT INTO skills (user_id, content) VALUES (%s, %s)", (user_id, content))
    return {"ok": True}


def process_image(data, user_id):
    try:
        expression, confidence = detector.detect(data)
        with db.connect() as conn:
            threshold = float(os.getenv("EXPRESSION_THRESHOLD", "0.6"))
            reply = agent.run_agent(conn, user_id, expression=expression if confidence >= threshold else "")
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(503, "Expression or chat service unavailable") from exc
    return {"expression": expression, "confidence": confidence, "response": reply}


@app.post("/api/expression")
async def expression(request: Request, user_id=Depends(authenticate)):
    data = bytearray()
    async for chunk in request.stream():
        data.extend(chunk)
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "Image is too large")
    return await run_in_threadpool(process_image, bytes(data), user_id)
