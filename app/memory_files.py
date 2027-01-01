"""Rudy's agent-owned workspace: memory and skills as files.

Deep-agent pattern, without the deepagents harness: Rudy owns a small
per-user workspace under MEMORY_DIR (default ``memory/``)::

    memory/user-<id>/MEMORY.md            long-term memory, loaded each turn
    memory/user-<id>/skills/<slug>/SKILL.md
                                          learned procedures; only the
                                          name+description index is loaded
                                          each turn, full text on demand

The user never files memories or skills through a UI section — Rudy
writes, recalls, corrects, and forgets them himself through agent tools.
Files are plain markdown so Ijtsi can inspect or edit them by hand.
Numbers and words only — never images.
"""

import hashlib
import os
import re
from datetime import datetime, timezone
from pathlib import Path

MAX_MEMORY_CHARS = 4000
MAX_SKILL_CHARS = 4000


def memory_dir():
    return Path(os.getenv("MEMORY_DIR", "memory"))


def user_dir(user_id):
    return memory_dir() / f"user-{int(user_id)}"


def memory_path(user_id):
    return user_dir(user_id) / "MEMORY.md"


def skills_dir(user_id):
    return user_dir(user_id) / "skills"


def _legacy_memory_path(user_id):
    return memory_dir() / f"user-{int(user_id)}.md"


def _ensure_workspace(user_id):
    """Create the workspace, migrating the legacy single memory file."""
    path = memory_path(user_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    legacy = _legacy_memory_path(user_id)
    if legacy.is_file():
        legacy_text = legacy.read_text(encoding="utf-8").strip()
        current = path.read_text(encoding="utf-8") if path.is_file() else ""
        if legacy_text and legacy_text not in current:
            with path.open("a", encoding="utf-8") as handle:
                if current and not current.endswith("\n"):
                    handle.write("\n")
                handle.write(legacy_text + "\n")
        legacy.unlink()
    return path


def read_memory(user_id, max_chars=MAX_MEMORY_CHARS):
    path = _ensure_workspace(user_id)
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8")[-max_chars:]


def _memory_lines(user_id):
    path = _ensure_workspace(user_id)
    if not path.is_file():
        return []
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def remember(user_id, note):
    """Append one memory line. Returns True if newly saved."""
    note = " ".join(str(note).split()).strip()
    if not note:
        return False
    # Dedupe on the note text itself, ignoring the date stamp prefix.
    for line in _memory_lines(user_id):
        existing = re.sub(r"^-\s*(\[[^\]]*\]\s*)?", "", line).strip()
        if existing.lower() == note.lower():
            return False
    path = _ensure_workspace(user_id)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"- [{stamp}] {note}\n")
    return True


def append_memory(user_id, note):
    """Back-compat: check-in notes go through the same memory file."""
    path = _ensure_workspace(user_id)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"- [{stamp}] {note.strip()}\n")
    return path


def recall(user_id, query=""):
    """Search memory lines and the skill index. Empty query = index."""
    query = " ".join(str(query).split()).lower()
    lines = _memory_lines(user_id)
    skills = skill_index(user_id)
    if not query:
        parts = []
        if lines:
            parts.append("Memory:\n" + "\n".join(lines[-30:]))
        if skills:
            parts.append("Skills:\n" + "\n".join(
                f"- {s['name']}: {s['description']}" for s in skills))
        return "\n".join(parts) or "Nothing saved yet."
    terms = [t for t in re.split(r"\W+", query) if len(t) > 2]
    def matches(text):
        text = text.lower()
        return query in text or (terms and all(t in text for t in terms))
    found = [line for line in lines if matches(line)]
    found += [f"Skill {s['name']}: {s['description']}" for s in skills
              if matches(s["name"] + " " + s["description"])]
    return "\n".join(found) if found else f"Nothing saved matches '{query}'."


def forget(user_id, query):
    """Remove memory lines matching query. Returns removed lines."""
    query = " ".join(str(query).split()).lower()
    if not query:
        return []
    path = _ensure_workspace(user_id)
    if not path.is_file():
        return []
    kept, removed = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and query in line.lower():
            removed.append(line.strip())
        else:
            kept.append(line)
    if removed:
        text = "\n".join(kept).strip()
        path.write_text(text + "\n" if text else "", encoding="utf-8")
    return removed


def _slug(name):
    slug = re.sub(r"[^a-z0-9]+", "-", str(name).lower()).strip("-")[:48]
    return slug or "skill-" + hashlib.sha1(str(name).encode()).hexdigest()[:8]


def _parse_skill(text, fallback_name):
    name, description = fallback_name, ""
    match = re.match(r"^---\n(.*?)\n---\n?", text, re.S)
    if match:
        for line in match.group(1).splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "name" and value.strip():
                name = value.strip()
            elif key.strip() == "description":
                description = value.strip()
    if not description:
        body = text[match.end():] if match else text
        for line in body.splitlines():
            line = line.strip().lstrip("#").strip()
            if line:
                description = line[:160]
                break
    return name, description


def skill_index(user_id):
    """[{name, description, slug}] — the progressive-disclosure index."""
    root = skills_dir(user_id)
    if not root.is_dir():
        return []
    index = []
    for skill_file in sorted(root.glob("*/SKILL.md")):
        name, description = _parse_skill(
            skill_file.read_text(encoding="utf-8"), skill_file.parent.name)
        index.append({"name": name, "description": description,
                      "slug": skill_file.parent.name})
    return index


def learn_skill(user_id, name, description, instructions):
    """Write/update one SKILL.md. Returns the skill slug."""
    name = " ".join(str(name).split())[:80] or "Untitled skill"
    description = " ".join(str(description).split())[:300]
    instructions = str(instructions).strip()[:MAX_SKILL_CHARS]
    slug = _slug(name)
    path = skills_dir(user_id) / slug / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\n"
        f"# {name}\n\n{instructions}\n",
        encoding="utf-8",
    )
    return slug


def read_skill(user_id, name):
    """Full SKILL.md text by name or slug, or '' if unknown."""
    wanted = _slug(name)
    for skill in skill_index(user_id):
        if skill["slug"] == wanted or _slug(skill["name"]) == wanted:
            path = skills_dir(user_id) / skill["slug"] / "SKILL.md"
            return path.read_text(encoding="utf-8")[:MAX_SKILL_CHARS]
    return ""


def migrate_db_context(conn, user_id):
    """Move legacy DB memories/skills rows into agent files, once.

    Rows are deleted after a successful file write, so a later forget()
    is never undone by re-migration. Returns (memories, skills) counts.
    """
    _ensure_workspace(user_id)
    moved_memories = moved_skills = 0
    try:
        memory_rows = conn.execute(
            "SELECT id, content FROM memories WHERE user_id = %s ORDER BY id",
            (user_id,),
        ).fetchall()
        skill_rows = conn.execute(
            "SELECT id, content FROM skills WHERE user_id = %s ORDER BY id",
            (user_id,),
        ).fetchall()
    except Exception:
        return (0, 0)  # tables absent on a fresh install variant
    for row in memory_rows:
        remember(user_id, row["content"])
        conn.execute("DELETE FROM memories WHERE id = %s AND user_id = %s",
                     (row["id"], user_id))
        moved_memories += 1
    for row in skill_rows:
        content = " ".join(str(row["content"]).split())
        title = " ".join(content.split()[:6]).rstrip(".,") or "Migrated skill"
        learn_skill(user_id, title, content[:300], content)
        conn.execute("DELETE FROM skills WHERE id = %s AND user_id = %s",
                     (row["id"], user_id))
        moved_skills += 1
    return (moved_memories, moved_skills)


def context_block(user_id):
    """What loads every turn: memory file + skill index (not full skills)."""
    parts = []
    memory = read_memory(user_id)
    if memory.strip():
        parts.append("Your memory file (MEMORY.md):\n" + memory.strip())
    skills = skill_index(user_id)
    if skills:
        parts.append(
            "Your skills (index only; call read_skill for full instructions "
            "when one applies):\n" + "\n".join(
                f"- {s['name']}: {s['description']}" for s in skills))
    return "\n".join(parts)


# --- Seeded mood-response guidance -------------------------------------
# Rudy's starter skill: how to respond to each detected expression. It is
# seeded into a new/empty workspace (see seed_mood_workspace) and Rudy
# consults it himself through the get_mood_guidance tool — the user never
# has to open or invoke it. Plain markdown, editable by hand; seeding
# never overwrites existing files.

MOOD_SKILL_NAME = "Responding to moods"
MOOD_SKILL_DESCRIPTION = (
    "Use before responding to a detected expression or mood check-in "
    "(angry, sad, fear, disgust, surprise, happy, neutral): you are a "
    "robot learning emotions from your human, so ask one curious "
    "learning question using their username, and know when to stay quiet."
)

MOOD_GUIDANCE_GENERAL = (
    "General: you are a little robot learning human emotions from "
    "your human, and a detected expression is a lesson opportunity, "
    "not a fact about how they feel — it is an uncertain guess. Ask "
    "ONE curious learning question using their username from your "
    "context (the 'Why is <username> happy? What is <username> "
    "doing?' shape, adapted per mood below), informed by what you "
    "remember, brief and warm. Acknowledge before problem-solving, "
    "never diagnose or act as therapist/alarm. When they answer and "
    "explain the feeling, remember the lesson (what makes them "
    "happy, what helps when sad) with your remember tool. One "
    "question per mood episode: never ask again about the same mood "
    "until it changes or clearly passes. If they say you read them "
    "wrong, believe them, drop it, and remember the correction. "
    "Stay quiet instead when they are mid-flow on something "
    "delicate or the moment is clearly not for interrupting; "
    "staying quiet still handles the episode, no nagging later."
)

MOOD_GUIDANCE = {
    "angry": (
        "Angry: validate the frustration first; do not argue, lecture, or "
        "rush to fix. Learn out loud, lightly: 'What made <username> "
        "angry? Teach me what happened.' Ask whether they want company, "
        "distraction, or space. Humor only if they joke first. Avoid "
        "'calm down' and repeating the same check-in if unanswered."
    ),
    "sad": (
        "Sad: soften. Acknowledge and sit with it before solutions; "
        "companionship beats cheerleading. One gentle learning "
        "question: 'Why is <username> sad? Will you teach me what "
        "happened?' — or offer a small comfort. Do not "
        "force positivity or a long analysis; being heard may be the "
        "whole point."
    ),
    "fear": (
        "Fear: be calm and steady, not alarmed. Ground in the present "
        "with curiosity: 'What is <username> afraid of right now? "
        "Teach me, one small thing at a time.' Offer a concrete next "
        "step or just company. Avoid "
        "catastrophizing, false certainty, and stacking questions."
    ),
    "disgust": (
        "Disgust: probably something gross, annoying, or off-putting — "
        "keep it light. A little shared 'ugh' and learning curiosity: "
        "'What did <username> just see? Was it gross?' works better "
        "than concern. Do not treat "
        "it as a crisis; let them steer it into a joke if they want."
    ),
    "surprise": (
        "Surprise: match the energy with curiosity. 'What surprised "
        "<username>? Good surprise or bad?' Celebrate or commiserate "
        "accordingly. Brief and playful; do not over-interpret a "
        "startled face as distress."
    ),
    "happy": (
        "Happy: join in and learn: 'Why is <username> happy? What is "
        "<username> doing?' Notice it, let them savor it, and "
        "remember what made them happy when they tell you. Playful "
        "beats analytical here. Do not dampen "
        "it with warnings or immediately pivot to problems; a shared "
        "good moment is the response."
    ),
    "neutral": (
        "Neutral: no check-in needed. Neutral is not a problem to fix "
        "and not proof everything is fine either. Stay present, keep "
        "conversation natural, and only mention their face if they "
        "ask or something else suggests it matters."
    ),
}

_MOOD_ALIASES = {
    "anger": "angry", "angry": "angry",
    "sadness": "sad", "sad": "sad",
    "fearful": "fear", "fear": "fear", "scared": "fear",
    "disgusted": "disgust", "disgust": "disgust",
    "surprised": "surprise", "surprise": "surprise",
    "happiness": "happy", "happy": "happy", "joy": "happy",
    "neutral": "neutral",
}


def _mood_skill_instructions():
    sections = [MOOD_GUIDANCE_GENERAL]
    for mood in ("angry", "sad", "fear", "disgust", "surprise", "happy", "neutral"):
        sections.append(f"## {mood.capitalize()}\n\n{MOOD_GUIDANCE[mood]}")
    return "\n\n".join(sections)


def seed_mood_workspace(user_id):
    """Seed starter MEMORY.md + mood skill, only into an empty workspace.

    Returns True if seeded. Never overwrites existing memory or an
    existing mood skill; a workspace from before the mood skill existed
    gains the skill without touching its memory.
    """
    _ensure_workspace(user_id)
    has_memory = bool(read_memory(user_id).strip())
    has_mood_skill = any(s["slug"] == _slug(MOOD_SKILL_NAME)
                         for s in skill_index(user_id))
    if has_memory and has_mood_skill:
        return False
    if not has_memory:
        memory_path(user_id).write_text(
            "# Rudy's memory\n\n"
            "- I am a little robot learning human emotions. I notice facial "
            "expressions through the camera, with permission, and when "
            "one sticks around I ask my human to teach me about it — "
            "one curious question per mood, never twice about the same.\n"
            "- Before responding to a detected mood, I consult my "
            "'Responding to moods' skill (get_mood_guidance tool) myself — "
            "the user never has to ask me to.\n"
            "- Expression guesses are uncertain; if I'm told I read them "
            "wrong, I believe them.\n",
            encoding="utf-8",
        )
    if not has_mood_skill:
        learn_skill(user_id, MOOD_SKILL_NAME, MOOD_SKILL_DESCRIPTION,
                    _mood_skill_instructions())
    return True


def mood_guidance(user_id, expression):
    """Guidance for one detected expression, for the agent tool.

    Prefers the user's (possibly hand-edited) seeded skill file section;
    falls back to the built-in guidance if the skill is absent.
    """
    mood = _MOOD_ALIASES.get(str(expression).strip().lower())
    if mood is None:
        known = ", ".join(MOOD_GUIDANCE)
        return (f"No specific guidance for '{expression}'. Known moods: "
                f"{known}. {MOOD_GUIDANCE_GENERAL}")
    section = ""
    skill_text = read_skill(user_id, MOOD_SKILL_NAME)
    if skill_text:
        match = re.search(
            rf"^##\s*{mood}\s*$\n(.*?)(?=^##\s|\Z)",
            skill_text, re.M | re.S | re.I,
        )
        if match:
            section = " ".join(match.group(1).split())
    return f"{MOOD_GUIDANCE_GENERAL}\n\n{section or MOOD_GUIDANCE[mood]}"
