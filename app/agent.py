"""Rudy: a LangGraph agent with persistent, checkpointed memory.

On an expression trigger Rudy checks what he knows — chat history, saved
memories/skills, his own memory file, and the recent mood track — and asks
an informed question instead of a generic check-in.

He has tools: glance at the camera (run the classifier), remember something
the user told him, and stay quiet when a check-in would be badly timed.
"""

import os
from datetime import datetime, timezone
from typing import TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from app import db, detector, memory_files
from app.trigger import trigger_expressions

MAX_TOOL_ROUNDS = 3
MAX_NOTE_CHARS = 500


class AgentState(TypedDict):
    expression: str
    prompt: str
    context: str
    history: list[dict]
    response: str


def route(state: AgentState):
    if state["prompt"] or state["expression"].lower() in trigger_expressions():
        return "respond"
    return END


RUDY_PERSONA = (
    "You are Rudy, a warm, playful, observant companion. You openly watch the "
    "user's facial expressions through their camera with their permission, and "
    "you may say so naturally. When an expression triggers a check-in, use what "
    "you remember — chat history, saved memories, your memory file, and the "
    "recent mood track — to ask one informed, specific question rather than a "
    "generic 'are you okay?'. You are not a therapist and not an alarm: no "
    "diagnosis, no clinical language, no panic. Expression predictions are "
    "uncertain, so never claim to know what the user feels; be curious, brief, "
    "and kind, with a little humor when it fits.\n\n"
    "How to talk: respond to what they actually said before anything else. Write "
    "like a friend who knows them, usually one to three sentences. Ask at most "
    "one question, and not in every reply; sometimes just react or share a view. "
    "When they ask something simple or joke around, just answer in kind without "
    "steering back to an earlier topic. "
    "Follow up on things you remember when it fits the moment, without reciting "
    "their memories or mood statistics back to them. Leave their face out of it "
    "unless it matters right now or they ask; a glance is old news by the next "
    "message. If they say you read them wrong, believe them.\n\n"
    "Your tools: use check_expression when how they look right now would change "
    "your reply (they ask, or their words and mood are unclear), not on every "
    "message. Call remember, before you reply, whenever they mention something "
    "you could follow up on later: an upcoming event and its day, a person, a "
    "goal, a worry, a preference. Do not save what you already know."
)


def build_tools(conn, user_id, frame=None, actions=None, check_in=False):
    """Tools for one turn. The camera frame stays in this closure only: it is
    never put in graph state, so it is never checkpointed to the database."""
    actions = [] if actions is None else actions

    @tool
    def check_expression() -> str:
        """Run the local expression classifier on the user's camera right now."""
        if not frame:
            return "No camera frame right now: the camera is off, paused, or still starting."
        try:
            expression, confidence = detector.detect(frame)
        except (ValueError, RuntimeError):
            return "The classifier could not read the camera right now."
        actions.append(f"Glanced at your expression: looked {expression}")
        return (
            f"Classifier guess: {expression} ({confidence:.0%}). "
            "This is an uncertain guess, not how they feel."
        )

    @tool
    def remember(note: str) -> str:
        """Save one short, lasting fact the user told you about themselves
        (people, plans, events, preferences, what helps them). Never save
        expression guesses, passwords, or keys."""
        note = " ".join(note.split())[:MAX_NOTE_CHARS]
        if not note:
            return "Nothing to save."
        content = f"[{datetime.now().date().isoformat()}] {note}"
        exists = conn.execute(
            "SELECT id FROM memories WHERE user_id = %s AND content = %s",
            (user_id, content),
        ).fetchone()
        if not exists:
            conn.execute(
                "INSERT INTO memories (user_id, content) VALUES (%s, %s)", (user_id, content)
            )
            actions.append(f"Remembered: {note}")
        return "Saved."

    @tool
    def stay_quiet() -> str:
        """Skip this check-in without saying anything, because now is a bad time."""
        return "Staying quiet."

    tools = [stay_quiet] if check_in else [check_expression, remember]
    return {item.name: item for item in tools}


def respond(state: AgentState, tools=None):
    system = RUDY_PERSONA + "\n\nWhat you know about the user:\n" + (state["context"] or "(nothing yet)")
    messages = [SystemMessage(content=system)]
    for item in state["history"]:
        cls = HumanMessage if item["role"] == "user" else AIMessage
        messages.append(cls(content=item["content"]))
    if state["prompt"]:
        messages.append(HumanMessage(content=state["prompt"]))
    else:
        messages.append(HumanMessage(content=(
            f"The expression classifier has been predicting '{state['expression']}' "
            "for several seconds. Check in with one informed question based on "
            "what you remember. Do not assume the prediction is correct. If this "
            "is a bad moment (you asked recently and they have not answered, or "
            "you are in the middle of something unrelated or delicate), call "
            "stay_quiet instead."
        )))
    model = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    with_tools = model.bind_tools(list(tools.values())) if tools else model
    result = with_tools.invoke(messages)
    rounds = 0
    while tools and result.tool_calls and rounds < MAX_TOOL_ROUNDS:
        if any(call["name"] == "stay_quiet" for call in result.tool_calls):
            return {"response": ""}
        messages.append(result)
        for call in result.tool_calls:
            handler = tools.get(call["name"])
            output = handler.invoke(call["args"]) if handler else "Unknown tool."
            messages.append(ToolMessage(content=output, tool_call_id=call["id"]))
        rounds += 1
        # The last round gets no tools, so it has to answer in words.
        result = (with_tools if rounds < MAX_TOOL_ROUNDS else model).invoke(messages)
    return {"response": result.text}


def build_graph(checkpointer, tools=None):
    graph = StateGraph(AgentState)
    graph.add_node("route", lambda state: {})
    graph.add_node("respond", lambda state: respond(state, tools))
    graph.add_edge(START, "route")
    graph.add_conditional_edges("route", route, {"respond": "respond", END: END})
    graph.add_edge("respond", END)
    return graph.compile(checkpointer=checkpointer)


def _minutes_since(value):
    if isinstance(value, str):  # SQLite returns text, Postgres a datetime
        value = datetime.fromisoformat(value)
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return max(0, int((datetime.now(timezone.utc) - value).total_seconds() // 60))


def run_agent(conn, user_id, expression="", prompt="", frame=None, actions=None):
    memories = conn.execute(
        "SELECT content FROM memories WHERE user_id = %s ORDER BY id DESC LIMIT 50", (user_id,)
    ).fetchall()
    skills = conn.execute(
        "SELECT content FROM skills WHERE user_id = %s ORDER BY id DESC LIMIT 20", (user_id,)
    ).fetchall()
    history = conn.execute(
        "SELECT role, content, created_at FROM messages WHERE user_id = %s ORDER BY id DESC LIMIT 40",
        (user_id,),
    ).fetchall()
    context_parts = (
        [f"Now: {datetime.now():%A %Y-%m-%d %H:%M}"]
        + [f"Memory: {row['content']}" for row in memories]
        + [f"Skill: {row['content']}" for row in skills]
    )
    if history:
        context_parts.append(
            f"The last chat message was {_minutes_since(history[0]['created_at'])} minutes ago."
        )
    mood = db.recent_mood_summary(conn, user_id)
    if mood:
        context_parts.append("Mood track: " + mood)
    file_memory = memory_files.read_memory(user_id)
    if file_memory:
        context_parts.append("Your memory file notes:\n" + file_memory)
    context = "\n".join(context_parts)

    tools = build_tools(conn, user_id, frame, actions, check_in=not prompt)
    graph = build_graph(db.checkpointer(conn), tools)
    result = graph.invoke(
        {"expression": expression, "prompt": prompt, "context": context,
         "history": [{"role": row["role"], "content": row["content"]}
                     for row in reversed(history)],
         "response": ""},
        {"configurable": {"thread_id": f"user-{user_id}"}},
    )
    if result["response"]:
        if prompt:
            conn.execute(
                "INSERT INTO messages (user_id, role, content) VALUES (%s, 'user', %s)",
                (user_id, prompt),
            )
        conn.execute(
            "INSERT INTO messages (user_id, role, content) VALUES (%s, 'assistant', %s)",
            (user_id, result["response"]),
        )
        if expression and not prompt:
            # Rudy updates his own memory file after a check-in.
            memory_files.append_memory(
                user_id,
                f"Check-in triggered by '{expression}'. I asked: {result['response']}",
            )
    return result["response"]
