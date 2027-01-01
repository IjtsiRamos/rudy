"""Rudy: a LangGraph agent with persistent, checkpointed memory.

On an expression trigger Rudy checks what he knows — chat history, saved
memories/skills, his own memory file, and the recent mood track — and asks
an informed question instead of a generic check-in.
"""

import os
from typing import TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from app import db, memory_files
from app.trigger import trigger_expressions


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
    "and kind, with a little humor when it fits."
)


def respond(state: AgentState):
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
            "what you remember. Do not assume the prediction is correct."
        )))
    result = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini")).invoke(messages)
    return {"response": result.text}


def build_graph(checkpointer):
    graph = StateGraph(AgentState)
    graph.add_node("route", lambda state: {})
    graph.add_node("respond", respond)
    graph.add_edge(START, "route")
    graph.add_conditional_edges("route", route, {"respond": "respond", END: END})
    graph.add_edge("respond", END)
    return graph.compile(checkpointer=checkpointer)


def run_agent(conn, user_id, expression="", prompt=""):
    memories = conn.execute(
        "SELECT content FROM memories WHERE user_id = %s ORDER BY id DESC LIMIT 20", (user_id,)
    ).fetchall()
    skills = conn.execute(
        "SELECT content FROM skills WHERE user_id = %s ORDER BY id DESC LIMIT 20", (user_id,)
    ).fetchall()
    history = conn.execute(
        "SELECT role, content FROM messages WHERE user_id = %s ORDER BY id DESC LIMIT 20",
        (user_id,),
    ).fetchall()
    context_parts = (
        [f"Memory: {row['content']}" for row in memories]
        + [f"Skill: {row['content']}" for row in skills]
    )
    mood = db.recent_mood_summary(conn, user_id)
    if mood:
        context_parts.append("Mood track: " + mood)
    file_memory = memory_files.read_memory(user_id)
    if file_memory:
        context_parts.append("Your memory file notes:\n" + file_memory)
    context = "\n".join(context_parts)

    graph = build_graph(db.checkpointer(conn))
    result = graph.invoke(
        {"expression": expression, "prompt": prompt, "context": context,
         "history": list(reversed([dict(row) for row in history])), "response": ""},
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
