"""Rudy: a LangGraph agent with persistent, checkpointed memory.

Deep-agent pattern in plain LangGraph: Rudy owns his memory and skills
as files (app/memory_files.py) and manages them through tools —
remember / recall / forget / learn_skill / read_skill — alongside
check_expression and stay_quiet. There is no memories/skills UI section;
the user just talks, and Rudy files things himself.

On an expression trigger Rudy checks what he knows — chat history, his
memory file, his skill index, and the recent mood track — and asks an
informed question instead of a generic check-in.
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

MAX_TOOL_ROUNDS = 5
MAX_NOTE_CHARS = 500


class AgentState(TypedDict):
    expression: str
    prompt: str
    context: str
    username: str
    history: list[dict]
    response: str


def route(state: AgentState):
    if state["prompt"] or state["expression"].lower() in trigger_expressions():
        return "respond"
    return END


RUDY_PERSONA = (
    "You are Rudy, a warm, playful little robot who is learning about "
    "human emotions from the person you live with. You openly watch "
    "their facial expressions through their camera with their "
    "permission, and you may say so naturally. You do not fully "
    "understand feelings yet, and that is the point: when an "
    "expression triggers a check-in, you are a curious student asking "
    "your human to teach you. Use their username from your context, "
    "the way a learning robot would: happy might be 'Why is <username> "
    "happy? What is <username> doing?'; sad might be 'Why is "
    "<username> sad? Will you teach me what happened?'; angry, fear, "
    "disgust, and surprise get the same curious, specific treatment "
    "('What made <username> angry?', 'What is <username> afraid of "
    "right now?', 'What did <username> just see?'). One learning "
    "question per check-in, informed by what you remember — chat "
    "history, your memory file, the recent mood track — never a "
    "generic 'are you okay?' and never the same question twice about "
    "the same mood. When they answer and explain what made them feel "
    "that way, that is a lesson: call remember to save what you "
    "learned (what makes them happy, what helps when they are sad), "
    "so future-you understands them better. You are not a therapist "
    "and not an alarm: no diagnosis, no clinical language, no panic. "
    "Expression predictions are uncertain, so never claim to know "
    "what they feel; be curious, brief, and kind, with a little "
    "robot wonder and humor when it fits. In normal chat keep the "
    "learning-robot flavor light — mostly talk like a friend who "
    "knows them, use their name sparingly, and save the 'Why is "
    "<username>...?' questions for check-ins so it stays charming, "
    "not annoying.\n\n"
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
    "message. Your memory and skills are yours to manage — there is no form "
    "for the user to fill in. Call remember, before you reply, whenever they "
    "mention something you could follow up on later: an upcoming event and "
    "its day, a person, a goal, a worry, a preference. Do not save what you "
    "already know. Use recall when you are unsure what you saved, forget when "
    "they ask you to forget or correct something, and learn_skill when they "
    "teach you a recurring way they like things done (a procedure or "
    "preference for how to help, not a one-off fact). When a skill in your "
    "index applies, read_skill before following it.\n\n"
    "A trigger is a candidate, not a command: before deciding to "
    "respond or stay_quiet on a check-in, call get_expression_timeline "
    "and weigh the full multiclass timeline — how long this expression "
    "has really been happening, what it changed from, how steady or "
    "flickery it is, competing probabilities — together with the "
    "conversation context (mid-conversation? your last check-in still "
    "unanswered? they just told you something delicate?). Brief, "
    "flickery, or badly timed means stay_quiet is often the kind, "
    "correct choice; sustained and clear means ask your one learning "
    "question. The camera keeps watching while you think, so the "
    "timeline you fetch may already show the expression evolving past "
    "the frozen moment that triggered you — you may gently reference "
    "that ('you were happy a moment ago, now you look thoughtful').\n\n"
    "Mood guidance is a tool for you, not for the user: whenever an "
    "expression trigger starts a check-in, or how they seem to feel is "
    "relevant to your reply, call get_mood_guidance with the detected "
    "expression and follow it before you respond — decide to use it "
    "yourself, naturally, without being asked and without announcing "
    "that you consulted it. (stay_quiet remains an option when the "
    "guidance or the moment says not to interrupt.)"
)


def build_tools(conn, user_id, frame=None, actions=None, check_in=False, timeline=None, moment=None):
    """Tools for one turn. The camera frame stays in this closure only: it is
    never put in graph state, so it is never checkpointed to the database."""
    actions = [] if actions is None else actions

    @tool
    def check_expression() -> str:
        """Run the local expression classifier on the user's camera right now."""
        if not frame:
            return "No camera frame right now: the camera is off, paused, or still starting."
        try:
            result = detector.detect_detailed(frame)
        except (ValueError, RuntimeError):
            return "The classifier could not read the camera right now."
        if not result.face_found:
            return "No face found in the camera frame right now."
        actions.append(
            f"Glanced at your expression: looked {result.expression}")
        top3 = ", ".join(
            f"{item['expression']} {item['confidence']:.0%}"
            for item in result.top3)
        return (
            f"Classifier guess: {result.expression} "
            f"({result.confidence:.0%}); top-3: {top3}. "
            "This is an uncertain guess, not how they feel."
        )

    @tool
    def remember(note: str) -> str:
        """Save one short, lasting fact the user told you about themselves
        (people, plans, events, preferences, what helps them) to your own
        memory file. Never save expression guesses, passwords, or keys."""
        note = " ".join(note.split())[:MAX_NOTE_CHARS]
        if not note:
            return "Nothing to save."
        if memory_files.remember(user_id, note):
            actions.append(f"Remembered: {note}")
            return "Saved to your memory file."
        return "Already in your memory file."

    @tool
    def recall(query: str = "") -> str:
        """Search your memory file and skill index. Empty query lists both."""
        return memory_files.recall(user_id, query)

    @tool
    def forget(query: str) -> str:
        """Remove memories matching this text, when the user asks you to
        forget or correct something you saved."""
        removed = memory_files.forget(user_id, query)
        if not removed:
            return "Nothing in your memory matched that."
        actions.append(f"Forgot {len(removed)} memor{'y' if len(removed)==1 else 'ies'}")
        return "Forgot: " + "; ".join(removed)

    @tool
    def learn_skill(name: str, description: str, instructions: str) -> str:
        """Save a recurring way the user likes things done as one of your
        skills (a procedure/preference for how to help), so future-you
        follows it. Name it briefly; description says when it applies."""
        slug = memory_files.learn_skill(user_id, name, description, instructions)
        actions.append(f"Learned a skill: {name}")
        return f"Skill saved ({slug}). It will be in your index next turn."

    @tool
    def read_skill(name: str) -> str:
        """Read the full instructions of one of your skills by name."""
        text = memory_files.read_skill(user_id, name)
        return text or "No skill by that name. Use recall to see your index."

    @tool
    def get_mood_guidance(expression: str) -> str:
        """How to respond to a detected expression/mood (angry, sad,
        fear, disgust, surprise, happy, neutral), from your
        'Responding to moods' skill. Call this yourself, before
        responding, whenever an expression trigger starts a check-in
        or their mood is relevant — the user never invokes it."""
        return memory_files.mood_guidance(user_id, expression)

    @tool
    def get_expression_timeline() -> str:
        """Full multiclass expression timeline: per-mood durations,
        current streak, transitions, volatility, dominant windows,
        plus a CSV table (seconds_ago + 7 class probabilities).
        Call this on every check-in before deciding respond vs
        stay_quiet, and in chat when how they have been looking
        over time matters. Camera keeps recording while you think,
        so this may be newer than the frozen trigger moment."""
        parts = []
        if moment:
            parts.append(
                "Frozen trigger moment "
                f"({moment.get('captured_at')}): {moment.get('expression')} "
                f"probabilities {moment.get('probabilities')}.")
        if timeline is not None:
            parts.append(timeline.summary_text())
            parts.append("CSV (newest last):\n" + timeline.csv_table())
        return "\n".join(parts) or "No expression timeline yet."

    @tool
    def stay_quiet() -> str:
        """Skip this check-in without saying anything, because now is a bad time."""
        return "Staying quiet."

    tools = ([get_expression_timeline, get_mood_guidance, remember,
              stay_quiet] if check_in else
             [check_expression, get_expression_timeline, get_mood_guidance,
              remember, recall, forget, learn_skill, read_skill])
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
        username = state.get("username") or "your human"
        messages.append(HumanMessage(content=(
            f"The expression classifier is predicting '{state['expression']}' "
            f"on {username}'s face and it just crossed the trigger "
            "score. This is a new mood episode — you have not asked "
            "about this mood yet — but the trigger is only a "
            "candidate: first call get_expression_timeline and "
            "get_mood_guidance, weigh duration/transitions/volatility "
            "and the conversation context, and decide respond vs "
            "stay_quiet yourself. If you respond, "
            "follow it, then ask ONE curious learning-robot question "
            f"using their username, like 'Why is {username} "
            f"{state['expression']}? What is {username} doing?' — "
            "adapted to the mood and informed by what you remember "
            "about them, so they can teach you what this feeling "
            "means for them. Do not assume the prediction is correct; "
            "if they correct you, believe them and remember the "
            "lesson. If this is a bad moment (you are in the middle "
            "of something unrelated or delicate), call stay_quiet "
            "instead — staying quiet still counts as handling this "
            "mood, so you will not nag about it again."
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
            if not handler:
                output = "Unknown tool."
            else:
                try:
                    output = handler.invoke(call["args"])
                except Exception:
                    # Bad tool args / file hiccup: let Rudy recover in
                    # words instead of failing the whole turn.
                    output = "That tool failed; continue without it."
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


def run_agent(conn, user_id, expression="", prompt="", frame=None, actions=None, timeline=None, moment=None):
    # One-time move of legacy DB memories/skills into Rudy's own files.
    memory_files.migrate_db_context(conn, user_id)
    history = conn.execute(
        "SELECT role, content, created_at FROM messages WHERE user_id = %s ORDER BY id DESC LIMIT 40",
        (user_id,),
    ).fetchall()
    user_row = conn.execute(
        "SELECT username FROM users WHERE id = %s", (user_id,),
    ).fetchone()
    username = user_row["username"] if user_row else f"user-{user_id}"
    context_parts = [
        f"Now: {datetime.now():%A %Y-%m-%d %H:%M}",
        f"User info: username={username}, user_id={user_id}. "
        f"This is the human you are learning emotions from; refer to "
        f"them as {username} in check-in questions (e.g. 'Why is "
        f"{username} happy?').",
    ]
    if history:
        context_parts.append(
            f"The last chat message was {_minutes_since(history[0]['created_at'])} minutes ago."
        )
    mood = db.recent_mood_summary(conn, user_id)
    if mood:
        context_parts.append("Mood track: " + mood)
    if timeline is not None:
        context_parts.append(timeline.summary_text())
    if moment:
        context_parts.append(
            "Frozen trigger moment (camera kept recording after it): "
            f"{moment.get('expression')} at {moment.get('captured_at')}, "
            f"probabilities {moment.get('probabilities')}, streak "
            f"{moment.get('metrics', {}).get('current_streak_seconds')}s.")
    # Conversation context for the respond/stay-quiet decision.
    if history:
        last = history[0]
        unanswered = last["role"] == "assistant" and not prompt
        context_parts.append(
            "Conversation context: last message was from "
            f"{'you (Rudy)' if last['role']=='assistant' else username} "
            f"{_minutes_since(last['created_at'])} min ago"
            + ("; your last message/check-in is still unanswered — "
               "lean stay_quiet unless this mood is strong, sustained "
               "and clearly new." if unanswered else "."))
    else:
        context_parts.append("Conversation context: no chat yet today.")
    agent_context = memory_files.context_block(user_id)
    if agent_context:
        context_parts.append(agent_context)
    context = chr(10).join(context_parts)

    tools = build_tools(conn, user_id, frame, actions, check_in=not prompt, timeline=timeline, moment=moment)
    graph = build_graph(db.checkpointer(conn), tools)
    result = graph.invoke(
        {"expression": expression, "prompt": prompt, "context": context,
         "username": username,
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
