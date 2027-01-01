import os
from typing import TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph


class AgentState(TypedDict):
    expression: str
    prompt: str
    context: str
    history: list[dict]
    response: str


def route(state: AgentState):
    triggers = {
        label.strip().lower()
        for label in os.getenv("TRIGGER_EXPRESSIONS", "anger,angry").split(",")
        if label.strip()
    }
    if state["prompt"] or state["expression"].lower() in triggers:
        return "respond"
    return END


def respond(state: AgentState):
    system = (
        "You are a supportive chat assistant. Facial expression predictions are uncertain: "
        "do not claim to know the user's feelings or diagnose them. "
        "Be brief and respectful.\nUser-provided context:\n" + state["context"]
    )
    messages = [SystemMessage(content=system)]
    for item in state["history"]:
        cls = HumanMessage if item["role"] == "user" else AIMessage
        messages.append(cls(content=item["content"]))
    if state["prompt"]:
        messages.append(HumanMessage(content=state["prompt"]))
    else:
        messages.append(HumanMessage(content=(
            f"The expression classifier predicted {state['expression']}. "
            "Offer a gentle, non-assumptive check-in."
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
    context = "\n".join(
        [f"Memory: {row['content']}" for row in memories]
        + [f"Skill: {row['content']}" for row in skills]
    )
    graph = build_graph(PostgresSaver(conn))
    result = graph.invoke(
        {"expression": expression, "prompt": prompt, "context": context,
         "history": list(reversed(history)), "response": ""},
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
    return result["response"]
