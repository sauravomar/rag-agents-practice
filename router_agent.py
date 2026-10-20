import re
from typing import Literal, NotRequired

from langgraph.graph import END, START, StateGraph
from openai import OpenAI
from openai.types.responses import Response

from graph import AgentState, create_graph


AgentName = Literal["math", "code", "doctor", "ca"]

INSTRUCTIONS: dict[AgentName, str] = {
    "math": "You are a math assistant. Use the provided tools for addition and multiplication.",
    "code": "You are a coding assistant. Explain and solve programming problems clearly.",
    "doctor": (
        "Provide general medical information, not diagnosis or prescriptions. "
        "State that you are not a doctor. Recommend qualified medical care for "
        "personal concerns and urgent emergency care for emergency symptoms."
    ),
    "ca": (
        "Provide general accounting and tax information, not personalized financial "
        "or legal advice. Do not claim to be a chartered accountant. Ask for the "
        "jurisdiction and tax year when relevant, and recommend a qualified "
        "professional for decisions. Do not invent current tax rules."
    ),
}

# Equal scores prefer medical, coding, accounting, then generic mathematics.
KEYWORDS: dict[AgentName, set[str]] = {
    "doctor": {
        "doctor", "medical", "health", "symptom", "symptoms", "fever", "pain",
        "medicine", "medication", "diagnosis", "treatment", "chest", "breathing",
    },
    "code": {
        "code", "coding", "programming", "python", "javascript", "typescript",
        "java", "debug", "bug", "function", "api", "sql", "software", "traceback",
    },
    "ca": {
        "ca", "accountant", "accounting", "tax", "taxes", "gst", "audit",
        "invoice", "bookkeeping", "deduction", "deductions", "balance sheet",
        "chartered accountant",
    },
    "math": {
        "math", "maths", "calculate", "calculation", "multiply", "multiplication",
        "add", "addition", "sum", "subtract", "divide", "algebra", "equation",
        "product", "arithmetic",
    },
}


class RouterState(AgentState):
    agent: NotRequired[AgentName]


def select_agent(prompt: str) -> AgentName:
    """Choose the most keyword matches; ties follow KEYWORDS insertion order."""
    text = prompt.casefold()
    scores = {
        agent: sum(
            bool(re.search(r"\b" + re.escape(keyword) + r"\b", text))
            for keyword in keywords
        )
        for agent, keywords in KEYWORDS.items()
    }
    if re.search(r"\d\s*[-+*/×]\s*-?\d", text):
        scores["math"] += 1
    selected = max(scores, key=lambda agent: scores[agent])
    if not scores[selected]:
        raise ValueError(
            "No matching specialist. Mention math, code, medical, or accounting/tax "
            "context in your prompt."
        )
    return selected


def create_router_graph(client: OpenAI, model: str):
    """Route to one specialist. Math retains its model/tool loop."""
    math_graph = create_graph(client, model)

    def route(state: RouterState) -> dict[str, AgentName]:
        agent = select_agent(state["prompt"])
        print(f"\n[Router agent: {agent}]")
        return {"agent": agent}

    def destination(state: RouterState) -> AgentName:
        return state["agent"]

    def math_agent(state: RouterState):
        return math_graph.invoke(state, config={"recursion_limit": 25})

    def specialist(agent: AgentName):
        def respond(state: RouterState) -> dict[str, Response]:
            response = client.responses.create(
                model=model, instructions=INSTRUCTIONS[agent], input=state["prompt"]
            )
            print(f"\n[OpenAI response: {response.id}]\n{response.output_text}")
            return {"response": response}
        return respond

    workflow = StateGraph(RouterState)
    workflow.add_node("router", route)
    workflow.add_node("math", math_agent)
    for agent in ("code", "doctor", "ca"):
        workflow.add_node(agent, specialist(agent))
    workflow.add_edge(START, "router")
    workflow.add_conditional_edges(
        "router", destination,
        {"math": "math", "code": "code", "doctor": "doctor", "ca": "ca"},
    )
    for agent in INSTRUCTIONS:
        workflow.add_edge(agent, END)
    return workflow.compile()
