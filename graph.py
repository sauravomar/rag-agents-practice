import json
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from openai import OpenAI
from openai.types.responses import Response, ResponseInputParam

from tool import ADD_TOOL, MULTIPLY_TOOL, execute_tool


class AgentState(TypedDict):
    prompt: str
    response: Response | None
    tool_outputs: ResponseInputParam
    tool_rounds: int


def create_graph(client: OpenAI, model: str):
    """Build START -> model -> (tools -> model)* -> END."""
    tools = [MULTIPLY_TOOL, ADD_TOOL]

    def call_model(state: AgentState) -> dict[str, Response]:
        previous = state["response"]
        if previous is None:
            response = client.responses.create(
                model=model, input=state["prompt"], tools=tools,
                instructions="You are a math assistant. Use the tools for addition and multiplication.",
            )
        else:
            response = client.responses.create(
                model=model,
                previous_response_id=previous.id,
                input=state["tool_outputs"],
                tools=tools,
                instructions="You are a math assistant. Use the tools for addition and multiplication.",
            )
        print(f"\n[OpenAI response: {response.id}]")
        for item in response.output:
            if item.type == "function_call":
                print(f"Tool request: {item.name}({item.arguments})")
        if response.output_text:
            print(response.output_text)
        return {"response": response}

    def route_response(state: AgentState) -> Literal["tools", "__end__"]:
        response = state["response"]
        if response is None:
            raise RuntimeError("The model node did not produce a response.")
        if any(item.type == "function_call" for item in response.output):
            if state["tool_rounds"] >= 10:
                raise RuntimeError("Model exceeded the limit of 10 tool-calling rounds.")
            return "tools"
        return END

    def call_tools(state: AgentState) -> dict[str, ResponseInputParam | int]:
        response = state["response"]
        if response is None:
            raise RuntimeError("Cannot execute tools without a model response.")
        outputs: ResponseInputParam = []
        for item in response.output:
            if item.type == "function_call":
                outputs.append(
                    {
                        "type": "function_call_output",
                        "call_id": item.call_id,
                        "output": execute_tool(item.name, item.arguments),
                    }
                )
        print(f"\n[LangGraph tools: round {state['tool_rounds'] + 1}]")
        print(json.dumps(outputs, indent=2))
        return {"tool_outputs": outputs, "tool_rounds": state["tool_rounds"] + 1}

    workflow = StateGraph(AgentState)
    workflow.add_node("model", call_model)
    workflow.add_node("tools", call_tools)
    workflow.add_edge(START, "model")
    workflow.add_conditional_edges("model", route_response)
    workflow.add_edge("tools", "model")
    return workflow.compile()
