import argparse
import math

from openai import OpenAI
from config import configure_keys, get_openai_config
from router_agent import RouterState, create_router_graph


def generate_response(client: OpenAI, model: str, prompt: str) -> str:
    state: RouterState = {
        "prompt": prompt,
        "response": None,
        "tool_outputs": [],
        "tool_rounds": 0,
    }
    result = create_router_graph(client, model).invoke(
        state, config={"recursion_limit": 25}
    )
    response = result["response"]
    if response is None:
        raise RuntimeError("The graph finished without a model response.")
    return response.output_text


def read_number(label: str) -> float:
    while True:
        try:
            value = float(input(label))
        except ValueError:
            print("Please enter a valid number.")
            continue
        if not math.isfinite(value):
            print("Please enter a finite number.")
            continue
        return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "prompt",
        nargs="?",
        help="text prompt; omit to enter two numbers for multiplication",
    )
    parser.add_argument(
        "--configure-keys",
        action="store_true",
        help="create or replace API keys in the local .env file",
    )
    args = parser.parse_args()

    if args.configure_keys:
        configure_keys()
        return

    api_key, model = get_openai_config()
    prompt = args.prompt
    if prompt is None:
        a = read_number("Enter the first number: ")
        b = read_number("Enter the second number: ")
        prompt = f"Use the multiply tool to multiply {a} by {b}."
    client = OpenAI(api_key=api_key)
    answer = generate_response(client, model, prompt)
    print(f"\n[LangGraph final answer]\n{answer}")


if __name__ == "__main__":
    main()
